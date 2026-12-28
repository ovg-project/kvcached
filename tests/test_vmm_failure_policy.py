# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Native rollback-failure tests; each case runs in its own CUDA process."""

import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def fault_library(tmp_path_factory):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("CUDA headers required for the test-only driver shim")
    library = tmp_path_factory.mktemp("vmm-faults") / "faults.so"
    subprocess.run([
        "c++", "-std=c++17", "-shared", "-fPIC", "-O2",
        "-I", str(Path(CUDA_HOME) / "include"),
        str(Path(__file__).parent / "native" / "vmm_faults.cpp"),
        "-ldl", "-o", str(library),
    ], check=True)
    return library


@pytest.mark.parametrize("case", ["quarantine", "prealloc", "unmap", "callback", "fatal-callback", "manager", "serialize", "release", "commit-release", "rollback-release", "state-gil", "ipc-map-ack", "ipc-map-unknown", "ipc-ack", "ipc-unknown", "ipc-prepare", "ipc-release", "reserved-map", "abort-reserved-1", "abort-reserved-3", "reserve-cleanup", "commit-cleanup", "retained-teardown", "missing-ledger-teardown", "budget-identity", "local-reserve", "local-map"])
def test_native_failure_policy(fault_library, case, tmp_path):
    env = dict(os.environ, LD_PRELOAD=str(fault_library),
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path),
               KVCACHED_MIN_RESERVED_PAGES="2", KVCACHED_MAX_RESERVED_PAGES="0",
               KVCACHED_IPC_NAME=f"f418-{os.getpid()}-{case}",
               ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), case],
                            env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS {case}" in result.stdout


def _native_case(case):
    import torch

    from kvcached import vmm_ops
    from kvcached.errors import (
        MapQuarantinedError,
        QuarantinedResizeError,
        StateConsistencyError,
    )

    device = int(os.environ.get("KVCACHED_TEST_DEVICE", "0"))
    torch.cuda.set_device(device)
    page_size = 2 * 1024 * 1024
    vmm_ops.init_kvcached(f"cuda:{device}", page_size, False)
    tensors = vmm_ops.create_kv_tensors(8 * page_size, 2, f"cuda:{device}", 2, 2, 0, False)
    allocator = vmm_ops.PageAllocator(2, 4 * page_size, page_size,
                                     contiguous_layout=False, enable_page_prealloc=case in ("prealloc", "state-gil"),
                                     ipc_name=os.environ["KVCACHED_IPC_NAME"])
    driver = ctypes.CDLL(None)
    driver.kvcached_fault_arm.argtypes = [ctypes.c_int] * 3
    driver.kvcached_fault_hits.restype = ctypes.c_int
    driver.kvcached_fault_release.argtypes = [ctypes.c_int]
    if case in ("local-reserve", "local-map"):
        first = allocator.alloc_page()
        for tensor in tensors:
            tensor[:128].fill_(7)
        torch.cuda.synchronize(device)
        before = allocator.get_num_free_pages()
        charged = vmm_ops.physical_budget_state()["charged_bytes"]
        driver.kvcached_fault_arm(3 if case == "local-reserve" else 0,
                                  2 if case == "local-map" else 0, 0)
        with pytest.raises(RuntimeError):
            allocator.alloc_page()
        assert driver.kvcached_fault_hits() == 1
        assert allocator.get_num_free_pages() == before
        assert vmm_ops.physical_budget_state()["charged_bytes"] == charged
        assert allocator.get_transaction_state()["state"] == "HEALTHY"
        for tensor in tensors:
            assert bool((tensor[:128] == 7).all())
        driver.kvcached_fault_arm(0, 0, 0)
        second = allocator.alloc_page()
        assert second.page_id == 1
        assert vmm_ops.physical_budget_state()["charged_bytes"] == 2 * charged
        for tensor in tensors:
            assert bool((tensor[:128] == 7).all())
        allocator.free_pages([first.page_id, second.page_id])
    elif case.startswith("abort-reserved-") or case in ("reserve-cleanup", "commit-cleanup"):
        driver.kvcached_fault_release_calls.restype = ctypes.c_int
        transaction_id = "cleanup-owner"
        if case.startswith("abort-reserved-"):
            position = int(case.rsplit("-", 1)[1])
            assert vmm_ops.prepare_map_to_kv_tensors(transaction_id, [0], 0)["success"]
            driver.kvcached_fault_release(position)
            with pytest.raises(StateConsistencyError, match="physical page release"):
                vmm_ops.abort_prepared_map(transaction_id, 0)
            remaining = 5 - position
        elif case == "reserve-cleanup":
            # Two handles exist when the third reservation fails.
            driver.kvcached_fault_arm(3, 0, 0)
            driver.kvcached_fault_release(2)
            with pytest.raises(StateConsistencyError, match="physical page release"):
                vmm_ops.prepare_map_to_kv_tensors(transaction_id, [0], 0)
            remaining = 1
        else:
            assert vmm_ops.prepare_map_to_kv_tensors(transaction_id, [0], 0)["success"]
            driver.kvcached_fault_arm(0, 2, 0)
            driver.kvcached_fault_release(2)
            with pytest.raises(StateConsistencyError, match="physical page release"):
                vmm_ops.commit_prepared_map(transaction_id, 0)
            remaining = 3

        hits = driver.kvcached_fault_hits()
        assert hits == (1 if case.startswith("abort-reserved-") else 2)
        assert vmm_ops.has_prepared_map(transaction_id, 0)
        with pytest.raises(StateConsistencyError, match="cleanup pending"):
            vmm_ops.commit_prepared_map(transaction_id, 0)
        with pytest.raises(StateConsistencyError, match="cleanup pending"):
            vmm_ops.prepare_map_to_kv_tensors(transaction_id, [0], 0)
        with pytest.raises(RuntimeError, match="prepared map"):
            vmm_ops.prepare_map_to_kv_tensors("competitor", [0], 0)

        # A second release failure must retain the same owner, without retrying
        # handles whose releases already succeeded.
        driver.kvcached_fault_arm(0, 0, 0)
        driver.kvcached_fault_release(1)
        with pytest.raises(StateConsistencyError, match="physical page release"):
            vmm_ops.abort_prepared_map(transaction_id, 0)
        assert driver.kvcached_fault_hits() == 1
        assert vmm_ops.has_prepared_map(transaction_id, 0)
        driver.kvcached_fault_arm(0, 0, 0)
        assert vmm_ops.abort_prepared_map(transaction_id, 0)
        assert driver.kvcached_fault_release_calls() == remaining
        assert not vmm_ops.has_prepared_map(transaction_id, 0)
        assert vmm_ops.physical_budget_state()["charged_bytes"] == 0

        retry = vmm_ops.prepare_map_to_kv_tensors("retry", [0], 0)
        assert retry["success"]
        assert retry["required_bytes"] == 4 * page_size
        assert vmm_ops.commit_prepared_map("retry", 0)["success"]
        for tensor in tensors:
            for start in (0, tensor.numel() // 2):
                tensor[start:start + 128].fill_(9)
                assert bool((tensor[start:start + 128] == 9).all())
        torch.cuda.synchronize(device)
        assert vmm_ops.unmap_from_kv_tensors([0], 0)
        print(f"RESERVATION_CLEANUP case={case} hits={hits + 1} retained=1 recovered=1", flush=True)
    elif case in ("missing-ledger-teardown", "budget-identity"):
        from kvcached import utils

        # A peer keeps the ledger epoch and its independent instance cap alive.
        observer_code = """
import sys
from kvcached import utils, vmm_ops
utils.DEFAULT_IPC_NAME = "resolved-peer"
vmm_ops.init_kvcached("cuda:0", 2 * 1024 * 1024, False)
assert vmm_ops.set_instance_budget_limit(0, 1) == "applied"
print("READY", flush=True)
sys.stdin.readline()
assert vmm_ops.physical_budget_state()["charged_bytes"] == 0
vmm_ops.shutdown_kvcached()
"""
        observer = subprocess.Popen([sys.executable, "-c", observer_code],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
        try:
            assert observer.stdout is not None and observer.stdout.readline().strip() == "READY"
            assert vmm_ops.physical_budget_state()["instance_limit_bytes"] == (1 << 64) - 1
            assert vmm_ops.map_to_kv_tensors([0], 0)
            assert vmm_ops.physical_budget_state()["charged_bytes"] == 4 * page_size
            if case == "missing-ledger-teardown":
                paths = list(Path(os.environ["KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"]).glob("*.budget-v2"))
                assert len(paths) == 1
                ledger = paths[0]
                retained = ledger.with_name(ledger.name + ".retained")
                ledger.rename(retained)
                driver.kvcached_fault_release_calls.restype = ctypes.c_int
                driver.kvcached_fault_arm(0, 0, 0)
                try:
                    # Confirmed frees refund the held inode even while its name is absent.
                    vmm_ops.shutdown_kvcached()
                    assert driver.kvcached_fault_release_calls() == 5
                finally:
                    retained.rename(ledger)
            else:
                vmm_ops.shutdown_kvcached()
                utils.DEFAULT_IPC_NAME = "resolved-main-second"
                vmm_ops.init_kvcached(f"cuda:{device}", page_size, False)
                assert vmm_ops.physical_budget_state()["instance_limit_bytes"] == (1 << 64) - 1
                assert vmm_ops.set_instance_budget_limit(page_size, 1) == "applied"
            stdout, stderr = observer.communicate("check\n", timeout=30)
            assert observer.returncode == 0, stdout + stderr
        finally:
            if observer.poll() is None:
                observer.kill()
            observer.communicate()
    elif case == "retained-teardown":
        assert vmm_ops.map_to_kv_tensors([0], 0)
        assert vmm_ops.prepare_unmap_from_kv_tensors([0], "retained", 0)
        # Keep this ledger epoch alive across the allocator's shutdown.
        observer_code = """
import sys
from kvcached import vmm_ops
vmm_ops.init_kvcached("cuda:0", 2 * 1024 * 1024, False)
vmm_ops.physical_budget_state()
print("READY", flush=True)
sys.stdin.readline()
assert vmm_ops.physical_budget_state()["charged_bytes"] == 0
vmm_ops.shutdown_kvcached()
"""
        observer = subprocess.Popen([sys.executable, "-c", observer_code],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
        try:
            assert observer.stdout is not None and observer.stdout.readline().strip() == "READY"
            driver.kvcached_fault_access.argtypes = [ctypes.c_int]
            # Restoration maps a real page, then access setup and rollback
            # unmap fail. That page remains in failed_unmap_retained_.
            driver.kvcached_fault_arm(0, 2, 0)
            driver.kvcached_fault_access(1)
            with pytest.raises(StateConsistencyError, match="rollback failed"):
                vmm_ops.abort_unmap_from_kv_tensors("retained", 0)
            assert driver.kvcached_fault_hits() == 2
            assert vmm_ops.physical_budget_state()["charged_bytes"] == 4 * page_size
            driver.kvcached_fault_arm(0, 0, 0)
            vmm_ops.shutdown_kvcached()
            stdout, stderr = observer.communicate("check\n", timeout=30)
            assert observer.returncode == 0, stdout + stderr
        finally:
            if observer.poll() is None:
                observer.kill()
            observer.communicate()
    elif case == "reserved-map":
        assert vmm_ops.prepare_map_to_kv_tensors("partial", [0], 0)["success"]
        # K is mapped; removing V's zero page fails before V can be mapped.
        driver.kvcached_fault_arm(0, 2, 0)
        with pytest.raises(RuntimeError, match="zero page unmap"):
            vmm_ops.commit_prepared_map("partial", 0)
        assert driver.kvcached_fault_hits() == 1
        assert not vmm_ops.has_prepared_map("partial", 0)
        assert vmm_ops.physical_budget_state()["charged_bytes"] == 0
        driver.kvcached_fault_arm(0, 0, 0)
        retry = vmm_ops.prepare_map_to_kv_tensors("retry", [0], 0)
        assert retry["success"]
        assert retry["required_bytes"] == 4 * page_size
        assert vmm_ops.commit_prepared_map("retry", 0)["success"]
        for tensor in tensors:
            for start in (0, tensor.numel() // 2):
                tensor[start:start + 128].fill_(9)
                assert bool((tensor[start:start + 128] == 9).all())
        torch.cuda.synchronize(device)
        assert vmm_ops.unmap_from_kv_tensors([0], 0)
        print("RESERVED_MAP_FAULT hits=1 rolled_back=1 recovered=1", flush=True)
    elif case.startswith("ipc-"):
        from kvcached import tp_ipc_util as ipc

        page = allocator.alloc_page()
        for tensor in tensors:
            tensor[:128].fill_(7)
        torch.cuda.synchronize(device)
        commands = []
        dropped = 0
        original_recv, original_send = ipc.recv_msg, ipc.send_msg

        def receive(conn):
            message = original_recv(conn)
            commands.append(message["cmd"])
            return message

        def send(conn, message):
            nonlocal dropped
            if message.get("status") == "committed" and (
                case in ("ipc-unknown", "ipc-map-unknown")
                or (case in ("ipc-ack", "ipc-map-ack") and dropped == 0)
            ):
                dropped += 1
                return  # The listener closes the socket without an acknowledgement.
            original_send(conn, message)

        ipc.recv_msg, ipc.send_msg = receive, send
        ipc.start_worker_listener_thread(0, device_index=device)
        allocator.set_use_worker_ipc(True)
        allocator.set_broadcast_unmap_callback(ipc.broadcast_unmap_from_kv_tensors)
        if case.startswith("ipc-map-"):
            allocator.set_broadcast_map_callback(ipc.broadcast_map_to_kv_tensors)
            if case == "ipc-map-unknown":
                with pytest.raises(StateConsistencyError):
                    allocator.alloc_page()
                assert allocator.get_transaction_state()["state"] == "FAILED"
                # The second page is mapped even though its reply was lost.
                assert vmm_ops.map_to_kv_tensors_with_result([page_size], 0) == (True, [])
                assert dropped == 3
            else:
                second = allocator.alloc_page()
                assert second.page_id == 1 and dropped == 1
                for tensor in tensors:
                    start = page_size // tensor.element_size()
                    tensor[start:start + 128].fill_(9)
                    assert bool((tensor[start:start + 128] == 9).all())
            queries = 2 if case == "ipc-map-unknown" else 1
            assert commands == ["prepare_map_to_kv_tensors"] + ["get_map_transaction_state"] * queries
        elif case == "ipc-prepare":
            driver.kvcached_fault_arm(0, 1, 0)
            with pytest.raises(StateConsistencyError):
                allocator.free_page(page.page_id)
            assert driver.kvcached_fault_hits() == 1
            assert commands == ["prepare_unmap_from_kv_tensors", "abort_unmap_from_kv_tensors"]
            # PageAllocator already fails closed on any failed release; the
            # single-target protocol must not weaken that caller contract.
            assert allocator.get_transaction_state()["state"] == "FAILED"
            for tensor in tensors:
                assert bool((tensor[:128] == 7).all())
            with pytest.raises(StateConsistencyError):
                allocator.alloc_page()
        elif case == "ipc-unknown":
            with pytest.raises(StateConsistencyError):
                allocator.free_page(page.page_id)
            assert dropped == 3
            assert allocator.get_transaction_state()["state"] == "FAILED"
            with pytest.raises(StateConsistencyError):
                allocator.alloc_page()
        else:
            if case == "ipc-release":
                driver.kvcached_fault_release(2)
            allocator.free_page(page.page_id)
            assert commands == ["prepare_unmap_from_kv_tensors", "commit_unmap_from_kv_tensors"]
            assert allocator.get_transaction_state()["state"] == "HEALTHY"
            assert dropped == (1 if case == "ipc-ack" else 0)
            assert driver.kvcached_fault_hits() == (1 if case == "ipc-release" else 0)
        if case in ("ipc-ack", "ipc-release"):
            assert allocator.get_num_free_pages() == 4
            allocator.set_use_worker_ipc(False)
            reused = allocator.alloc_page()
            for tensor in tensors:
                start = reused.page_id * page_size // tensor.element_size()
                tensor[start:start + 128].fill_(9)
                assert bool((tensor[start:start + 128] == 9).all())
            allocator.free_page(reused.page_id)
        assert ipc.stop_worker_listener_threads()
        print(f"IPC_FAULT case={case} dropped={dropped} driver_hits={driver.kvcached_fault_hits()}", flush=True)
    elif case == "state-gil":
        formatting = threading.Event()

        class CallbackError(RuntimeError):
            def __str__(self):
                formatting.set()
                # prealloc_worker holds its native mutex while formatting this.
                time.sleep(0.3)
                return "recoverable callback error"

        def fail(_world_size, _offsets):
            raise CallbackError()

        allocator.set_use_worker_ipc(True)
        allocator.set_broadcast_map_callback(fail)
        allocator.start_prealloc_thread()
        assert formatting.wait(5)
        assert allocator.get_transaction_state()["state"] == "HEALTHY"
        allocator.stop_prealloc_thread()
    elif case in ("callback", "fatal-callback"):
        error_type = MapQuarantinedError if case == "callback" else StateConsistencyError

        def fail(_world_size, _offsets):
            raise error_type("typed IPC failure")

        allocator.set_use_worker_ipc(True)
        allocator.set_broadcast_map_callback(fail)
        with pytest.raises(error_type):
            allocator.alloc_page()
        state = allocator.get_transaction_state()
        assert state["quarantined_page_ids"] == [0]
        if case == "fatal-callback":
            with pytest.raises(StateConsistencyError):
                allocator.get_num_free_pages()
            assert state["state"] == "FAILED"
        else:
            assert allocator.get_num_free_pages() == 3
            assert state["state"] == "DEGRADED"
            allocator.set_use_worker_ipc(False)
            assert allocator.alloc_page().page_id == 1
    elif case == "serialize":
        from concurrent.futures import ThreadPoolExecutor

        first = allocator.alloc_page()
        entered = threading.Event()
        release = threading.Event()
        unmap_entered = threading.Event()

        def map_callback(_size, offsets):
            torch.cuda.set_device(device)
            entered.set()
            assert release.wait(5)
            assert vmm_ops.map_to_kv_tensors(offsets, 0)

        def unmap_callback(_size, offsets):
            torch.cuda.set_device(device)
            unmap_entered.set()
            assert vmm_ops.prepare_unmap_from_kv_tensors(offsets, "serialize", 0)
            assert vmm_ops.commit_unmap_from_kv_tensors("serialize", 0)

        allocator.set_use_worker_ipc(True)
        allocator.set_broadcast_map_callback(map_callback)
        allocator.set_broadcast_unmap_callback(unmap_callback)
        with ThreadPoolExecutor(max_workers=2) as executor:
            mapping = executor.submit(allocator.alloc_page)
            assert entered.wait(5)
            unmapping = executor.submit(allocator.free_page, first.page_id)
            try:
                assert not unmap_entered.wait(0.2)
            finally:
                release.set()
            assert mapping.result(timeout=5).page_id == 1
            unmapping.result(timeout=5)
        assert unmap_entered.is_set()
        assert allocator.get_transaction_state()["state"] == "HEALTHY"
    elif case == "commit-release":
        page = allocator.alloc_page()
        assert vmm_ops.prepare_unmap_from_kv_tensors([page.page_id * page_size], "release", 0)
        driver.kvcached_fault_release(2)
        with pytest.raises(StateConsistencyError, match="physical page release"):
            vmm_ops.commit_unmap_from_kv_tensors("release", 0)
        assert driver.kvcached_fault_hits() == 1
        with pytest.raises(StateConsistencyError, match="cannot abort"):
            vmm_ops.abort_unmap_from_kv_tensors("release", 0)
        # Retry the same transaction: already released handles must not be released twice.
        assert vmm_ops.commit_unmap_from_kv_tensors("release", 0)
        assert vmm_ops.commit_unmap_from_kv_tensors("release", 0)
    elif case in ("unmap", "release"):
        page = allocator.alloc_page()
        # Fail zero-page restoration, then fail restoring the original mapping.
        if case == "unmap":
            driver.kvcached_fault_arm(0, 0, 1)
        else:
            driver.kvcached_fault_release(1)
        with pytest.raises(StateConsistencyError):
            allocator.free_page(page.page_id)
        assert driver.kvcached_fault_hits() == (2 if case == "unmap" else 1)
        driver.kvcached_fault_arm(0, 0, 0)
        assert allocator.get_transaction_state()["state"] == "FAILED"
        with pytest.raises(StateConsistencyError):
            allocator.alloc_page()
    elif case == "manager":
        from kvcached.kv_cache_manager import KVCacheManager

        # Real manager and native allocator, without startup's null-block reserve.
        manager = object.__new__(KVCacheManager)
        manager.page_allocator = allocator
        manager.page_size = page_size
        manager.mem_size = 4 * page_size
        manager.block_mem_size = page_size // 4
        manager.num_avail_blocks = 0
        manager.avail_pages = {}
        manager.full_pages = {}
        manager.reserved_blocks = []
        manager.null_block = None
        manager.in_shrink = False
        manager.target_num_pages = None
        manager._lock = threading.RLock()
        manager._post_init_done = threading.Event()
        manager._post_init_done.set()
        from kvcached.lifecycle import LifecycleState
        manager._lifecycle = LifecycleState("vmm-policy-test")
        manager._lifecycle.mark_ready()
        driver.kvcached_fault_arm(0, 0, 2)
        assert manager.alloc(1) is None
        assert driver.kvcached_fault_hits() == 2
        driver.kvcached_fault_arm(0, 0, 0)
        assert manager.available_size() == 12
        with pytest.raises(QuarantinedResizeError):
            manager.resize(3 * page_size)
        assert not manager.in_shrink
        assert manager.target_num_pages is None
        assert manager.available_size() == 12
        for expected in ([4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]):
            assert manager.alloc(4) == expected
        manager.free(list(range(4, 16)))
        assert manager.available_size() == 12
        assert allocator.get_transaction_state()["quarantined_page_ids"] == [0]
        allocator.set_use_worker_ipc(True)

        def fatal(_size, _offsets):
            raise StateConsistencyError("unconfirmed peer")

        allocator.set_broadcast_map_callback(fatal)
        with pytest.raises(StateConsistencyError, match="unconfirmed peer"):
            manager.alloc(1)
        with pytest.raises(StateConsistencyError):
            manager.alloc(1)
    else:
        # Reservation precedes mapping. Either allocation plus release fails,
        # or V mapping and its zero-page restoration fail. Other calls are real.
        driver.kvcached_fault_arm(2, 0, 0) if case == "rollback-release" else driver.kvcached_fault_arm(0, 0, 2)
        if case == "rollback-release":
            driver.kvcached_fault_release(1)
        if case == "prealloc":
            allocator.start_prealloc_thread()
            deadline = time.monotonic() + 10
            while not allocator.get_transaction_state()["quarantined_pages"] and time.monotonic() < deadline:
                time.sleep(0.01)
            allocator.stop_prealloc_thread()
        else:
            with pytest.raises(MapQuarantinedError):
                allocator.alloc_page()
        assert driver.kvcached_fault_hits() == 2
        driver.kvcached_fault_arm(0, 0, 0)
        state = allocator.get_transaction_state()
        expected = [0, 1] if case == "prealloc" else [0]
        assert state["quarantined_page_ids"] == expected, state
        assert state["state"] == "DEGRADED"
        assert allocator.get_num_free_pages() == 4 - len(expected)
        assert state["retained_bytes_upper_bound"] == len(expected) * page_size * 4
        allocator.reset_free_page_order()
        with pytest.raises(QuarantinedResizeError):
            allocator.resize(3 * page_size)
        assert allocator.resize(4 * page_size)
        pages = [allocator.alloc_page() for _ in range(4 - len(expected))]
        assert [p.page_id for p in pages] == list(range(len(expected), 4))
        for page in pages:
            for tensor in tensors:
                data = tensor.view(-1)
                for base in (0, data.numel() // 2):
                    start = base + page.page_id * page_size // data.element_size()
                    data[start:start + 128].fill_(7)
                    assert bool((data[start:start + 128] == 7).all())
        torch.cuda.synchronize(device)
        allocator.free_pages([p.page_id for p in pages])
        assert allocator.get_num_free_pages() == 4 - len(expected)
    driver.kvcached_fault_arm(0, 0, 0)
    allocator.stop_prealloc_thread()
    torch.cuda.synchronize(device)
    vmm_ops.shutdown_kvcached()
    print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    _native_case(sys.argv[1])
