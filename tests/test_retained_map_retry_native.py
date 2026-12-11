# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Real mappings retry at zero fresh headroom without losing batch ownership."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import test_vmm_failure_policy

fault_library = test_vmm_failure_policy.fault_library


def _run_cuda_case(*args, **overrides):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires native CUDA VMM")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0",
               KVCACHED_CONTIGUOUS_LAYOUT="false", KVCACHED_PAGE_SIZE_MB="2",
               KVCACHED_MIN_RESERVED_PAGES="2", KVCACHED_MAX_RESERVED_PAGES="0",
               KVCACHED_IPC_NAME=f"retained-{os.getpid()}-{'-'.join(args)}")
    env.update(overrides)
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS {'/'.join(args)}" in result.stdout.splitlines()


@pytest.mark.parametrize("source,consumer", [
    # Exercise both producers with both consumers, including both handoffs.
    ("foreground", "foreground"), ("foreground", "background"),
    ("background", "foreground"), ("background", "background"),
    ("foreground", "gil"), ("background", "fatal"),
    ("background", "resize"), ("background", "resize_fatal"), ("background", "resize_quarantined"),
    ("background", "fresh"), ("background", "exact"), ("background", "mixed"),
    ("background", "mixed_contended"), ("background", "mixed_transient"),
])
def test_retained_batch_retry(fault_library, source, consumer):
    _run_cuda_case(source, consumer,
                   LD_PRELOAD=str(fault_library),
                   KVCACHED_MAX_RESERVED_PAGES="2" if consumer in ("mixed_contended", "mixed_transient") else "0")


PAGE = 2 * 1024 * 1024


def _new_manager(*, prealloc=False, reserve_null=False, world_size=1):
    from kvcached.kv_cache_manager import KVCacheManager

    return KVCacheManager(32, 1, PAGE // 4, 1, num_kv_buffers=1, page_size=PAGE,
                          enable_page_prealloc=prealloc, defer_initial_preallocation=True,
                          reserve_null_block=reserve_null, world_size=world_size)


def _write_read(tensor, offset, value):
    import torch

    view = tensor[offset:offset + 128]
    view.fill_(value)
    assert torch.all(view == value).item()


def _wait_for(predicate):
    import time

    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline, "native retry did not settle"
        time.sleep(0.01)


def _case(tensor, source, consumer):
    import ctypes
    import threading
    from types import SimpleNamespace

    from kvcached import vmm_ops as vmm
    from kvcached.errors import (
        MapQuarantinedError,
        MapRetainedError,
        QuarantinedResizeError,
        StateConsistencyError,
    )
    from kvcached.lifecycle import LifecyclePhase

    retry_mixed = consumer in ("mixed_contended", "mixed_transient")
    mixed = consumer == "mixed" or retry_mixed
    manager = _new_manager(prealloc="background" in (source, consumer))
    manager.wait_ready(timeout=5)
    allocator = manager.page_allocator
    allocator.set_use_worker_ipc(True)
    calls: list[tuple[int, ...]] = []
    required = []
    unmapped = []
    formatting, release_format = threading.Event(), threading.Event()

    class SlowError(RuntimeError):
        def __str__(self):
            formatting.set()
            assert release_format.wait(10), "error formatting was not released"
            return "ordinary Python callback failure"

    driver = ctypes.CDLL(None)
    driver.kvcached_fault_zero_free_memory.argtypes = [ctypes.c_int]

    def map_pages(world_size, offsets):
        if calls and tuple(offsets) != calls[0]:
            assert consumer == "fresh" or mixed, "retry used a fresh page at zero headroom"
            assert offsets == [2 * PAGE], "a retained batch was split or reused"
            if mixed:
                # The coordinator has no room; this worker owns the real grant.
                driver.kvcached_fault_zero_free_memory(0)
        calls.append(tuple(offsets))
        transaction = f"retry-{len(calls)}"
        prepared = vmm.prepare_map_to_kv_tensors(transaction, offsets, 0)
        assert prepared["success"]
        required.append(prepared["required_bytes"])
        assert vmm.commit_prepared_map(transaction, 0)["success"]
        if len(calls) == 1:
            driver.kvcached_fault_zero_free_memory(1)
            raise MapRetainedError("controlled peer commit failure after local mapping")
        if len(calls) == 2 and not mixed:
            if consumer in ("fatal", "resize_fatal"):
                raise StateConsistencyError("retry outcome is unknown")
            if consumer == "resize_quarantined":
                raise MapQuarantinedError("unpublished mapping quarantined")
            if consumer == "gil":
                raise SlowError()
            raise RuntimeError("peer still has no capacity")

    def unmap_pages(world_size, offsets):
        assert vmm.unmap_from_kv_tensors(offsets, 0)
        unmapped.append(tuple(offsets))

    allocator.set_broadcast_map_callback(map_pages)
    allocator.set_broadcast_unmap_callback(unmap_pages)
    try:
        if source == "background":
            allocator.start_prealloc_thread()
            _wait_for(lambda: allocator.get_num_retryable_pages() == 2)
            allocator.stop_prealloc_thread()
            batch_pages = 2
        else:
            assert manager.alloc(1) is None
            batch_pages = 1
        assert allocator.get_num_retryable_pages() == batch_pages
        assert allocator.get_num_free_pages() == 8
        assert allocator.get_transaction_state()["retained_bytes_upper_bound"] == batch_pages * PAGE
        allocator.trim()
        assert allocator.get_num_retryable_pages() == batch_pages
        # The driver shim reports zero free memory to both the manager and
        # native preallocator. All actual retry mappings already exist locally.
        assert allocator.get_avail_physical_pages() == 0
        manager._avail_physical_pages_cache = None
        assert manager.available_size() == batch_pages * 4
        # A three-quarter-page block leaves one usable ID on either retained batch size.
        manager.block_mem_size = 3 * PAGE // 4
        assert manager.available_size() == 1
        assert allocator.get_allocatable_block_capacity(manager.block_mem_size, 0, 0) == 0
        manager.block_mem_size = PAGE // 4
        if mixed:
            # Force the native budget to two pages. Only the spare from the
            # retained batch can pay for the fresh ID, which is requested first.
            assert vmm.set_instance_budget_limit(2 * PAGE, 1, 0) == "applied"
            manager._avail_physical_pages_cache = None

            forced = []

            def worker_quota(*, force=False):
                state = vmm.physical_budget_state()
                room = state["instance_limit_bytes"] - state["instance_charged_bytes"]
                if force:
                    forced.append(room)
                return [{"available_bytes": max(0, room), "signed_available_bytes": room, "page_bundle_bytes": PAGE}]

            def retry_headroom():
                room = worker_quota(force=True)[0]["signed_available_bytes"] // PAGE
                if consumer == "mixed_transient" and len(forced) == 1:
                    raise RuntimeError("temporary worker control timeout")
                return None if consumer == "mixed_contended" and len(forced) == 1 else room

            setattr(manager, "_runtime_control", SimpleNamespace(
                worker_ipc=True, poll=worker_quota, exact_retry_headroom=retry_headroom, apply=lambda: None))
            assert manager._get_cached_avail_physical_pages() == 0
            assert manager.exact_recovery_quote([8, 4]) == (0, [], 0)
            assert manager.can_alloc_exact([8, 4])
            if retry_mixed:
                assert manager.alloc_exact([8, 4]) is None
                assert allocator.get_num_retryable_pages() == 0
                assert allocator.get_num_reserved_pages() == 2
                assert not unmapped
                assert manager.can_alloc_exact([8, 4])
            assert manager.alloc_exact([8, 4]) == [8, 4]
            assert not manager._pending_exact_retry_pages
            assert calls == [(0, PAGE), (0, PAGE), (2 * PAGE,)]
            assert unmapped == [(0,)]
            assert forced == ([0, 0, 0] if retry_mixed else [0])
            for block in [8, 4]:
                _write_read(tensor, block * (PAGE // 4), 41)
            manager.free([8, 4])
            allocator.trim()
        elif consumer == "exact":
            # No local headroom. An unrelated ID must leave the batch alone,
            # and an exact retry of its second ID must replay both offsets.
            assert not manager.can_alloc_exact([8])
            assert manager.alloc_exact([8]) is None
            assert manager.can_alloc_exact([4])
            assert allocator.try_alloc_page_at(2) is None
            assert len(calls) == 1
            assert allocator.exact_recovery_quote([1]) == (0, [], 0)
            assert allocator.exact_recovery_quote([2]) == (PAGE, [], 0)
            with pytest.raises(RuntimeError, match="peer still has no capacity"):
                allocator.try_alloc_page_at(1)
            assert allocator.get_num_retryable_pages() == 2
            assert manager.alloc_exact([4]) == [4]
            assert calls == [(0, PAGE)] * 3
            assert allocator.try_alloc_page_at(0).page_id == 0
            assert len(calls) == 3
            _write_read(tensor, PAGE, 37)
            manager.free([4])
            allocator.free_page(0)
            allocator.trim()
        elif consumer == "fresh":
            driver.kvcached_fault_zero_free_memory(0)
            blocks = manager.alloc(1)
            assert blocks == [8]
            assert calls == [(0, PAGE), (0, PAGE), (2 * PAGE,)]
            assert allocator.get_num_retryable_pages() == 2
            _write_read(tensor, 2 * PAGE, 29)
            manager.free(blocks)
            # A later allocation can still adopt the original, unsplit batch.
            blocks = manager.alloc(1)
            assert blocks == [0] and calls[-1] == calls[0]
            assert allocator.get_num_retryable_pages() == 0
            manager.free(blocks)
            allocator.trim()
            assert allocator.get_num_free_pages() == 8
            assert required == [2 * PAGE, 0, PAGE, 0]
        elif consumer == "resize":
            # The engine stays idle: only quota polling can drive recovery.
            # A still-failing peer must not complete the shrink or drop ownership.
            assert not manager._resize(0)
            assert manager.in_shrink and manager.target_num_pages == 0
            assert len(calls) == 2 and not unmapped
            assert allocator.get_num_retryable_pages() == batch_pages
            assert allocator.get_num_free_pages() == 8
            assert manager._resize(0)
            assert len(calls) == 3 and unmapped == [calls[0]]
            assert allocator.get_num_retryable_pages() == 0
            assert allocator.get_num_free_pages() == 0
            assert allocator.get_num_reserved_pages() == 0
        elif consumer == "resize_quarantined":
            with pytest.raises(QuarantinedResizeError, match="quarantined"):
                manager._resize(0)
            assert len(calls) == 2 and not unmapped
            assert allocator.get_num_retryable_pages() == 0
            with pytest.raises(QuarantinedResizeError):
                manager._resize(0)
            assert len(calls) == 2
        elif consumer in ("fatal", "resize_fatal"):
            with pytest.raises(StateConsistencyError, match="unknown"):
                if consumer == "resize_fatal":
                    manager._resize(0)
                else:
                    manager.alloc(1)
            assert manager.lifecycle_phase is LifecyclePhase.FAILED
            assert allocator.get_transaction_state()["state"] == "FAILED"
            assert allocator.get_num_retryable_pages() == 0
            with pytest.raises(StateConsistencyError):
                manager.alloc(1)
        else:
            if consumer == "background":
                allocator.start_prealloc_thread()
                _wait_for(lambda: len(calls) >= 2 and allocator.get_num_retryable_pages() == batch_pages)
                allocator.stop_prealloc_thread()
                allocator.start_prealloc_thread()
                _wait_for(lambda: allocator.get_num_reserved_pages() == batch_pages)
                allocator.stop_prealloc_thread()
            elif consumer == "gil":
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=1) as executor:
                    retry = executor.submit(manager.alloc, 1)
                    try:
                        assert formatting.wait(5)
                        assert allocator.get_num_retryable_pages() == 0
                    finally:
                        release_format.set()
                    assert retry.result(timeout=5) is None
            else:
                assert manager.alloc(1) is None
                assert allocator.get_num_retryable_pages() == batch_pages
            blocks = manager.alloc(1)
            assert blocks == [0]
            assert allocator.get_num_retryable_pages() == 0
            assert allocator.get_num_free_pages() == 7
            _write_read(tensor, 0, 23)
            manager.free(blocks)
            allocator.trim()
            assert allocator.get_num_free_pages() == 8
            assert allocator.get_num_reserved_pages() == 0
            assert allocator.resize(4 * PAGE)
        assert required[0] == batch_pages * PAGE
        if consumer != "fresh" and not mixed:
            assert all(value == 0 for value in required[1:]), required
    finally:
        driver.kvcached_fault_zero_free_memory(0)
        manager.shutdown()


def test_clear_preserves_page_zero_after_retained_map():
    _run_cuda_case("clear", KVCACHED_PAGE_PREALLOC_ENABLED="false",
                   KVCACHED_MIN_RESERVED_PAGES="0")


def _background_unknown_case():
    import threading

    from kvcached import tp_ipc_util as ipc
    from kvcached.lifecycle import LifecyclePhase

    manager = _new_manager(prealloc=True)
    failed = threading.Event()

    def lose_reply(world_size, offsets):
        try:
            ipc._fail_unresolved_map_transaction("background", offsets, 0, "prepare", ["lost"])
        finally:
            failed.set()

    try:
        manager.wait_ready(timeout=5)
        manager.page_allocator.set_use_worker_ipc(True)
        manager.page_allocator.set_broadcast_map_callback(lose_reply)
        manager.page_allocator.start_prealloc_thread()
        assert failed.wait(10)
        with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="background"):
            manager.available_size()
        assert manager.lifecycle_phase is LifecyclePhase.FAILED
        with pytest.raises(ipc.MapTransactionOutcomeUnknownError):
            manager.wait_ready()
    finally:
        manager.shutdown()


def _clear_case(tensor):
    import torch

    from kvcached import kv_cache_manager as manager_module, tp_ipc_util as ipc, vmm_ops as vmm
    from kvcached.errors import MapRetainedError

    calls = []
    unmapped = []

    def map_pages(world_size, offsets, *args, **kwargs):
        calls.append(tuple(offsets))
        if offsets == [0] and calls.count((0,)) == 2:
            raise RuntimeError("peer is temporarily full")
        transaction = f"clear-{len(calls)}"
        assert vmm.prepare_map_to_kv_tensors(transaction, offsets, 0)["success"]
        assert vmm.commit_prepared_map(transaction, 0)["success"]
        if calls.count(tuple(offsets)) == 1:
            raise MapRetainedError("peer failed after local map")

    def unmap_pages(world_size, offsets, *args, **kwargs):
        assert vmm.unmap_from_kv_tensors(offsets, 0)
        unmapped.append(tuple(offsets))

    setattr(ipc, "broadcast_map_to_kv_tensors", map_pages)
    setattr(ipc, "broadcast_unmap_from_kv_tensors", unmap_pages)
    manager_module.broadcast_kv_tensors_created = lambda *args, **kwargs: True
    manager = _new_manager(reserve_null=True, world_size=2)
    try:
        manager.wait_ready(timeout=10)
        assert manager.null_block == [0] and calls == [(0,)] * 3
        assert manager.alloc(1) == [1]
        _write_read(tensor, PAGE // 4, 53)
        manager.free([1])
        padding = tensor[:128]
        padding.fill_(23)
        torch.cuda.synchronize()
        assert manager.alloc(4) is None
        assert calls[3:] == [(PAGE,)]
        assert manager.page_allocator.get_num_retryable_pages() == 1
        manager.clear()
        manager.wait_ready(timeout=5)
        assert calls[3:] == [(PAGE,), (PAGE,)]
        assert unmapped == [(PAGE,)]
        assert manager.null_block == [0] and torch.all(padding == 23).item()
        assert manager.page_allocator.get_num_retryable_pages() == 0
        block = manager.alloc(1)
        assert block == [1]
        _write_read(tensor, PAGE // 4, 17)
        manager.free(block)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("mode", ["queued", "background_unknown", "quota", "quota_null", "quota_busy", "quota_busy_null",
                                  "quota_cache", "quota_reserve", "quota_exact", "quota_impossible_exact"])
def test_retained_recovery_boundaries(mode):
    reserve = mode in ("quota_reserve", "quota_exact", "quota_impossible_exact")
    _run_cuda_case(mode, KVCACHED_PAGE_PREALLOC_ENABLED="false",
                   KVCACHED_MAX_RESERVED_PAGES="1" if reserve else "0")


def _queued_case(tensor):
    """Real native batches with a constructed peer that cannot recover two pages."""
    from kvcached import vmm_ops as vmm
    from kvcached.errors import MapRetainedError

    allocator = vmm.PageAllocator(1, 3 * PAGE, PAGE, contiguous_layout=False,
                                  enable_page_prealloc=True, num_kv_buffers=1,
                                  ipc_name=os.environ["KVCACHED_IPC_NAME"])
    allocator.set_use_worker_ipc(True)
    calls: list[tuple[int, ...]] = []
    recover_large = False

    def map_pages(world_size, offsets):
        calls.append(tuple(offsets))
        if offsets == [0, PAGE] and len(calls) > 1 and not recover_large:
            raise RuntimeError("peer cannot reserve two pages")
        transaction = f"queued-{len(calls)}"
        assert vmm.prepare_map_to_kv_tensors(transaction, offsets, 0)["success"]
        assert vmm.commit_prepared_map(transaction, 0)["success"]
        if calls.count(tuple(offsets)) == 1:
            raise MapRetainedError("controlled peer failure after local mapping")

    allocator.set_broadcast_map_callback(map_pages)
    allocator.set_broadcast_unmap_callback(
        lambda world_size, offsets: vmm.unmap_from_kv_tensors(offsets, 0))
    try:
        allocator.start_prealloc_thread()
        _wait_for(lambda: allocator.get_num_retryable_pages() == 2)
        allocator.stop_prealloc_thread()
        with pytest.raises(MapRetainedError):
            allocator.alloc_page()
        assert allocator.get_num_retryable_pages() == 3
        # No fresh IDs remain. A failed two-page retry must rotate behind the
        # retained one-page batch, which can recover on the next attempt.
        with pytest.raises(RuntimeError, match="cannot reserve two pages"):
            allocator.alloc_page()
        recovered = allocator.alloc_page()
        assert recovered.page_id == 2
        assert calls[-1] == (2 * PAGE,)
        assert allocator.get_num_retryable_pages() == 2
        _write_read(tensor, 2 * PAGE, 41)
        allocator.free_page(recovered.page_id)
        recover_large = True
        assert allocator.resize(0)
        assert allocator.get_num_retryable_pages() == 0
        assert allocator.get_num_free_pages() == 0
    finally:
        allocator.stop_prealloc_thread()


def _retain_on_peer(allocator):
    from kvcached import vmm_ops as vmm
    from kvcached.errors import MapRetainedError, MapRetainedQuotaError

    calls = []

    def map_pages(world_size, offsets):
        calls.append(tuple(offsets))
        if len(calls) == 1:
            raise MapRetainedError("peer retained the batch before this rank mapped it")
        transaction = f"quota-{len(calls)}"
        prepared = vmm.prepare_map_to_kv_tensors(transaction, offsets, 0)
        if not prepared["success"]:
            assert prepared["quota_rejections"] == 1
            error = MapRetainedQuotaError if prepared["quota_recovery_impossible"] else MapRetainedError
            raise error("peer quota prevents recovery")
        assert vmm.commit_prepared_map(transaction, 0)["success"]

    allocator.set_use_worker_ipc(True)
    allocator.set_broadcast_map_callback(map_pages)
    allocator.set_broadcast_unmap_callback(lambda world_size, offsets: vmm.unmap_from_kv_tensors(offsets, 0))
    return calls


def _quota_case(tensor, mode):
    """Real grants/control; the initial retained peer is simulated."""
    from kvcached import vmm_ops as vmm
    from kvcached.runtime_control import RuntimeControl

    reserve_null = mode.endswith("_null")
    cached = mode == "quota_cache"
    transient = "busy" in mode or cached
    floor = PAGE if reserve_null else 0
    manager = _new_manager(reserve_null=reserve_null)

    def publish(size):
        result = manager.set_memory_limit(size)
        assert result["accepted"]
        runtime.poll(force=True)
        manager.apply_resize_target()
        runtime.poll(force=True)

    try:
        manager.wait_ready(timeout=5)
        runtime = RuntimeControl(manager, worker_ipc=False, can_shrink=True,
                                 expected_participants=1)
        setattr(manager, "_runtime_control", runtime)
        pinned = manager.alloc(3) if transient and reserve_null else []
        first = manager.alloc(4) if transient else []
        second = manager.alloc(4) if transient else []
        assert pinned is not None and first is not None and second is not None
        calls = _retain_on_peer(manager.page_allocator)
        request = 4 if reserve_null and not transient else 1
        assert manager.alloc(request) is None
        assert manager.page_allocator.get_num_retryable_pages() == 1
        if transient:
            publish(floor + 2 * PAGE)
            assert manager.memory_limit_state()["status"] == "pending"
            assert runtime.current[0]["failed"] == 0
            assert manager.page_allocator.get_num_retryable_pages() == 1
            if cached:
                class CacheOwner:
                    def __init__(self):
                        self.evictions = 0

                    def evict(self):
                        if manager.shrink_excess_pages() and self.evictions == 0:
                            self.evictions += 1
                            manager.free(first)

                owner = CacheOwner()
                manager._register_shrink_reclaimer(owner.evict)
                manager.reclaim_for_shrink()
                assert owner.evictions == 1
            else:
                manager.free(first)
                manager.trim()
            runtime.poll(force=True)
            manager.apply_resize_target()
            runtime.poll(force=True)
            assert manager.memory_limit_state()["status"] == "converged"
            assert manager.page_allocator.get_num_retryable_pages() == 0
            _write_read(tensor, second[0] * (PAGE // 4), 47)
            manager.free(second)
            manager.free(pinned)
            publish(floor)
            assert manager.memory_limit_state()["status"] == "converged"
            return
        publish(floor)
        failed = manager.memory_limit_state()
        assert failed["status"] == "failed", failed
        assert runtime.current[0]["failure_reason"] == "retained_mapping_exceeds_limit"
        assert vmm.physical_budget_state()["instance_limit_bytes"] == floor
        assert vmm.physical_budget_state()["instance_charged_bytes"] == floor
        for _ in range(3):
            manager.apply_resize_target()
        assert len(calls) == 2
        assert manager.page_allocator.get_num_retryable_pages() == 1
        publish(8 * PAGE)
        blocks = manager.alloc(request)
        assert blocks is not None and len(blocks) == request
        _write_read(tensor, blocks[-1] * (PAGE // 4), 43)
        manager.free(blocks)
        publish(floor)
        assert manager.memory_limit_state()["status"] == "converged"
        assert manager.page_allocator.get_num_retryable_pages() == 0
    finally:
        manager.shutdown()


def _reserved_quota_case(tensor, mode):
    """A native reserve funds recoverable retries and survives an impossible quota."""
    from kvcached import vmm_ops as vmm
    from kvcached.errors import MapRetainedError, MapRetainedQuotaError

    allocator = vmm.PageAllocator(1, 8 * PAGE, PAGE, contiguous_layout=False,
                                  enable_page_prealloc=False, num_kv_buffers=1,
                                  ipc_name=os.environ["KVCACHED_IPC_NAME"])
    first = allocator.alloc_page()
    live = allocator.alloc_page()
    calls = _retain_on_peer(allocator)
    with pytest.raises(MapRetainedError):
        allocator.alloc_page()
    allocator.free_page(first.page_id)
    assert allocator.get_num_reserved_pages() == 1
    impossible = mode == "quota_impossible_exact"
    limit = 0 if impossible else 2 * PAGE
    assert vmm.set_instance_budget_limit(limit, 1, 0) == "applied"
    if impossible:
        with pytest.raises(MapRetainedQuotaError):
            allocator.try_alloc_page_at(2)
        assert calls == [(2 * PAGE,)] * 2
        assert allocator.get_num_reserved_pages() == 1
        idle = allocator.try_alloc_page_at(first.page_id)
        assert idle.page_id == first.page_id
        allocator.free_page(idle.page_id)
        limit = 3 * PAGE
        assert vmm.set_instance_budget_limit(limit, 2, 0) == "applied"
    if mode != "quota_reserve":
        recovered = allocator.try_alloc_page_at(2)
        assert calls == [(2 * PAGE,)] * 3
    else:
        assert allocator.resize(2 * PAGE)
        recovered = allocator.alloc_page()
    assert allocator.get_num_retryable_pages() == 0
    assert vmm.physical_budget_state()["instance_charged_bytes"] == limit
    assert recovered.page_id == 2
    for pid in (live.page_id, recovered.page_id):
        _write_read(tensor, pid * PAGE, 59)
    allocator.free_pages([live.page_id, recovered.page_id])
    allocator.trim()


def _run_child(mode, *args):
    from kvcached import vmm_ops as vmm

    pages = 3 if mode == "queued" else 8
    vmm.init_kvcached("cuda:0", PAGE, False)
    try:
        (tensor,) = vmm.create_kv_tensors(pages * PAGE, 1, "cuda:0", 1, 1)
        if mode == "clear":
            _clear_case(tensor)
        elif mode == "background_unknown":
            _background_unknown_case()
        elif mode == "queued":
            _queued_case(tensor)
        elif mode in ("quota_reserve", "quota_exact", "quota_impossible_exact"):
            _reserved_quota_case(tensor, mode)
        elif mode.startswith("quota"):
            _quota_case(tensor, mode)
        else:
            _case(tensor, mode, *args)
        print(f"PASS {'/'.join((mode, *args))}", flush=True)
    finally:
        vmm.shutdown_kvcached()


if __name__ == "__main__":
    _run_child(*sys.argv[1:])
