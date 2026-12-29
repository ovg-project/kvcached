# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Ascend VMM checks. Select idle devices explicitly and run without xdist."""

import multiprocessing
import os
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

PAGE = 2 * 1024 * 1024
pytestmark = pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_TESTS") != "1",
    reason="requires an explicitly selected Ascend device",
)


def _isolated(tmp_path, case):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    assert all(item.isdigit() for item in visible), "Select idle Ascend devices"
    if case == "ranks":
        assert len(set(visible)) >= 2
    env = dict(os.environ, KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path),
               KVCACHED_IPC_NAME=f"ascend-check-{case}-{os.getpid()}",
               KVCACHED_AUTOPATCH="0", ENABLE_KVCACHED="false")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), case],
                   env=env, check=True, timeout=180)


def test_placeholder_alias_and_private_rebind(tmp_path):
    _isolated(tmp_path, "alias")


@pytest.mark.skipif(os.getenv("KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS") != "1",
                    reason="requires two selected Ascend devices")
def test_two_rank_rejection_and_retry(tmp_path):
    _isolated(tmp_path, "ranks")


def _alias():
    import torch
    import torch_npu  # noqa: F401

    from kvcached import vmm_ops as vmm

    for contiguous in (False, True):
        vmm.init_kvcached("npu:0", PAGE, contiguous)
        try:
            tensors = vmm.create_kv_tensors(8 * PAGE, 1, "npu:0", 2, 1)
            step = vmm.kv_mapping_page_size()
            views = [t[i:i + 512].view(torch.uint8)
                     for t in tensors for i in range(0, t.numel(), step)]
            ptrs = [t.data_ptr() for t in views]
            assert len(set(ptrs)) == len(views) >= 3

            # Deliberate alias probe in a disposable process only. A serving
            # client must never write a placeholder. Its initial bytes are unspecified.
            views[-1].fill_(13)
            torch.npu.synchronize()
            assert all(t.cpu().tolist() == [13] * 512 for t in views)
            assert vmm.map_to_kv_tensors([0])
            views[0].fill_(41)
            views[-1].fill_(29)
            torch.npu.synchronize()
            assert views[0].cpu().tolist() == [41] * 512
            assert views[1].cpu().tolist() == [29] * 512
            assert vmm.unmap_from_kv_tensors([0])
            assert views[0].cpu().tolist() == [29] * 512
            assert ptrs == [t.data_ptr() for t in views]
            assert vmm.physical_budget_state()["instance_charged_bytes"] == 0
        finally:
            torch.npu.synchronize()
            vmm.shutdown_kvcached()


def _worker(rank, pipe):
    import torch
    import torch_npu  # noqa: F401

    from kvcached import tp_ipc_util as ipc, vmm_ops as vmm

    device = f"npu:{rank}"
    vmm.init_kvcached(device, PAGE, False)
    try:
        tensor = vmm.create_kv_tensors(4 * PAGE, 1, device, 1, 1)[0].view(torch.uint8)
        assert vmm.map_to_kv_tensors([0])
        tensor[:512].fill_(17 + rank)
        torch.npu.synchronize()
        ipc.start_worker_listener_thread(rank, device_index=rank)
        pipe.send(vmm.current_device_pci_bus_id())
        while True:
            action, value = pipe.recv()
            if action == "stop":
                break
            if action == "limit":
                denied, rev = value
                limit = PAGE if denied == rank else 4 * PAGE
                assert vmm.set_instance_budget_limit(limit, rev) == "applied"
            elif action == "write":
                fresh = tensor[PAGE:PAGE + 512]
                fresh.fill_(value + rank)
                torch.npu.synchronize()
                assert fresh.cpu().tolist() == [value + rank] * 512
            else:
                assert action == "check"
            assert tensor[:512].cpu().tolist() == [17 + rank] * 512
            pipe.send(vmm.physical_budget_state()["instance_charged_bytes"])
        assert ipc.stop_worker_listener_threads()
        assert vmm.unmap_from_kv_tensors([0])
        assert vmm.physical_budget_state()["instance_charged_bytes"] == 0
    finally:
        ipc.stop_worker_listener_threads()
        torch.npu.synchronize()
        vmm.shutdown_kvcached()
        pipe.close()


def _ranks():
    from kvcached import tp_ipc_util as ipc

    ctx = multiprocessing.get_context("spawn")
    workers = []
    pipes: list[Connection] = []

    def receive():
        results = []
        for pipe in pipes:
            assert pipe.poll(90), "timed out waiting for worker"
            results.append(pipe.recv())
        return results

    def expect(action, pages, value=None):
        for pipe in pipes:
            pipe.send((action, value))
        assert receive() == [pages * PAGE] * 2

    try:
        for rank in range(2):
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=_worker, args=(rank, child))
            worker.start()
            child.close()
            workers.append(worker)
            pipes.append(parent)
        assert len(set(receive())) == 2
        for rank in (0, 1):
            expect("limit", 1, (rank, 2 * rank + 1))
            with pytest.raises(ipc.CapacityRejected):
                ipc.broadcast_map_to_kv_tensors(2, [PAGE])
            expect("check", 1)
            expect("limit", 1, (None, 2 * rank + 2))
            ipc.broadcast_map_to_kv_tensors(2, [PAGE])
            expect("write", 2, 73 + 2 * rank)
            ipc.broadcast_unmap_from_kv_tensors(2, [PAGE])
            expect("check", 1)
        for pipe in pipes:
            pipe.send(("stop", None))
        for worker in workers:
            worker.join(20)
            assert worker.exitcode == 0
    finally:
        for pipe in pipes:
            pipe.close()
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(10)


if __name__ == "__main__":
    assert os.environ["KVCACHED_RUN_ASCEND_TESTS"] == "1"
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if sys.argv[1] == "ranks":
        assert os.environ["KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS"] == "1"
    {"alias": _alias, "ranks": _ranks}[sys.argv[1]]()
