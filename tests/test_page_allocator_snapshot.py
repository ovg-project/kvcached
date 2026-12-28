# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import os
import threading
import time

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA build of the native extension", allow_module_level=True)

from kvcached.vmm_ops import PageAllocator  # noqa: E402


def test_manager_keeps_both_pages_until_last_cross_page_block_is_freed(monkeypatch):
    from kvcached import kv_cache_manager as kcm, vmm_ops

    mib = 1024 * 1024
    page = 2 * mib
    block = 3 * page // 4
    name = f"cross-page-{os.getpid()}"
    monkeypatch.setattr(kcm.utils, "DEFAULT_IPC_NAME", name)
    monkeypatch.setattr(kcm, "CONTIGUOUS_LAYOUT", True)
    vmm_ops.init_kvcached("cuda:0", page, True, name)
    try:
        data = vmm_ops.create_kv_tensors(3 * page, 1, "cuda:0", 1, 1, 0, True, page)[0].view(torch.uint8).reshape(-1)
        manager = kcm.KVCacheManager(4, 1, block, 1, page_size=page, num_kv_buffers=1,
                                     reserve_null_block=True, enable_page_prealloc=False)
        try:
            manager.wait_ready(timeout=10)
            with monkeypatch.context() as ctx:
                ctx.setattr(manager, "available_size", lambda: pytest.fail("unneeded whole-pool scan"))
                ids = manager.alloc(3)
            assert ids is not None and set(ids) == {1, 2, 3}
            with monkeypatch.context() as ctx:
                ctx.setattr(manager._cross_page, "choose", lambda *a, **kw: pytest.fail("exhausted pool scan"))
                assert manager.alloc(1) is None
            data[block] = 11
            data[2 * block - 1] = 22
            manager.free([2, 3])
            assert manager.get_page_occupancy([0, 1, 2]) == {0: 2, 1: 1, 2: 0}
            assert data[block].item() == 11 and data[2 * block - 1].item() == 22
            manager.free([1])
            assert manager.page_allocator.get_num_inuse_pages() == 1
            assert manager.page_allocator.allocatable_page_ids(0, [0, 1, 2]) == [1, 2]
            assert manager.alloc_exact([1]) == [1]
            assert manager.page_allocator.allocatable_page_ids(0, [0, 1, 2]) == [2]
            manager.free([1])
        finally:
            manager.shutdown()
    finally:
        vmm_ops.shutdown_kvcached()


def test_allocatable_block_capacity_uses_actual_page_ids(tmp_path):
    mib = 1024 * 1024
    allocator = PageAllocator(
        num_layers=1,
        mem_size_per_layer=30 * mib,
        page_size=14 * mib,
        world_size=1,
        pp_rank=0,
        async_sched=False,
        contiguous_layout=True,
        enable_page_prealloc=False,
        num_kv_buffers=1,
        group_id=os.getpid(),
        ipc_name=str(tmp_path / "capacity-snapshot"),
    )
    try:
        assert allocator.allocatable_page_ids(1, [1, 0, 1, -1, 2]) == [0, 1]
        assert allocator.allocatable_page_snapshot() == ([0, 1], 0)
        assert allocator.get_allocatable_block_capacity(6 * mib, 0) == 0
        assert allocator.get_allocatable_block_capacity(6 * mib, 1) == 2
        assert allocator.get_allocatable_block_capacity(6 * mib, 2) == 3
        assert allocator.get_allocatable_block_capacity(6 * mib, 3) == 3
        assert allocator.get_allocatable_block_capacity(6 * mib, 2, 3) == 2
    finally:
        allocator.stop_prealloc_thread()
        assert allocator.release_shared_segment()


def test_page_state_stays_coherent_during_resize():
    page_size = 2 * 1024 * 1024
    lower_pages = 16
    upper_pages = 32
    allocator = PageAllocator(
        num_layers=1,
        mem_size_per_layer=upper_pages * page_size,
        page_size=page_size,
        world_size=1,
        pp_rank=0,
        async_sched=False,
        contiguous_layout=True,
        enable_page_prealloc=False,
        num_kv_buffers=1,
        group_id=os.getpid(),
        ipc_name=f"/kvcached-page-state-{os.getpid()}",
    )

    stop_snapshot = threading.Event()
    resize_done = threading.Event()
    snapshot_done = threading.Event()
    failures = []

    def resize_repeatedly():
        try:
            for _ in range(1_000):
                assert allocator.resize(lower_pages * page_size)
                assert allocator.resize(upper_pages * page_size)
        except BaseException as exc:
            failures.append(exc)
        finally:
            resize_done.set()

    def snapshot_repeatedly():
        try:
            while not stop_snapshot.is_set():
                state = allocator.get_page_state()
                total_pages = state["total_pages"]
                free_pages = state["free_pages"]
                inuse_pages = state["inuse_pages"]
                assert total_pages in (lower_pages, upper_pages)
                assert 0 <= free_pages <= total_pages
                assert inuse_pages == total_pages - free_pages
                assert state["reserved_pages"] == 0
                time.sleep(0)
        except BaseException as exc:
            failures.append(exc)
        finally:
            snapshot_done.set()

    resize_thread = threading.Thread(target=resize_repeatedly, daemon=True)
    snapshot_thread = threading.Thread(target=snapshot_repeatedly, daemon=True)
    snapshot_thread.start()
    resize_thread.start()

    assert resize_done.wait(timeout=20), "resize deadlocked with page-state snapshots"
    stop_snapshot.set()
    assert snapshot_done.wait(timeout=10), "page-state snapshot did not finish"
    resize_thread.join(timeout=0)
    snapshot_thread.join(timeout=0)
    assert failures == []
