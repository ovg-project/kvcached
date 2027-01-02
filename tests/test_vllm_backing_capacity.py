# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for vLLM KV pool whole-page backing capacity (issue #808).

When vLLM requests a ``num_gpu_blocks`` whose byte size is not a multiple of
the physical page size (for example 190 blocks of 64 KiB = 11.875 MiB with
2 MiB pages), passing ``num_gpu_blocks`` directly to ``KVCacheManager`` caused
``PageAllocator`` to truncate down to whole pages (5 pages = 160 block IDs,
159 usable after reserving null block 0). vLLM still advertised 189 usable
blocks, so requests needing 160..189 blocks timed out without an answer
(the initial prompt can fit in 159 blocks and stall during decode or after
preemption).
"""

from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import pytest

MIB = 1024 * 1024


class _StubInternalPage:
    def __init__(self, page_id: int, page_size: int) -> None:
        self.page_id = page_id
        self.page_size = page_size
        self.free_list: list[int] = []

    @staticmethod
    def get_block_range(page_id: int, page_size: int, block_mem_size: int) -> tuple[int, int]:
        start = (page_id * page_size + block_mem_size - 1) // block_mem_size
        end = ((page_id + 1) * page_size) // block_mem_size
        return (start, end)

    @staticmethod
    def get_num_blocks(page_size: int, block_mem_size: int) -> int:
        return page_size // block_mem_size

    def init(self, block_mem_size: int, max_block_id: int | None = None) -> None:
        start, end = self.get_block_range(self.page_id, self.page_size, block_mem_size)
        if max_block_id is not None:
            start = min(start, max_block_id)
            end = min(end, max_block_id)
        self.free_list = list(range(start, end))

    def num_free_blocks(self) -> int:
        return len(self.free_list)

    def alloc(self, n: int) -> list[int]:
        out, self.free_list = self.free_list[:n], self.free_list[n:]
        return out

    def free(self, block_id: int) -> None:
        self.free_list.append(block_id)

    def alloc_exact(self, block_ids: list[int]) -> bool:
        if any(b not in self.free_list for b in block_ids):
            return False
        for b in block_ids:
            self.free_list.remove(b)
        return True

    def has_free_blocks(self) -> bool:
        return bool(self.free_list)

    def full(self) -> bool:
        return not self.free_list

    def empty(self) -> bool:
        return False


class _StubPageAllocator:
    def __init__(self, num_layers: int, mem_size_per_layer: int, page_size: int, *args, **kwargs):
        self.num_layers = num_layers
        self.page_size = page_size
        self.num_total_pages = mem_size_per_layer // page_size
        self.free_pages = list(range(self.num_total_pages))
        self.reserved_pages: list[int] = []
        self.avail_physical_pages = self.num_total_pages

    def set_use_worker_ipc(self, *args, **kwargs) -> None:
        pass

    def set_broadcast_map_callback(self, *args, **kwargs) -> None:
        pass

    def set_broadcast_unmap_callback(self, *args, **kwargs) -> None:
        pass

    def start_mem_info_watcher(self) -> None:
        pass

    def stop_mem_info_watcher(self) -> None:
        pass

    def start_prealloc_thread(self) -> None:
        pass

    def stop_prealloc_thread(self) -> None:
        pass

    def request_preallocation(self) -> None:
        pass

    def check_and_get_resize_target(self, current_mem_size: int) -> int:
        return -1

    def get_resize_target(self) -> int:
        return -1

    def get_num_free_pages(self) -> int:
        return len(self.free_pages)

    def get_num_reserved_pages(self) -> int:
        return len(self.reserved_pages)

    def get_num_total_pages(self) -> int:
        return self.num_total_pages

    def get_avail_physical_pages(self) -> int:
        return self.avail_physical_pages

    def get_avail_physical_bytes(self) -> int:
        return self.avail_physical_pages * self.page_size

    def alloc_page(self) -> _StubInternalPage:
        pid = self.free_pages.pop(0)
        return _StubInternalPage(pid, self.page_size)

    def alloc_pages(self, count: int) -> list[_StubInternalPage]:
        return [self.alloc_page() for _ in range(count)]

    def try_alloc_page_at(self, page_id: int) -> _StubInternalPage | None:
        if page_id not in self.free_pages:
            return None
        self.free_pages.remove(page_id)
        return _StubInternalPage(page_id, self.page_size)

    def get_allocatable_block_capacity(
        self, block_mem_size: int, new_page_limit: int, max_block_id: int = -1
    ) -> int:
        cap = 0
        for pid in self.reserved_pages:
            start, end = _StubInternalPage.get_block_range(pid, self.page_size, block_mem_size)
            if max_block_id >= 0:
                start, end = min(start, max_block_id), min(end, max_block_id)
            cap += end - start
        for pid in self.free_pages[: max(0, new_page_limit)]:
            start, end = _StubInternalPage.get_block_range(pid, self.page_size, block_mem_size)
            if max_block_id >= 0:
                start, end = min(start, max_block_id), min(end, max_block_id)
            cap += end - start
        return cap


class _SyncThread:
    def __init__(self, target=None, args=(), kwargs=None, daemon=None) -> None:
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self) -> None:
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def join(self, timeout=None) -> None:
        pass


@pytest.fixture
def vllm_env(monkeypatch):
    def _kvcached_modules():
        return {
            name: mod
            for name, mod in sys.modules.items()
            if name == "kvcached" or name.startswith("kvcached.")
        }

    saved = _kvcached_modules()
    fake_vmm = types.ModuleType("kvcached.vmm_ops")
    fake_vmm.PageAllocator = _StubPageAllocator  # type: ignore[attr-defined]
    fake_vmm.InternalPage = _StubInternalPage  # type: ignore[attr-defined]
    fake_vmm.kv_tensors_created = lambda *a, **kw: True  # type: ignore[attr-defined]
    fake_vmm.map_to_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_vmm.unmap_from_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_vmm.create_kv_tensors = mock.MagicMock()  # type: ignore[attr-defined]
    fake_vmm.init_kvcached = mock.MagicMock()  # type: ignore[attr-defined]
    fake_vmm.shutdown_kvcached = mock.MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", fake_vmm)

    for target in (
        "kvcached.kv_cache_manager",
        "kvcached.integration.vllm.interfaces",
        "kvcached.integration.vllm.model_runner_v2",
    ):
        monkeypatch.delitem(sys.modules, target, raising=False)

    kcm = importlib.import_module("kvcached.kv_cache_manager")
    monkeypatch.setattr(kcm, "PageAllocator", _StubPageAllocator)
    monkeypatch.setattr(kcm, "InternalPage", _StubInternalPage)
    monkeypatch.setattr(kcm, "kv_tensors_created", lambda *a, **kw: True)
    monkeypatch.setattr(kcm.threading, "Thread", _SyncThread)

    kvi = importlib.import_module("kvcached.integration.vllm.interfaces")
    mrv2 = importlib.import_module("kvcached.integration.vllm.model_runner_v2")
    monkeypatch.setattr(kvi, "_kvcached_initialized", True)
    monkeypatch.setattr(kvi, "should_use_worker_ipc", lambda: False)
    kvi.clear_registered_kv_cache_pools(integration="vllm")
    kvi._created_kv_tensor_capacity.clear()
    kvi.set_explicit_kv_cache_memory_bytes(None)
    try:
        yield kvi, mrv2
    finally:
        kvi.clear_registered_kv_cache_pools(integration="vllm")
        kvi._created_kv_tensor_capacity.clear()
        kvi.set_explicit_kv_cache_memory_bytes(None)
        for name, mod in _kvcached_modules().items():
            if saved.get(name) is mod:
                continue
            del sys.modules[name]
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name) or saved.get(parent_name)
            if parent is not None and getattr(parent, child, None) is mod:
                if name in saved:
                    setattr(parent, child, saved[name])
                else:
                    delattr(parent, child)
        for name, mod in saved.items():
            sys.modules.setdefault(name, mod)


def test_mrv2_backs_full_logical_capacity_for_issue_808(vllm_env):
    _, mrv2 = vllm_env
    # Exact #808 geometry: Qwen3-0.6B with --kv-cache-memory-bytes 348651520.
    geom = mrv2.CacheGeometry(
        block_size=16, page_bytes=64 * 1024, num_pools=28, physical_page_size=2 * MIB
    )
    mgr = mrv2.create_cache_manager(190, geom)

    assert mgr.num_blocks == 192
    assert mgr.logical_num_blocks == 190
    assert mgr.max_block_id == 190
    assert mgr.page_allocator.num_total_pages == 6
    # reserve_null_block=True reserves block 0 during post-init.
    assert mgr.null_block == [0]
    assert mgr.available_size() == 189

    # The 2400+200 token request in #808 requires 163 blocks (> old 159 limit).
    req_ids = mgr.alloc(163)
    assert req_ids is not None and len(req_ids) == 163
    assert mgr.available_size() == 26

    # Remaining 26 blocks fill the exact 189 usable IDs, all strictly < 190.
    rest_ids = mgr.alloc(26)
    assert rest_ids is not None and len(rest_ids) == 26
    all_ids = set(mgr.null_block + req_ids + rest_ids)
    assert all_ids == set(range(190))
    assert mgr.available_size() == 0
    assert mgr.alloc(1) is None


def test_v1_get_kv_cache_manager_backs_full_logical_capacity(vllm_env):
    kvi, _ = vllm_env
    mgr = kvi.get_kv_cache_manager(190, 16, 4096, 28, num_kv_buffers=2)

    assert mgr.num_blocks == 192
    assert mgr.logical_num_blocks == 190
    assert mgr.max_block_id == 190
    assert mgr.page_allocator.num_total_pages == 6
    assert mgr.null_block == [0]
    assert mgr.available_size() == 189


def test_available_size_respects_partial_tail_page_under_memory_pressure(vllm_env):
    _, mrv2 = vllm_env
    geom = mrv2.CacheGeometry(
        block_size=16, page_bytes=64 * 1024, num_pools=28, physical_page_size=2 * MIB
    )
    mgr = mrv2.create_cache_manager(190, geom)
    # Null block 0 is already on page 0; allocate 127 more to fill pages 0..3.
    allocated = mgr.alloc(127)
    assert allocated is not None and len(allocated) == 127
    assert mgr.page_allocator.free_pages == [4, 5]

    # Put partial tail page 5 ahead of full page 4 and allow only 1 physical page.
    mgr.page_allocator.free_pages = [5, 4]
    mgr.page_allocator.avail_physical_pages = 1
    mgr._get_cached_avail_physical_pages = lambda: 1

    # Page 5 only holds block IDs [160, 190) = 30 blocks, not 32.
    assert mgr.available_size() == 30


def test_manager_first_capacity_guard_uses_logical_bound_for_non_dividing_block(vllm_env):
    kvi, _ = vllm_env
    # Page size 2 MiB, block size 72 KiB (non-dividing): 2 pages = 4 MiB holds
    # floor(4 MiB / 72 KiB) = 56 blocks, while backing_blocks_for_capacity(56) = 57.
    block_mem = 72 * 1024
    record = {
        "num_blocks": 56,
        "ftensor_bytes_per_layer": 4 * MIB,
        "num_layers": 1,
        "num_kv_buffers": 1,
        "page_size": 2 * MIB,
    }
    mgr = kvi.get_kv_cache_manager(56, 1, block_mem, 1, num_kv_buffers=1)
    assert mgr.num_blocks == 57
    assert mgr.max_block_id == 56

    # Logical bound 56 fits the 4 MiB FTensor reservation cleanly.
    kvi._validate_registered_managers(0, record)

    # Logical bound 57 exceeds the 56-block FTensor capacity and must fail.
    kvi.clear_registered_kv_cache_pools(integration="vllm")
    mgr_too_big = kvi.get_kv_cache_manager(57, 1, block_mem, 1, num_kv_buffers=1)
    assert mgr_too_big.max_block_id == 57
    with pytest.raises(ValueError, match="exceeds the capacity"):
        kvi._validate_registered_managers(0, record)


def test_warns_once_when_page_rounding_exceeds_explicit_budget(vllm_env):
    kvi, mrv2 = vllm_env
    geom = mrv2.CacheGeometry(
        block_size=16, page_bytes=64 * 1024, num_pools=28, physical_page_size=2 * MIB
    )
    kvi.set_explicit_kv_cache_memory_bytes(348_651_520)  # 332.5 MiB

    with mock.patch.object(kvi.logger, "warning") as warn_mock:
        mrv2.create_cache_manager(190, geom)
        kvi.clear_registered_kv_cache_pools(integration="vllm")
        mrv2.create_cache_manager(190, geom)

    warnings = [
        call.args[0] % call.args[1:]
        for call in warn_mock.call_args_list
        if "Whole-page KV backing exceeds explicit --kv-cache-memory-bytes"
        in (call.args[0] % call.args[1:])
    ]
    assert len(warnings) == 1
    assert "332.5 MiB configured" in warnings[0]
    assert "336 MiB" in warnings[0]
    assert "if fully mapped" in warnings[0]


def test_sixth_page_denied_under_pressure_then_restored(vllm_env):
    _, mrv2 = vllm_env
    geom = mrv2.CacheGeometry(
        block_size=16, page_bytes=64 * 1024, num_pools=28, physical_page_size=2 * MIB
    )
    mgr = mrv2.create_cache_manager(190, geom)

    # Occupy pages 0..4 (null block 0 + 159 usable blocks).
    first = mgr.alloc(159)
    assert first is not None and len(first) == 159
    assert set(mgr.null_block + first) == set(range(160))
    assert mgr.page_allocator.free_pages == [5]

    # Deny the sixth physical page and refresh cached physical capacity.
    mgr.page_allocator.avail_physical_pages = 0
    mgr.invalidate_physical_capacity()
    assert mgr.available_size() == 0
    assert mgr.alloc(1) is None
    assert mgr.alloc(30) is None
    assert mgr.null_block == [0]
    assert set(mgr.null_block + first) == set(range(160))
    assert mgr.page_allocator.free_pages == [5]

    # Restore headroom for one physical page and allocate the remaining 30 IDs.
    mgr.page_allocator.avail_physical_pages = 1
    mgr.invalidate_physical_capacity()
    assert mgr.available_size() == 30
    tail = mgr.alloc(30)
    assert tail is not None and len(tail) == 30
    assert set(tail) == set(range(160, 190))
    assert mgr.available_size() == 0
    assert mgr.alloc(1) is None
