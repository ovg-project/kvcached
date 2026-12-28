# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""CPU-only test for the get_avail_physical_pages() TTL cache in
KVCacheManager.available_size().

GPU-free: ``kvcached.vmm_ops`` is stubbed with a pure-Python fake when the
compiled extension is unavailable, mirroring tests/test_alloc_rollback.py.
available_size() otherwise fires a cudaMemGetInfo driver call
(csrc/page_allocator.cpp:481) on every invocation, and it runs per allocation
(kvcached/integration/vllm/patches.py:792) and per scheduler step (:927). These
tests assert that N back-to-back calls within one 100 ms TTL window invoke the
(expensive) page_allocator.get_avail_physical_pages exactly once instead of N
times, and that the cache re-fetches after the window elapses or resize()
invalidates it.
"""

import sys
import threading
import time
import types

import pytest

BLOCKS_PER_PAGE = 4


class _FakeInternalPage:
    """Minimal stand-in for kvcached_cpp.InternalPage (no GPU needed)."""

    @staticmethod
    def get_num_blocks(page_size: int, block_mem_size: int) -> int:
        return page_size // block_mem_size


class CountingPageAllocator:
    """Pure-Python stand-in for the C++ PageAllocator that counts
    get_avail_physical_pages() calls -- the call available_size() caches."""

    def __init__(self) -> None:
        self.get_avail_call_count = 0

    def get_avail_physical_pages(self) -> int:
        self.get_avail_call_count += 1
        return 100

    def get_num_free_pages(self) -> int:
        return 100

    def get_num_reserved_pages(self) -> int:
        return 0

    def get_resize_target(self) -> int:
        return -1

    def resize(self, new_mem_size: int) -> bool:
        # Mirror a successful C++ resize so KVCacheManager.resize() invalidates
        # and returns True without entering the lazy-shrink path.
        return True


def _install_vmm_ops_stub() -> None:
    stub = types.ModuleType("kvcached.vmm_ops")
    stub.PageAllocator = CountingPageAllocator  # type: ignore[attr-defined]
    stub.InternalPage = _FakeInternalPage  # type: ignore[attr-defined]
    stub.kv_tensors_created = lambda group_id=0: True  # type: ignore[attr-defined]
    stub.map_to_kv_tensors = lambda *a, **k: None  # type: ignore[attr-defined]
    stub.unmap_from_kv_tensors = lambda *a, **k: None  # type: ignore[attr-defined]
    sys.modules["kvcached.vmm_ops"] = stub


try:
    import kvcached.vmm_ops  # noqa: F401
except ImportError:
    _install_vmm_ops_stub()

import kvcached.kv_cache_manager as _kvc_mod  # noqa: E402
from kvcached.kv_cache_manager import KVCacheManager  # noqa: E402
from kvcached.locks import NoOpLock  # noqa: E402


def make_manager() -> KVCacheManager:
    """Build a KVCacheManager around fakes without running __init__ (which
    needs the C++ extension, KV tensors, and background threads)."""
    manager = object.__new__(KVCacheManager)
    manager.page_size = BLOCKS_PER_PAGE
    manager.block_mem_size = 1
    manager.mem_size = 1024 * BLOCKS_PER_PAGE
    manager.page_allocator = CountingPageAllocator()
    manager.num_avail_blocks = 0
    manager.avail_pages = {}
    manager.full_pages = {}
    manager._logical_allocated_blocks = 0
    manager.reserved_blocks = []
    manager.null_block = None
    manager.in_shrink = False
    manager.target_num_pages = None
    manager._lock = NoOpLock()
    manager._post_init_done = threading.Event()
    manager._post_init_done.set()
    return manager


def test_available_size_caches_get_avail_physical_pages():
    """Within one TTL window, N available_size() calls hit the driver-backed
    get_avail_physical_pages exactly once (green on branch); on master the
    same calls invoke it N times (red)."""
    manager = make_manager()
    n = 5
    for _ in range(n):
        manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 1


def test_worker_miss_refreshes_both_caches_at_most_once_per_interval(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    manager = make_manager()
    growth = manager._worker_growth = _kvc_mod._WorkerGrowth()
    manager.num_avail_blocks = 2
    manager.reserved_blocks = [42]
    monkeypatch.setattr(manager.page_allocator, "get_num_reserved_pages", lambda: 1)
    resident = 3 + BLOCKS_PER_PAGE
    polls = []
    # Unequal PP stages. The worker with more free bytes fits fewer pages.
    room = [48, 64]

    def poll(*, force=False):
        polls.append(force)
        return tuple({"available_bytes": free, "page_bundle_bytes": size}
                     for free, size in zip(room, (16, 32)))

    monkeypatch.setattr(manager, "_runtime_control", types.SimpleNamespace(worker_ipc=True, poll=poll), raising=False)
    assert manager.available_size() == resident + 2 * BLOCKS_PER_PAGE
    room[1] = 0
    growth.missed_at = clock[0]
    for _ in range(100):
        assert manager.available_size() == resident
    assert polls == [False, True]
    assert manager.page_allocator.get_avail_call_count == 1

    # A peer releases two pages. The next poll sees the release, even
    # though neither 100 ms cache would normally have expired.
    room[1] = 65
    clock[0] += 0.011
    assert manager.available_size() == resident + 2 * BLOCKS_PER_PAGE
    clock[0] += 0.001
    growth.missed_at = clock[0]
    manager.invalidate_physical_capacity()
    assert manager.available_size() == resident
    assert polls == [False, True, True]

    # A rollback returns one page. A smaller request can use it.
    room[0] = 16
    clock[0] += 0.010
    assert manager.available_size() == resident + BLOCKS_PER_PAGE
    growth.missed_at = None
    clock[0] += 0.020
    assert manager.available_size() == resident + BLOCKS_PER_PAGE
    assert polls == [False, True, True, True]
    manager.in_shrink = True
    assert manager.available_size() == 3


def test_available_size_honors_logical_block_limit():
    manager = make_manager()
    manager.num_blocks = 10
    manager.logical_num_blocks = 5
    manager._logical_allocated_blocks = 2

    assert manager.available_size() == 3


@pytest.mark.parametrize("reserve_null_block", [False, True])
def test_zero_logical_limit_is_validated_before_native_init(monkeypatch, reserve_null_block):
    from unittest.mock import Mock

    native = Mock(side_effect=RuntimeError("native init reached"))
    monkeypatch.setattr(_kvc_mod, "PageAllocator", native)
    error = ValueError if reserve_null_block else RuntimeError
    message = "reserved null block" if reserve_null_block else "native init reached"
    with pytest.raises(error, match=message):
        KVCacheManager(512, 1, 4096, 1, reserve_null_block=reserve_null_block,
                       logical_num_blocks=0)
    if reserve_null_block:
        native.assert_not_called()
    else:
        native.assert_called_once()


def test_available_size_refetches_after_ttl_window(monkeypatch):
    """Once the TTL window elapses, available_size() re-reads the driver call
    and serves the fresh value from the cache until the window elapses again."""
    # Fallback to 0.1 so this test also runs (red) on master, where the
    # constant does not exist; on the branch it tracks the real value.
    ttl = getattr(_kvc_mod, "_AVAIL_PHYSICAL_PAGES_TTL_S", 0.1)
    clock = {"t": 0.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

    manager = make_manager()
    manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 1

    clock["t"] = ttl  # exactly one window -> stale
    manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 2

    manager.available_size()  # same instant -> still fresh
    assert manager.page_allocator.get_avail_call_count == 2

    clock["t"] = ttl * 3  # well past -> stale again
    manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 3


def test_available_size_refetches_after_resize():
    """resize() invalidates the cache so the next available_size() re-reads
    the driver instead of serving pre-resize physical-free data."""
    manager = make_manager()
    manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 1

    manager.resize(1024)
    manager.available_size()
    assert manager.page_allocator.get_avail_call_count == 2


class _FakePage:
    """Stand-in for a mapped InternalPage; tracks free blocks (no GPU)."""

    def __init__(self, page_id: int, num_blocks: int) -> None:
        self.page_id = page_id
        self._free = num_blocks

    def init(self, block_mem_size: int) -> None:  # noqa: ARG002
        pass

    def num_free_blocks(self) -> int:
        return self._free

    def alloc(self, n: int) -> list:
        take = min(n, self._free)
        self._free -= take
        return list(range(take))

    def full(self) -> bool:
        return self._free == 0


class AllocMappingPageAllocator(CountingPageAllocator):
    """Adds alloc_page(): mapping a physical page shrinks the driver free
    pool, which available_size()'s cache must reflect. Mirrors the C++
    PageAllocator side of alloc() so the staleness regression is exercisable
    without a GPU."""

    def __init__(self, physical_free: int = 100, virtual_free: int = 1000) -> None:
        super().__init__()
        self.physical_free = physical_free
        self.virtual_free = virtual_free
        self._next_page_id = 0

    def get_avail_physical_pages(self) -> int:
        self.get_avail_call_count += 1
        return self.physical_free

    def get_num_free_pages(self) -> int:
        return self.virtual_free

    def alloc_page(self) -> _FakePage:
        # Mapping a page consumes one physical page from the driver pool and
        # one virtual free page, so the next available_size() must re-read.
        self.physical_free -= 1
        self.virtual_free -= 1
        page = _FakePage(self._next_page_id, BLOCKS_PER_PAGE)
        self._next_page_id += 1
        return page


def test_available_size_refetches_after_alloc():
    """alloc() maps new physical pages, shrinking the driver free pool;
    available_size() must re-read instead of serving a pre-alloc cached
    count (regression for the staleness bug reported on #456)."""
    allocator = AllocMappingPageAllocator(physical_free=100, virtual_free=1000)
    manager = make_manager()
    manager.page_allocator = allocator

    initial = manager.available_size()
    assert allocator.get_avail_call_count == 1  # cached on first call

    manager.alloc(BLOCKS_PER_PAGE)  # maps a page: physical_free 100 -> 99

    after = manager.available_size()
    # Capacity must drop by one page's worth (BLOCKS_PER_PAGE blocks), not
    # stay at the pre-alloc cached value.
    assert after == initial - BLOCKS_PER_PAGE
    # alloc invalidated the cache, so available_size re-read the driver.
    assert allocator.get_avail_call_count == 2


class TrimFreeingPageAllocator(CountingPageAllocator):
    """Adds trim(): unmapping reserved pages grows the driver free pool, which
    available_size()'s cache must reflect. Mirrors the C++ PageAllocator side
    of trim() so the staleness regression is exercisable without a GPU."""

    def __init__(self, physical_free: int = 100, freed_by_trim: int = 50) -> None:
        super().__init__()
        self.physical_free = physical_free
        self.freed_by_trim = freed_by_trim

    def get_avail_physical_pages(self) -> int:
        self.get_avail_call_count += 1
        return self.physical_free

    def get_num_free_pages(self) -> int:
        return self.physical_free

    def trim(self) -> None:
        # Unmapping reserved pages returns them to the driver free pool, so
        # the next available_size() must re-read.
        self.physical_free += self.freed_by_trim


def test_available_size_refetches_after_trim():
    """trim() unmaps reserved pages, growing the driver free pool;
    available_size() must re-read instead of serving a pre-trim cached count
    for one TTL window (regression for the trim staleness nit on #456)."""
    allocator = TrimFreeingPageAllocator(physical_free=100, freed_by_trim=50)
    manager = make_manager()
    manager.page_allocator = allocator

    initial = manager.available_size()
    assert allocator.get_avail_call_count == 1  # cached on first call

    manager.trim()  # unmaps reserved pages: physical_free 100 -> 150

    after = manager.available_size()
    # Capacity must rise by the freed pages' worth of blocks, not stay at
    # the pre-trim cached value.
    assert after == initial + 50 * BLOCKS_PER_PAGE
    # trim invalidated the cache, so available_size re-read the driver.
    assert allocator.get_avail_call_count == 2
