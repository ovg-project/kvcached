# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""A lower KV memory limit must evict the prefix cache that holds it up.

Wires the real KVCacheManager under the real vLLM ElasticBlockPool. Only the
C++ page allocator is faked; like PageAllocator::resize it refuses to shrink
below the number of in-use pages. Pages held only by evictable (ref_cnt == 0)
prefix-cache blocks count as in use, and allocations reuse their slots one LRU
victim at a time, so without eviction a lower limit stayed deferred while the
engine idled and under traffic alike.

No GPU, vLLM or C++ extension required.
"""

import logging
import queue
import random
import sys
import threading
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List
from unittest import mock

import pytest

sys.modules.setdefault("posix_ipc", mock.MagicMock())

BLOCKS_PER_PAGE = 4
MAX_PAGES = 16
NUM_BLOCKS = MAX_PAGES * BLOCKS_PER_PAGE
# KVCACHED_MAX_CACHED_TOKENS default (16000) // block_size 16. Larger than this
# pool, so the static cap never fires: only the memory limit should matter.
DEFAULT_MAX_CACHED_BLOCKS = 1000


class FakePage:
    def __init__(self, page_id: int):
        self.page_id = page_id
        self.free_list: List[int] = []

    def init(self, block_mem_size: int) -> None:
        start = self.page_id * BLOCKS_PER_PAGE
        self.free_list = list(range(start, start + BLOCKS_PER_PAGE))

    def num_free_blocks(self) -> int:
        return len(self.free_list)

    def alloc(self, num: int) -> List[int]:
        out, self.free_list = self.free_list[:num], self.free_list[num:]
        return out

    def free_batch(self, idxs: List[int]) -> None:
        self.free_list.extend(idxs)

    def full(self) -> bool:
        return not self.free_list

    def empty(self) -> bool:
        return len(self.free_list) == BLOCKS_PER_PAGE

    @staticmethod
    def get_num_blocks(page_size: int, block_mem_size: int) -> int:
        return page_size // block_mem_size

    @staticmethod
    def get_block_range(page_id, page_size, block_mem_size):
        return page_id * BLOCKS_PER_PAGE, (page_id + 1) * BLOCKS_PER_PAGE


try:
    import kvcached.vmm_ops as _vmm_ops
except ImportError:
    _vmm_ops = types.ModuleType("kvcached.vmm_ops")
    sys.modules["kvcached.vmm_ops"] = _vmm_ops
# Without the compiled extension, other test files may have installed a stub
# that lacks what kv_cache_manager imports; add only the missing names.
for _name, _value in (
    ("PageAllocator", object),
    ("InternalPage", FakePage),
    ("kv_tensors_created", lambda group_id=0: True),
    ("map_to_kv_tensors", lambda *args, **kwargs: None),
    ("unmap_from_kv_tensors", lambda *args, **kwargs: None),
):
    if not hasattr(_vmm_ops, _name):
        setattr(_vmm_ops, _name, _value)

import kvcached.kv_cache_manager as kcm  # noqa: E402
from kvcached.kv_cache_manager import KVCacheManager  # noqa: E402
from kvcached.lifecycle import LifecycleState  # noqa: E402
from kvcached.locks import NoOpLock  # noqa: E402
from kvcached.utils import KVCachePoolExhausted  # noqa: E402


class ShrinkablePageAllocator:
    """Page accounting with PageAllocator::resize's shrink rule."""

    def __init__(self, page_size: int):
        self.page_size = page_size
        self.total_pages = MAX_PAGES
        self.inuse: set = set()
        # What kvctl's resize watcher publishes; -1 = nothing, as in C++.
        self.resize_target = -1
        self.resize_calls: List[int] = []

    def alloc_page(self) -> FakePage:
        if len(self.inuse) >= self.total_pages:
            raise RuntimeError("no free page")
        page_id = min(set(range(MAX_PAGES)) - self.inuse)
        self.inuse.add(page_id)
        return FakePage(page_id)

    def alloc_pages(self, count: int) -> List[FakePage]:
        if count > self.get_num_free_pages():
            raise RuntimeError("no free pages")
        before = self.inuse.copy()
        try:
            return [self.alloc_page() for _ in range(count)]
        except RuntimeError:
            # A rejected native batch returns no pages to the manager.
            self.inuse.intersection_update(before)
            raise

    def free_pages(self, page_ids: List[int]) -> None:
        self.inuse.difference_update(page_ids)

    def _free_pages_with_receipt(self, page_ids: List[int]) -> int:
        self.free_pages(page_ids)
        return 0  # This fixture unmaps every freed page.

    def resize(self, new_mem_size: int) -> bool:
        new_pages = new_mem_size // self.page_size
        self.resize_calls.append(new_pages)
        if new_pages < len(self.inuse):
            return False
        self.total_pages = new_pages
        return True

    def group_indices_by_page(self, indices, block_mem_size) -> Dict[int, List[int]]:
        grouped: Dict[int, List[int]] = {}
        for idx in indices:
            grouped.setdefault(idx // BLOCKS_PER_PAGE, []).append(idx)
        return grouped

    def get_resize_target(self) -> int:
        return self.resize_target

    def get_num_free_pages(self) -> int:
        return max(0, self.total_pages - len(self.inuse))

    def get_num_total_pages(self) -> int:
        return self.total_pages

    def get_avail_physical_pages(self) -> int:
        return MAX_PAGES

    def get_num_reserved_pages(self) -> int:
        return 0

    def get_page_state(self):
        return {
            "total_pages": self.total_pages,
            "free_pages": self.get_num_free_pages(),
            "inuse_pages": len(self.inuse),
            "reserved_pages": 0,
        }


def _make_manager(defer_physical_release: bool) -> KVCacheManager:
    manager = object.__new__(KVCacheManager)
    manager.defer_physical_release = defer_physical_release
    manager.physical_release_barrier = None
    manager._physical_release_epoch = 0
    manager._retired_pages = []
    manager.block_mem_size = 1
    manager.page_size = BLOCKS_PER_PAGE
    manager.num_layers = 1
    manager.num_kv_buffers = 1
    manager.mem_size = manager.page_size * MAX_PAGES
    manager.group_id = 0
    manager._pool_name = "block_pool"
    manager.page_allocator = ShrinkablePageAllocator(manager.page_size)
    manager.num_avail_blocks = 0
    manager.avail_pages = {}
    manager.full_pages = {}
    manager.reserved_blocks = []
    manager.in_shrink = False
    manager.target_num_pages = None
    manager._resize_rejected = False
    manager._rejected_resize_target = None
    manager._avail_physical_pages_cache = None
    manager._avail_physical_pages_ts = 0.0
    manager._page_release_callbacks = ()
    manager._lock = NoOpLock()
    manager._post_init_done = threading.Event()
    manager._post_init_done.set()
    manager._lifecycle = LifecycleState("prefix-shrink-test")
    manager._lifecycle.mark_ready()
    # reserve_null_block=True: block 0 never enters circulation.
    manager.null_block = manager.alloc(1)
    assert manager.null_block == [0]
    return manager


class MockBlockPool:
    pass


class MockKVCacheBlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_cnt = 0
        self.is_null = False
        self.block_hash = None

    def reset_hash(self):
        self.block_hash = None


@pytest.fixture(params=[False, True], ids=["immediate_release", "deferred_release"])
def pool(request, monkeypatch):
    monkeypatch.setattr(kcm, "InternalPage", FakePage)
    manager = _make_manager(defer_physical_release=request.param)
    from runtime_control_fake import attach_control
    attach_control(manager, monkeypatch)
    monkeypatch.setattr("kvcached.runtime_control.initialize_runtime_controls",
                        lambda *args, **kwargs: (manager,))
    mod = types.ModuleType("mock_block_pool")
    mod.BlockPool = MockBlockPool  # type: ignore[attr-defined]
    mod.KVCacheBlock = MockKVCacheBlock  # type: ignore[attr-defined]
    # Stub the module itself: other test files re-import the real one, which
    # rebinds the package attribute that mock.patch() would resolve.
    interfaces = types.ModuleType("kvcached.integration.vllm.interfaces")
    interfaces.get_kv_cache_manager = lambda *args, **kwargs: manager  # type: ignore[attr-defined]
    interfaces.init_kvcached = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kvcached.integration.vllm.interfaces", interfaces)
    from kvcached.integration.vllm.patches import ElasticBlockPoolPatch

    ElasticBlockPoolPatch().inject_elastic_block_pool(mod)
    return mod.ElasticBlockPool(  # type: ignore[attr-defined]
        num_gpu_blocks=NUM_BLOCKS,
        block_size=16,
        cell_size=1024,
        num_layers=1,
        enable_caching=True,
        max_cached_blocks=DEFAULT_MAX_CACHED_BLOCKS,
    )


_next_request = 0


def _start(pool, full_blocks: int, partial_blocks: int = 0):
    """Admit a request with a fresh prefix; return its blocks and hashes."""
    global _next_request
    _next_request += 1
    blocks = pool.get_new_blocks(full_blocks + partial_blocks)
    hashes = [f"r{_next_request}-{i}".encode() for i in range(full_blocks)]
    return blocks, hashes


def _finish(pool, blocks, hashes) -> None:
    """Cache the full blocks, release the request and end the engine step."""
    pool.cache_full_blocks(SimpleNamespace(block_hashes=hashes), blocks, 0, len(hashes), 16, 0)
    pool.free_blocks(blocks)
    _end_step(pool)


def _end_step(pool) -> None:
    # The engine drains retired pages after each batch (and on idle wakeups).
    manager = pool.kv_cache_manager
    if manager.defer_physical_release:
        manager.release_retired_pages_through(manager.capture_physical_release_marker())


def _serve(pool, full_blocks: int = BLOCKS_PER_PAGE, partial_blocks: int = 0) -> None:
    """Run one request with a fresh prefix to completion.

    Its full blocks go into the prefix cache and stay mapped as evictable;
    a partial tail block is freed on completion.
    """
    _finish(pool, *_start(pool, full_blocks, partial_blocks))


def _mapped_pages(pool) -> int:
    return len(pool.kv_cache_manager.page_allocator.inuse)


def _fill_prefix_cache(pool) -> None:
    """8 finished requests -> 32 cached blocks + null block on 9 pages."""
    for _ in range(8):
        _serve(pool)
    assert len(pool._evictable_blocks) == 32
    assert _mapped_pages(pool) == 9


@pytest.mark.parametrize("native_miss", [False, True])
def test_priority_guarded_pages_do_not_hide_native_capacity(pool, monkeypatch, native_miss):
    manager = pool.kv_cache_manager
    manager.world_size = 1
    manager.enable_copy_fence()
    assert manager.alloc(7) == list(range(1, 8))
    manager.pin_copy_job("copy", [4, 5, 6, 7])
    manager.free([4, 5, 6, 7])
    raw = dict(limit_bytes=64, empty_bytes=0, cache_bytes=0, running_bytes=4)
    monkeypatch.setattr(sys.modules["kvcached.vmm_ops"], "kv_reclaim", lambda *a: dict(raw), raising=False)
    manager.reclaim_for_priority()
    raw["running_bytes"] = 0
    manager.reclaim_for_priority()
    manager.advance_copy_fence()
    manager.release_retired_pages_through(manager.capture_physical_release_marker())
    assert manager._unreusable_page_ids() == frozenset({1})
    assert set(manager.avail_pages) == {1}
    assert manager.available_size() >= 4

    if native_miss:
        def reject():
            raise RuntimeError("peer consumed native capacity")
        monkeypatch.setattr(manager.page_allocator, "alloc_page", reject)
    allocated = manager.alloc(4)
    assert allocated == (None if native_miss else [8, 9, 10, 11])
    assert manager._unreusable_page_ids() == frozenset({1})
    assert 1 in manager.page_allocator.inuse
    manager.unpin_copy_job("copy")
    manager.release_retired_pages_through(manager.capture_physical_release_marker())
    assert 1 not in manager.page_allocator.inuse


def test_limit_uses_retained_empty_pages_before_cached_prefixes(pool, monkeypatch):
    manager = pool.kv_cache_manager
    manager.world_size = 1
    raw = dict(limit_bytes=64, empty_bytes=0, cache_bytes=0, running_bytes=4)
    monkeypatch.setattr(sys.modules["kvcached.vmm_ops"], "kv_reclaim", lambda *a: dict(raw), raising=False)
    _start(pool, 0, 3)  # Fill the null block's page with a running request.
    cached, hashes = _start(pool, 4)
    plain, _ = _start(pool, 0, 12)
    manager.reclaim_for_priority()
    pool.free_blocks(plain)
    _finish(pool, cached, hashes)
    raw["running_bytes"] = 0
    manager.reclaim_for_priority()
    assert _mapped_pages(pool) == 4
    assert len(manager._priority_empty_ids()) == 2
    cached_ids = set(pool._evictable_blocks)
    assert len(cached_ids) == 4

    manager.set_memory_limit(manager.page_size * 3)
    manager.apply_resize_target()
    manager.reclaim_for_shrink()
    _end_step(pool)
    assert not manager.in_shrink
    assert _mapped_pages(pool) == 3
    assert set(pool._evictable_blocks) == cached_ids
    assert len(manager._priority_empty_ids()) == 1


@pytest.mark.parametrize("cache_ask,running_ask,cached_blocks,running_left", [
    (1, 0, 8, 0), (2, 0, 4, 0), (1, 1, 4, 0), (1, 2, 4, 1)])
def test_claimed_retirements_reduce_cache_eviction(pool, monkeypatch, cache_ask, running_ask,
                                                cached_blocks, running_left):
    manager = pool.kv_cache_manager
    manager.world_size = 1
    _start(pool, 0, 3)
    cached, hashes = _start(pool, 8)
    _finish(pool, cached, hashes)
    plain, _ = _start(pool, 0, 4)
    manager.enable_copy_fence()
    manager.pin_copy_job("store", [block.block_id for block in plain])
    pool.free_blocks(plain)
    manager.advance_copy_fence()
    _end_step(pool)
    assert len(pool._evictable_blocks) == 8
    assert len(manager._retiring_page_ids()) == 1
    raw = dict(limit_bytes=64, empty_bytes=0, cache_bytes=cache_ask * 4, running_bytes=running_ask * 4)
    monkeypatch.setattr(sys.modules["kvcached.vmm_ops"], "kv_reclaim", lambda *a: dict(raw), raising=False)

    assert manager.reclaim_for_priority() == running_left
    # The pending refund satisfies the ask before any useful prefix is discarded.
    assert len(pool._evictable_blocks) == cached_blocks
    assert not manager._priority_retained_ids
    manager.unpin_copy_job("store")
    manager.advance_copy_fence()
    _end_step(pool)
    assert not manager._priority_retired_ids
    assert len(pool._evictable_blocks) == cached_blocks


LIMIT_PAGES = 4


def _limit_report(pool) -> str:
    state = pool.kv_cache_manager.memory_limit_state()
    return (
        f"status={state['status']} mapped_pages={_mapped_pages(pool)} "
        f"limit_pages={LIMIT_PAGES} "
        f"cached_blocks={len(pool._evictable_blocks)}"
    )


def _assert_within_limit(pool) -> None:
    assert _mapped_pages(pool) <= LIMIT_PAGES, _limit_report(pool)
    assert pool.kv_cache_manager.memory_limit_state()["status"] == "converged"


def _record_eviction_threads(pool, monkeypatch) -> List[str]:
    threads: List[str] = []
    evict = pool._evict_block_ids

    def recording(block_ids):
        threads.append(threading.current_thread().name)
        return evict(block_ids)

    monkeypatch.setattr(pool, "_evict_block_ids", recording)
    return threads


def _set_limit_from_controller(manager, revision: int = 1) -> dict:
    """Call set_memory_limit() the way a control handler does: off-thread."""
    result: dict = {}

    def handler():
        result.update(manager.set_memory_limit(manager.page_size * LIMIT_PAGES, revision=revision, generations={"test-gpu": 42}))

    thread = threading.Thread(target=handler, name="control-handler")
    thread.start()
    thread.join()
    return result


def test_set_memory_limit_leaves_eviction_to_the_engine_thread(pool, monkeypatch):
    """Only the engine thread may change the prefix cache; a controller's
    set_memory_limit() just records the shrink."""
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    threads = _record_eviction_threads(pool, monkeypatch)

    state = _set_limit_from_controller(manager)

    assert threads == []
    assert state["status"] == "accepted"
    assert _mapped_pages(pool) == 9

    manager.apply_resize_target()
    manager.reclaim_for_shrink()  # what the engine thread does next
    _end_step(pool)

    assert set(threads) == {threading.current_thread().name}
    _assert_within_limit(pool)
    # Only the excess pages are evicted; the rest of the cache survives.
    assert len(pool._evictable_blocks) == 15


def test_kvctl_limit_converges_under_traffic(pool):
    """A `kvctl limit` target is applied by the next allocation. Requests
    shorter than a page used to reuse cached slots forever instead."""
    rng = random.Random(0)
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    failures = 0
    for _ in range(50):
        try:
            # 1-2 full blocks plus an uncached partial tail, under one page.
            _serve(pool, rng.randint(1, 2), partial_blocks=1)
        except KVCachePoolExhausted:
            failures += 1

    _assert_within_limit(pool)
    assert failures == 0
    assert pool._evictable_blocks


def test_running_request_defers_shrink_until_it_finishes(pool):
    """Pages a running request uses are never revoked; they are reclaimed
    once the request finishes and leaves them to the prefix cache."""
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    # Six pages' worth: with the null block's page this alone exceeds the limit.
    running = _start(pool, full_blocks=6 * BLOCKS_PER_PAGE)

    manager.set_memory_limit(manager.page_size * LIMIT_PAGES, revision=1, generations={"test-gpu": 42})
    manager.apply_resize_target()
    manager.reclaim_for_shrink()
    _end_step(pool)
    assert manager.memory_limit_state()["status"] == "pending"

    _finish(pool, *running)

    _assert_within_limit(pool)


def test_shrink_does_not_reallocate_retiring_pages(pool):
    """Under deferred release, emptied pages stay mapped until the batch
    ends; a pending shrink must not hand them out again meanwhile."""
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES, revision=1, generations={"test-gpu": 42})
    manager.apply_resize_target()
    manager.reclaim_for_shrink()
    retiring = manager._retiring_page_ids()
    assert bool(retiring) == manager.defer_physical_release

    blocks, hashes = _start(pool, full_blocks=BLOCKS_PER_PAGE)

    assert not {b.block_id // BLOCKS_PER_PAGE for b in blocks} & retiring
    _finish(pool, blocks, hashes)
    _assert_within_limit(pool)


def test_zero_kvctl_limit_is_applied(pool):
    """0 is a limit, not the "nothing published" value (-1). The null
    block's page remains over quota; every other page is evicted."""
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    manager.set_memory_limit(0)

    manager.apply_resize_target()
    manager.reclaim_for_shrink()
    _end_step(pool)

    assert manager.page_allocator.resize_calls == [1, 1]
    assert _mapped_pages(pool) == 1
    assert manager.page_allocator.total_pages == 1
    assert not manager.in_shrink
    # Blocks sharing the null block's page cannot free it and stay cached.
    assert {bid // BLOCKS_PER_PAGE for bid in pool._evictable_blocks} == {0}
    assert manager.memory_limit_state()["status"] == "pending"


def test_unpublished_kvctl_limit_is_a_no_op(pool):
    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    assert manager.page_allocator.resize_target == -1

    manager.apply_resize_target()

    assert manager.page_allocator.resize_calls == []
    assert not manager.in_shrink


@pytest.mark.parametrize("source", ["kvctl", "set_memory_limit"])
@pytest.mark.parametrize("events_enabled", [False, True])
def test_vllm_idle_engine_applies_lower_limit(pool, monkeypatch, source, events_enabled):
    """An idle engine never allocates, so the limit watch wakes it and the
    engine thread evicts and drains the retired pages."""
    from kvcached.integration.vllm import patches

    wakeup = object()
    event = object()
    published: List[SimpleNamespace] = []
    event_threads = []
    pool.enable_kv_cache_events = events_enabled

    def take_events():
        event_threads.append(threading.current_thread().name)
        return [event]

    engine_mod = types.ModuleType("vllm.v1.engine")
    engine_mod.EngineCoreRequestType = SimpleNamespace(WAKEUP=wakeup)  # type: ignore[attr-defined]
    events_mod = types.ModuleType("vllm.distributed.kv_events")
    events_mod.KVEventBatch = SimpleNamespace  # type: ignore[attr-defined]
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.engine", engine_mod),
        ("vllm.distributed.kv_events", events_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setenv("KVCACHED_PP_SIZE", "1")

    class EngineCore:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            # An idle async engine: nothing left in its batch queue.
            self.batch_queue: queue.Queue = queue.Queue()
            self.model_executor = SimpleNamespace(collective_rpc=lambda method, args: [True])
            self.scheduler = SimpleNamespace(
                kv_cache_manager=SimpleNamespace(block_pool=pool, take_events=take_events),
                has_requests=lambda: False,
                kv_event_publisher=SimpleNamespace(publish=published.append),
            )
            self._idle_state_callbacks: list = []
            self.input_queue: queue.Queue = queue.Queue()

    core_mod = types.ModuleType("vllm.v1.engine.core")
    core_mod.EngineCore = EngineCore  # type: ignore[attr-defined]
    assert patches.EngineCorePatch().patch_engine_init(core_mod)

    _fill_prefix_cache(pool)
    manager = pool.kv_cache_manager
    defer = manager.defer_physical_release
    threads = _record_eviction_threads(pool, monkeypatch)
    if source == "kvctl_during_startup":
        manager.set_memory_limit(manager.page_size * LIMIT_PAGES)
    engine = EngineCore(
        SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            scheduler_config=SimpleNamespace(async_scheduling=False),
        )
    )
    # The patched init derives deferred release from the batch queue; keep
    # the fixture's mode so both release paths stay covered.
    manager.defer_physical_release = defer
    stop, thread = engine._kvcached_limit_watch  # type: ignore[attr-defined]
    try:
        if source == "set_memory_limit":
            _set_limit_from_controller(manager)
        else:
            manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

        # What EngineCore._process_input_queue does with a wakeup while idle.
        assert engine.input_queue.get(timeout=5) == (wakeup, None)
        while engine._idle_state_callbacks:
            engine._idle_state_callbacks.pop()(engine)
    finally:
        stop.set()
        thread.join()

    assert set(threads) == {threading.current_thread().name}
    _assert_within_limit(pool)
    assert event_threads == ([threading.current_thread().name] if events_enabled else [])
    assert [batch.events for batch in published] == ([[event]] if events_enabled else [])


@dataclass
class FakeEvictParams:
    num_tokens: int
    swa_num_tokens: int = 0
    mamba_num: int = 0


class FakeSGLangCache:
    """Prefix cache with SGLang's evict() contract: LRU tokens, page_size 1."""

    page_size = 1

    def __init__(self, manager):
        self.manager = manager
        self.cached: List[int] = []
        self.token_to_kv_pool_allocator = SimpleNamespace(
            kvcached_allocator=manager, free_group=None
        )
        self.evicting_threads: List[str] = []

    def full_evictable_size(self) -> int:
        return len(self.cached)

    def evict(self, params: FakeEvictParams) -> None:
        num_tokens = params.num_tokens
        self.evicting_threads.append(threading.current_thread().name)
        victims, self.cached = self.cached[:num_tokens], self.cached[num_tokens:]
        free_group = self.token_to_kv_pool_allocator.free_group
        if free_group is None:
            self.manager.free(victims)
        else:
            free_group.append(victims)


@pytest.fixture
def sglang_scheduler(monkeypatch):
    """A scheduler class patched by SchedulerIdleLimitPatch, built on a
    prefix cache holding 32 tokens of 8 finished requests on 9 pages."""
    return build_sglang_scheduler(monkeypatch)


def build_sglang_scheduler(monkeypatch):
    """sglang_scheduler, for callers outside a fixture (e.g. Gloo workers)."""
    from kvcached.integration.sglang import patches

    monkeypatch.setattr(patches, "_sglang_evict_params_cls", lambda: FakeEvictParams)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(kcm, "InternalPage", FakePage)
    manager = _make_manager(defer_physical_release=False)
    from runtime_control_fake import attach_control
    attach_control(manager, monkeypatch)
    # This fixture publishes one local control record.
    monkeypatch.setattr("kvcached.integration.sglang.scheduler.pipeline.sum_pipeline_counts",
                        lambda scheduler, count: count)
    def initialize(*args, **kwargs):
        control = getattr(manager, "_runtime_control")
        control.can_shrink = kwargs["can_shrink"](manager)
        control.test_state["can_shrink"] = control.can_shrink and not kwargs.get("initially_held", False)
        state = control.test_state
        if "count_participants" in kwargs:
            state["expected_participants"] = kwargs["count_participants"](1)
        return (manager,)
    monkeypatch.setattr("kvcached.runtime_control.initialize_runtime_controls", initialize)
    cache = FakeSGLangCache(manager)
    for _ in range(8):
        blocks = manager.alloc(BLOCKS_PER_PAGE)
        assert blocks is not None
        cache.cached.extend(blocks)
    assert len(manager.page_allocator.inuse) == 9

    class Scheduler:
        def __init__(self, tp_size: int = 1, pp_size: int = 1, attn_dp_size: int = 1):
            self.tree_cache = cache
            self.token_to_kv_pool_allocator = cache.token_to_kv_pool_allocator
            self.ps = SimpleNamespace(tp_size=tp_size, pp_size=pp_size, attn_dp_size=attn_dp_size)

        def on_idle(self):
            pass

    sched_mod = types.ModuleType("sglang.srt.managers.scheduler")
    sched_mod.Scheduler = Scheduler  # type: ignore[attr-defined]
    sched_mod.SchedulerRequestReceiver = type("Receiver", (), {})  # type: ignore[attr-defined]
    assert patches.SchedulerIdleLimitPatch().patch_idle_hook(sched_mod)
    return Scheduler


def _sglang_report(manager, cache) -> str:
    return (
        f"status={manager.memory_limit_state()['status']} "
        f"mapped_pages={len(manager.page_allocator.inuse)} "
        f"cached_tokens={len(cache.cached)}"
    )


def _assert_sglang_within_limit(scheduler) -> None:
    cache = scheduler.tree_cache
    manager = cache.manager
    assert len(manager.page_allocator.inuse) <= LIMIT_PAGES, _sglang_report(manager, cache)
    assert manager.memory_limit_state()["status"] == "converged"
    assert cache.cached


def test_sglang_idle_scheduler_applies_kvctl_limit(sglang_scheduler):
    scheduler = sglang_scheduler()
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    scheduler.on_idle()

    _assert_sglang_within_limit(scheduler)


def test_sglang_idle_scheduler_applies_set_memory_limit(sglang_scheduler):
    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache

    _set_limit_from_controller(cache.manager)
    assert cache.evicting_threads == []

    scheduler.on_idle()

    assert set(cache.evicting_threads) == {threading.current_thread().name}
    _assert_sglang_within_limit(scheduler)


def test_sglang_allocation_reclaims_before_the_first_idle_pass(sglang_scheduler):
    """Reclaimers exist once the scheduler is built: a busy server may never
    have been idle when an allocation applies a lower limit."""
    scheduler = sglang_scheduler()
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    assert manager.alloc(1) is not None

    _assert_sglang_within_limit(scheduler)


def test_sglang_tensor_parallel_keeps_previous_behavior(sglang_scheduler):
    """TP ranks see a new limit at different iterations; evicting then would
    make their radix caches diverge, so nothing changes with TP > 1."""
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    scheduler.on_idle()

    assert manager.page_allocator.resize_calls == []
    assert manager._shrink_reclaimers == ()


@pytest.fixture
def tp_lockstep(monkeypatch):
    """Two TP ranks sharing a queue group; the MAX all-reduce combines this
    rank's [full, swa] counts with the peer's, which the test sets. Set
    ``stages`` to 2 for a pipeline."""
    from kvcached.integration.sglang import patches, rank_groups

    state = SimpleNamespace(reduces=[], peer=[], groups=[], stages=1)

    def group_max(counts, groups, op):
        assert op == "MAX"
        state.groups.append(list(groups))
        state.reduces.append(list(counts))
        peer = state.peer + [0] * (len(counts) - len(state.peer))
        return [max(here, there) for here, there in zip(counts, peer)]

    parallel_state = SimpleNamespace(
        get_attn_tp_group=lambda: SimpleNamespace(world_size=2, cpu_group="tp-cpu-group"),
        get_pipeline_model_parallel_world_size=lambda: state.stages,
        get_pp_group=lambda: SimpleNamespace(world_size=state.stages, cpu_group="pp-cpu-group"))
    monkeypatch.setattr(rank_groups, "_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(patches, "reduce_counts", group_max)
    return state


def _lockstep_interval() -> int:
    from kvcached.integration.sglang import patches
    return patches._LOCKSTEP_SHRINK_INTERVAL


def _idle_round(scheduler) -> None:
    for _ in range(_lockstep_interval()):
        scheduler.on_idle()


def test_sglang_tensor_parallel_shrinks_in_lockstep(sglang_scheduler, tp_lockstep):
    """With a queue group, TP ranks agree on the eviction once per idle round
    and the pool converges like a single rank's."""
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    for _ in range(_lockstep_interval() - 1):
        scheduler.on_idle()
    assert tp_lockstep.reduces == []  # same pass count on every rank
    scheduler.on_idle()
    excess_tokens = (9 - LIMIT_PAGES) * BLOCKS_PER_PAGE
    assert tp_lockstep.reduces == [[excess_tokens, 0, 0, 0]]
    assert tp_lockstep.groups == [["tp-cpu-group"]]

    # Evicted tokens need not fill whole pages; later rounds finish the job.
    for _ in range(3):
        if manager.memory_limit_state()["status"] == "converged":
            break
        _idle_round(scheduler)
    _assert_sglang_within_limit(scheduler)


def test_sglang_tensor_parallel_alloc_does_not_evict_alone(sglang_scheduler, tp_lockstep):
    """An allocation runs between idle rounds on one rank's timing; it may
    shrink the pool but must not touch the replicated tree."""
    scheduler = sglang_scheduler(tp_size=2)
    cache = scheduler.tree_cache
    manager = cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    manager.alloc(1)

    assert manager._shrink_reclaimers == ()
    assert len(cache.cached) == 32
    assert manager.in_shrink


@pytest.mark.parametrize("hicache", ["scheduler_flag", "cache_controller"])
def test_sglang_tensor_parallel_hicache_without_victim_agreement_keeps_cap(
        sglang_scheduler, tp_lockstep, monkeypatch, hicache):
    """HiCache evictability follows each rank's host backups, so an agreed
    count is not enough. A cache whose ranks cannot agree on victims (#641)
    keeps the native cap."""
    if hicache == "scheduler_flag":
        monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    else:
        monkeypatch.setattr(FakeSGLangCache, "cache_controller", object(), raising=False)
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    _idle_round(scheduler)

    assert tp_lockstep.reduces == []
    assert manager.page_allocator.resize_calls == []
    assert len(scheduler.tree_cache.cached) == 32


@pytest.mark.parametrize("write_policy", ["write_through", "write_back"])
def test_sglang_tensor_parallel_hicache_evicts_agreed_victims(
        sglang_scheduler, tp_lockstep, monkeypatch, write_policy):
    """With victim agreement available, the agreed count goes through it
    instead of native eviction, under either write policy."""
    scheduler, _, trims = _hicache_scheduler(sglang_scheduler, monkeypatch, write_policy)
    fake = scheduler.tree_cache
    fake.evicting_threads.clear()

    _idle_round(scheduler)

    excess_tokens = (9 - LIMIT_PAGES) * BLOCKS_PER_PAGE
    through = write_policy == "write_through"
    assert tp_lockstep.reduces == [[tokens, 0, int(through), int(not through), 0]
                                  for tokens in (0, excess_tokens)]
    assert trims == [excess_tokens]
    assert fake.evicting_threads == []  # native evict() never ran
    assert fake.manager._runtime_control.test_state["can_shrink"] is True


def _hicache(write_policy: str) -> SimpleNamespace:
    """A HiCache whose device leaves the victim protocol (#641) tracks."""
    from kvcached.integration.sglang.hicache_retention import _DeviceLeaves

    return SimpleNamespace(cache_controller=SimpleNamespace(write_policy=write_policy,
                                                            mem_pool_host=SimpleNamespace(available_size=lambda: 32)),
                           evictable_leaves=_DeviceLeaves())


@pytest.mark.parametrize("pools, room", [
    ("single", 32),
    ("group", 32),       # 0.5.20 unified cache, FULL only
    ("group+swa", None),    # a side pool may be the one that is full
    ("slotted", None),      # rounds allocations up to its own slots
    ("buffer", None),       # buffer-only mode keeps nothing on host
])
def test_write_back_host_room_counts_one_kv_host_pool(pools, room):
    from kvcached.integration.sglang.hicache_retention import _host_room

    pool = SimpleNamespace(available_size=lambda: 32)
    if pools == "slotted":
        pool.slot_page_size = 64
    host = {"single": pool, "slotted": pool, "buffer": pool,
            "group": SimpleNamespace(entries=[SimpleNamespace(host_pool=pool)]),
            "group+swa": SimpleNamespace(entries=[SimpleNamespace(host_pool=pool)] * 2)}[pools]
    cache = SimpleNamespace(cache_controller=SimpleNamespace(mem_pool_host=host),
                            buffer_pipeline=object() if pools == "buffer" else None)
    assert _host_room(cache) == room


@pytest.mark.parametrize("write_policy", ["write_through", "write_back"])
def test_sglang_tensor_parallel_hicache_without_victim_protocol_keeps_cap(
        sglang_scheduler, tp_lockstep, monkeypatch, write_policy):
    """Before 0.5.18 a TP HiCache has the controller and write policy, but
    the victim protocol is not installed and the leaves stay a native set.
    An agreed count would evict nothing, so the pool keeps the cap. So does
    a write-back cache, which could switch to write-through at runtime."""
    from kvcached.integration.sglang import hicache_retention

    hicache = _hicache(write_policy)
    hicache.evictable_leaves = set()
    monkeypatch.setattr(hicache_retention, "parallel_trim_cache", lambda scheduler: hicache)
    monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    _idle_round(scheduler)

    assert manager._runtime_control.test_state["can_shrink"] is False
    assert tp_lockstep.reduces == []
    assert len(scheduler.tree_cache.cached) == 32


def test_autopatch_installs_victim_protocol_before_shrink_support(monkeypatch):
    """Patches applied earlier wrap Scheduler.__init__ further in. The victim
    protocol must wrap inside the idle-limit init, so it is installed when
    shrink support is decided."""
    from kvcached.integration.sglang import autopatch, hicache_retention, patches

    entries: list[tuple[type, str]] = []

    class Manager:
        def __init__(self, library):
            pass

        def register_patches_with_versions(self, patches):
            entries.extend((type(patch), versions) for patch, versions in patches)

        def apply_all_patches(self):
            return {}

    monkeypatch.setenv("KVCACHED_AUTOPATCH", "1")
    monkeypatch.setattr(autopatch, "is_integration_version_supported", lambda *args: True)
    monkeypatch.setattr(autopatch, "PatchManager", Manager)
    monkeypatch.setattr(autopatch, "log_patch_results", lambda *args: None)
    autopatch._patch_sglang(None)

    distributed = hicache_retention.DistributedHiCacheRetentionPatch
    assert [versions for patch, versions in entries if patch is distributed] == [">=0.5.13"]
    order = [patch for patch, _ in entries]
    assert (order.index(distributed)
            < order.index(patches.SchedulerIdleLimitPatch))


def test_sglang_tensor_parallel_continues_a_hicache_trim_every_pass(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """A HiCache trim polls once per idle pass, keeping the plan between
    passes, instead of draining it in one hook."""
    from kvcached.integration.sglang import hicache_retention

    hicache = _hicache("write_through")
    calls: List[int] = []
    monkeypatch.setattr(hicache_retention, "parallel_trim_cache", lambda scheduler: hicache)

    def evict_agreed(cache, tokens):
        calls.append(tokens)
        cache._kvcached_shrink_trim = None if len(calls) == 3 else object()
        return True if len(calls) == 3 else None

    monkeypatch.setattr(hicache_retention, "evict_parallel_hicache", evict_agreed)
    monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    _idle_round(scheduler)
    assert calls == [(9 - LIMIT_PAGES) * BLOCKS_PER_PAGE]
    scheduler.on_idle()
    scheduler.on_idle()
    # Continued on the next two passes, each after the group still needs space.
    assert calls[1:] == [0, 0]
    assert len(tp_lockstep.reduces) == 4  # startup agreement and three trim polls
    scheduler.on_idle()
    assert len(calls) == 3


@pytest.mark.parametrize("peer_needs", [False, True])
def test_sglang_tensor_parallel_hicache_trim_stops_once_no_rank_needs_space(
        sglang_scheduler, tp_lockstep, monkeypatch, peer_needs):
    """kvctl can raise the limit while a HiCache trim is pending. The trim
    then stops on every rank, unless a peer still needs the space."""
    from kvcached.integration.sglang import hicache_retention

    hicache = _hicache("write_through")
    calls: List[int] = []
    monkeypatch.setattr(hicache_retention, "parallel_trim_cache", lambda scheduler: hicache)

    def evict_agreed(cache, tokens):
        calls.append(tokens)
        cache._kvcached_shrink_trim = hicache_retention._ShrinkTrim(0, cache.cache_controller.write_policy)

    monkeypatch.setattr(hicache_retention, "evict_parallel_hicache", evict_agreed)
    monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)
    _idle_round(scheduler)
    assert len(calls) == 1

    manager.set_memory_limit(manager.page_size * MAX_PAGES)
    if peer_needs:
        tp_lockstep.peer.extend([12, 0, 0])
    scheduler.on_idle()

    assert not manager.in_shrink
    assert calls[1:] == ([0] if peer_needs else [])
    assert hicache_retention.parallel_hicache_trim_pending(hicache) is peer_needs


def test_lockstep_evicts_once_per_component(monkeypatch):
    """DSV4's C128 KV, C4 KV and C4 index managers share one prefix tree, so
    an agreed count is evicted once, then each manager reclaims its pages."""
    from kvcached.integration.sglang import patches

    evicted: List[int] = []
    reclaimed: List[int] = []

    def reclaimer(index, tokens):
        manager = SimpleNamespace(in_shrink=True,
                                  reclaim_for_shrink=lambda: reclaimed.append(index))
        return SimpleNamespace(swa=False, manager=manager, shrink_tokens=lambda: tokens,
                               priority_ask_pages=0, take_priority_tokens=lambda: 0)

    reclaimers = [reclaimer(0, 16), reclaimer(1, 0), reclaimer(2, 0)]
    monkeypatch.setattr(patches, "_sglang_evict_params_cls", lambda: FakeEvictParams)
    scheduler = SimpleNamespace(tree_cache=SimpleNamespace(evict=evicted.append),
                                _kvcached_lockstep_idle_passes=patches._LOCKSTEP_SHRINK_INTERVAL - 1)
    with mock.patch.object(patches, "reduce_counts", lambda counts, groups, op: counts):
        patches._shrink_in_lockstep(scheduler, reclaimers, ["group"])

    assert evicted == [FakeEvictParams(16)]
    assert reclaimed == [0, 1, 2]


def _hicache_scheduler(sglang_scheduler, monkeypatch, write_policy, *, hicache=None):
    """A TP2 scheduler over a fake HiCache whose agreed trims free the
    oldest cached tokens. Returns the scheduler and the trims requested."""
    from kvcached.integration.sglang import hicache_retention

    if hicache is None:
        hicache = _hicache(write_policy)
    trims: List[int] = []

    def evict_agreed(cache, tokens):
        trims.append(tokens)
        fake = scheduler.tree_cache
        victims, fake.cached = fake.cached[:tokens], fake.cached[tokens:]
        fake.manager.free(victims)
        cache._kvcached_shrink_trim = None
        return True

    monkeypatch.setattr(hicache_retention, "parallel_trim_cache", lambda scheduler: hicache)
    monkeypatch.setattr(hicache_retention, "evict_parallel_hicache", evict_agreed)
    monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    scheduler = sglang_scheduler(tp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)
    return scheduler, hicache, trims


def test_sglang_tensor_parallel_hicache_holds_while_write_policies_differ(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """Ranks on different write policies cannot agree on what a victim is.
    Every rank holds off: kvctl sees the lower max unsupported, a warning is
    logged once, and the shrink resumes once the policies agree again."""
    scheduler, _, trims = _hicache_scheduler(sglang_scheduler, monkeypatch, "write_back")
    manager = scheduler.tree_cache.manager
    tp_lockstep.peer.extend([0, 0, 1, 0])  # the peer switched to write-through

    warnings: List[str] = []
    # The kvcached logger does not propagate to caplog.
    monkeypatch.setattr(logging.getLogger("kvcached"), "warning",
                        lambda message, *args: warnings.append(message % args))
    _idle_round(scheduler)
    _idle_round(scheduler)

    assert trims == [] and len(scheduler.tree_cache.cached) == 32
    assert manager.memory_limit_state()["status"] == "unsupported"
    assert len([message for message in warnings if "Holding KV pool shrinks" in message]) == 1

    tp_lockstep.peer[:] = [0, 0, 0, 1]
    for _ in range(4):
        if manager.memory_limit_state()["status"] == "converged":
            break
        _idle_round(scheduler)
    _assert_sglang_within_limit(scheduler)


@pytest.mark.parametrize("unsupported_peer", [False, True])
def test_sglang_holds_write_back_for_unsupported_host_pool(
        sglang_scheduler, tp_lockstep, monkeypatch, unsupported_peer):
    hicache = _hicache("write_back")
    if unsupported_peer:
        tp_lockstep.peer[:] = [0, 0, 0, 1, 1]
    else:
        hicache.cache_controller.mem_pool_host = SimpleNamespace(entries=[object(), object()])
    scheduler, _, trims = _hicache_scheduler(sglang_scheduler, monkeypatch, "write_back", hicache=hicache)
    manager = scheduler.tree_cache.manager
    assert manager.memory_limit_state()["status"] == "unsupported"
    manager.alloc(0)
    assert not manager.in_shrink
    _idle_round(scheduler)
    assert trims == []
    assert manager.memory_limit_state()["status"] == "unsupported"


def test_sglang_tensor_parallel_hicache_trim_stops_once_write_policies_differ(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """A pending victim-agreement trim stops on every rank once the ranks'
    write policies differ at runtime."""
    from kvcached.integration.sglang import hicache_retention

    scheduler, hicache, trims = _hicache_scheduler(sglang_scheduler, monkeypatch, "write_through")

    def evict_agreed(cache, tokens):
        trims.append(tokens)
        # Still pending.
        cache._kvcached_shrink_trim = hicache_retention._ShrinkTrim(0, cache.cache_controller.write_policy)

    monkeypatch.setattr(hicache_retention, "evict_parallel_hicache", evict_agreed)
    _idle_round(scheduler)
    tp_lockstep.peer.extend([0, 0, 0, 1])  # the peer switched to write-back
    scheduler.on_idle()

    assert trims[1:] == []
    assert not hicache_retention.parallel_hicache_trim_pending(hicache)


@pytest.mark.parametrize("hicache", [False, True])
def test_sglang_tensor_parallel_swa_pool_shrinks_only_without_hicache(
        sglang_scheduler, tp_lockstep, monkeypatch, hicache):
    """HiCache victim agreement covers the full component only, so an SWA
    pool under HiCache keeps the cap; without HiCache it shrinks natively."""
    from kvcached.integration.sglang import hicache_retention

    trims: List[tuple] = []
    if hicache:
        monkeypatch.setattr(hicache_retention, "parallel_trim_cache",
                            lambda scheduler: _hicache("write_through"))
        monkeypatch.setattr(hicache_retention, "evict_parallel_hicache",
                            lambda cache, tokens: trims.append((cache, tokens)))
        monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    cache = sglang_scheduler(tp_size=2).tree_cache
    manager = cache.manager
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        full_attn_allocator=SimpleNamespace(),
        swa_attn_allocator=SimpleNamespace(kvcached_allocator=manager), free_group=None)
    scheduler = sglang_scheduler(tp_size=2)
    [reclaimer] = scheduler._kvcached_shrink_reclaimers
    assert reclaimer.swa

    assert manager._runtime_control.test_state["can_shrink"] is (not hicache)
    if hicache:
        tp_lockstep.peer.extend([0, 4, 0])
        _idle_round(scheduler)
        assert trims == [] and len(cache.cached) == 32


def test_sglang_tensor_parallel_evicts_what_a_peer_needs(sglang_scheduler, tp_lockstep):
    """A rank whose own limit is unchanged still evicts the agreed count, so
    its tree stays identical to the peer that needs the space."""
    scheduler = sglang_scheduler(tp_size=2)
    cache = scheduler.tree_cache
    tp_lockstep.peer.extend([12, 0, 0])

    _idle_round(scheduler)

    assert tp_lockstep.reduces == [[0, 0, 0, 0]]
    assert len(cache.cached) == 32 - 12


def _fake_priority_ledger(manager, monkeypatch, ask_pages: int):
    """A ledger whose higher priority needs ``ask_pages`` of this pool's
    pages, taken from the empty pages it posts first, then its cache."""
    ops = sys.modules["kvcached.vmm_ops"]
    bundle = manager._memory_limit_page_bundle_bytes()
    mapped = len(manager.page_allocator.inuse)
    levels = {"empty": 0, "cache": 0}

    def post(empty, cache, releasing, group_id=0):
        levels.update(empty=empty // bundle, cache=cache // bundle)

    def plan(group_id=0):
        ask = max(0, ask_pages - (mapped - len(manager.page_allocator.inuse)))
        empty = min(ask, levels["empty"])
        cached = min(ask - empty, levels["cache"])
        return dict(limit_bytes=MAX_PAGES * bundle, empty_bytes=empty * bundle,
                    cache_bytes=cached * bundle, running_bytes=0)

    monkeypatch.setattr(ops, "set_kv_reclaimable", post, raising=False)
    monkeypatch.setattr(ops, "kv_reclaim", plan, raising=False)
    manager.world_size = 1
    return levels


def test_sglang_tensor_parallel_offers_cache_but_does_not_evict_alone(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """Under TP the cache is offered to higher priorities, but a priority ask
    only records how much; one rank must not evict its replicated tree."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    levels = _fake_priority_ledger(manager, monkeypatch, ask_pages=4)

    scheduler.on_idle()  # the hook's reclaim, before any lockstep round

    assert levels["cache"] == 32 // BLOCKS_PER_PAGE
    assert len(cache.cached) == 32
    assert tp_lockstep.reduces == []


def test_sglang_tensor_parallel_busy_scheduler_offers_no_cache(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """Ranks evict only when idle, so a busy scheduler offers no cache: the
    ledger asks its running requests, which the decode gate retracts in
    agreement, as before."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: False
    manager = scheduler.tree_cache.manager
    levels = _fake_priority_ledger(manager, monkeypatch, ask_pages=4)

    scheduler.on_idle()

    assert levels["cache"] == 0
    reclaimer, = scheduler._kvcached_shrink_reclaimers
    manager.evict_cache_pages(4)  # the decode gate's call before it retracts
    assert reclaimer.priority_ask_pages == 0
    scheduler.is_fully_idle = lambda: True
    manager.post_reclaimable_levels()
    assert levels["cache"] == 32 // BLOCKS_PER_PAGE


def test_sglang_tensor_parallel_hicache_neither_offers_nor_records(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """HiCache's lockstep trim keeps its first target, so its cache is not
    offered and an ask is not recorded, as before."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    manager = scheduler.tree_cache.manager
    levels = _fake_priority_ledger(manager, monkeypatch, ask_pages=4)
    scheduler.on_idle()
    scheduler._kvcached_shrink_hicache = object()
    reclaimer, = scheduler._kvcached_shrink_reclaimers
    reclaimer.priority_ask_pages = 0  # recorded before HiCache was set

    manager.post_reclaimable_levels()
    manager.evict_cache_pages(4)

    assert levels["cache"] == 0
    assert reclaimer.priority_ask_pages == 0


def test_sglang_tensor_parallel_report_only_group_offers_no_cache(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """A report-only reclaim group never asks its owners to evict, so its
    cache is not offered to higher priorities."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    manager = scheduler.tree_cache.manager
    _fake_priority_ledger(manager, monkeypatch, ask_pages=4)
    scheduler.on_idle()
    manager._priority_reclaim_group = SimpleNamespace(report_only=True)

    assert manager._reclaimable_levels()[1] == 0


def test_sglang_tensor_parallel_evicts_priority_cache_in_lockstep(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """The ranks evict a priority's cache ask together on the idle round and
    release the pages it empties, as a single rank would."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    _fake_priority_ledger(manager, monkeypatch, ask_pages=4)
    mapped = len(manager.page_allocator.inuse)

    _idle_round(scheduler)

    assert tp_lockstep.reduces == [[4 * BLOCKS_PER_PAGE, 0, 0, 1]]
    assert len(cache.cached) == 32 - 4 * BLOCKS_PER_PAGE
    # The evicted tokens shared a page with the null block; the hook's next
    # reclaim asks for the rest.
    assert len(manager.page_allocator.inuse) == mapped - 3
    scheduler._kvcached_idle_reclaim_at = 0.0
    _idle_round(scheduler)
    assert len(manager.page_allocator.inuse) == mapped - 4
    assert tp_lockstep.reduces[-1][0] > 0


@pytest.mark.parametrize("ask_pages,released", [(0, 0), (2, 2)])
def test_sglang_tensor_parallel_releases_only_its_own_priority_ask(
        sglang_scheduler, tp_lockstep, monkeypatch, ask_pages, released):
    """A peer's larger ask makes every rank evict the same prefixes, but each
    rank releases only what its own ledger asked, even none; the rest stays
    mapped. A full or disabled reserve would otherwise unmap it below the
    floor."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    _fake_priority_ledger(manager, monkeypatch, ask_pages=ask_pages)
    mapped = len(manager.page_allocator.inuse)
    tp_lockstep.peer = [4 * BLOCKS_PER_PAGE, 0, 0, 1]

    _idle_round(scheduler)

    assert len(cache.cached) == 32 - 4 * BLOCKS_PER_PAGE
    assert len(manager.page_allocator.inuse) == mapped - released


def test_sglang_tensor_parallel_busy_scheduler_drops_its_ask(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """An ask recorded while idle is not evicted once the scheduler is busy:
    its running requests may need that cache."""
    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    _fake_priority_ledger(manager, monkeypatch, ask_pages=0)
    scheduler.on_idle()
    reclaimer, = scheduler._kvcached_shrink_reclaimers
    reclaimer.priority_ask_pages = 4
    scheduler.is_fully_idle = lambda: False

    for _ in range(_lockstep_interval() - 1):
        scheduler.on_idle()

    assert tp_lockstep.reduces == [[0, 0, 0, 0]]
    assert len(cache.cached) == 32


def test_sglang_tensor_parallel_new_plan_cancels_an_earlier_ask(
        sglang_scheduler, tp_lockstep, monkeypatch):
    """A plan without a cache ask never calls the owner; the ask an earlier
    plan recorded must not be evicted on the next lockstep round."""
    from kvcached.integration.sglang import patches

    scheduler = sglang_scheduler(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    _fake_priority_ledger(manager, monkeypatch, ask_pages=0)
    scheduler.on_idle()
    reclaimer, = scheduler._kvcached_shrink_reclaimers
    reclaimer.priority_ask_pages = 4

    patches._sglang_reclaim_for_priority(scheduler)
    for _ in range(_lockstep_interval() - 1):
        scheduler.on_idle()

    assert tp_lockstep.reduces == [[0, 0, 0, 0]]
    assert len(cache.cached) == 32


@pytest.mark.parametrize("tp_size", [1, 2])
def test_sglang_pipeline_shrinks_in_lockstep(sglang_scheduler, tp_lockstep, tp_size):
    """Pipeline stages reach the idle hook on the same pass, so they agree
    over the PP group as well as the queue group."""
    tp_lockstep.stages = 2
    scheduler = sglang_scheduler(tp_size=tp_size, pp_size=2)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    _idle_round(scheduler)

    assert tp_lockstep.groups == [["tp-cpu-group", "pp-cpu-group"]]
    assert tp_lockstep.reduces == [[(9 - LIMIT_PAGES) * BLOCKS_PER_PAGE, 0, 0, 0]]
    for _ in range(3):
        if manager.memory_limit_state()["status"] == "converged":
            break
        _idle_round(scheduler)
    _assert_sglang_within_limit(scheduler)


def test_native_pipeline_counts_pools_and_keeps_lockstep_shrink(
        sglang_scheduler, tp_lockstep, monkeypatch):
    from kvcached.integration.sglang.scheduler import pipeline

    tp_lockstep.stages = 2
    # Native scheduling can still have one pool here and two on the peer stage.
    monkeypatch.setattr(pipeline, "sum_pipeline_counts", lambda scheduler, count: count + 2)
    scheduler = sglang_scheduler(pp_size=2)
    control = scheduler.tree_cache.manager._runtime_control.test_state
    assert control["expected_participants"] == 3
    assert control["can_shrink"] is True


def test_sglang_pipeline_swa_only_stage_evicts_peer_full_prefix(sglang_scheduler, tp_lockstep):
    tp_lockstep.stages = 2
    cache = sglang_scheduler(pp_size=2).tree_cache
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        _kvcached_dsv4_backing=SimpleNamespace(manager=cache.manager), free_group=None)
    scheduler = sglang_scheduler(pp_size=2)
    assert [r.swa for r in scheduler._kvcached_shrink_reclaimers] == [True]
    tp_lockstep.peer.extend([12, 0, 0])

    _idle_round(scheduler)

    assert tp_lockstep.reduces == [[0, 0, 0, 0]]
    assert len(cache.cached) == 32 - 12


def test_sglang_pipeline_evicts_what_another_stage_needs(sglang_scheduler, tp_lockstep):
    """A stage under its own limit evicts what another stage needs, so the
    stages keep running the same batches."""
    tp_lockstep.stages = 2
    scheduler = sglang_scheduler(pp_size=2)
    tp_lockstep.peer.extend([12, 0, 0])

    _idle_round(scheduler)

    assert len(scheduler.tree_cache.cached) == 32 - 12


@pytest.mark.parametrize("setting", ["hicache", "disaggregation", "dp_attention"])
def test_sglang_pipeline_without_matching_idle_passes_keeps_cap(
        sglang_scheduler, tp_lockstep, monkeypatch, setting):
    """HiCache victims (#641), the PD loops and DP attention stay out of a
    pipeline's lockstep; those pools keep the native cap."""
    tp_lockstep.stages = 2
    if setting == "hicache":
        monkeypatch.setattr(sglang_scheduler, "enable_hierarchical_cache", True, raising=False)
    elif setting == "disaggregation":
        monkeypatch.setattr(sglang_scheduler, "disaggregation_mode",
                            SimpleNamespace(value="prefill"), raising=False)
    scheduler = sglang_scheduler(tp_size=2, pp_size=2,
                                 attn_dp_size=2 if setting == "dp_attention" else 1)
    manager = scheduler.tree_cache.manager
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    _idle_round(scheduler)

    assert tp_lockstep.reduces == []
    assert manager.page_allocator.resize_calls == []
    assert len(scheduler.tree_cache.cached) == 32


def test_sglang_reclaim_stops_while_frees_are_grouped(sglang_scheduler):
    """Grouped frees reach kvcached only at free_group_end; evicting until
    pages empty would drain the whole cache first."""
    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache
    manager = cache.manager
    cache.token_to_kv_pool_allocator.free_group = []
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    scheduler.on_idle()

    excess_pages = 9 - LIMIT_PAGES
    assert len(cache.cached) == 32 - excess_pages * BLOCKS_PER_PAGE
    assert manager.memory_limit_state()["status"] == "pending"


@pytest.mark.parametrize("hisparse", [False, True])
def test_dsv4_backing_is_discovered_for_idle_limit_reclamation(sglang_scheduler, hisparse, monkeypatch):
    from kvcached.integration.sglang import patches

    scheduler = sglang_scheduler()
    manager = scheduler.tree_cache.manager
    cache = scheduler.tree_cache
    original_evict = cache.evict
    cache.swa_evictable_size = lambda: len(cache.cached)
    cache.full_evictable_size = lambda: 0  # The full prefix is still locked.
    cache.evict = lambda params: original_evict(FakeEvictParams(params.swa_num_tokens))
    monkeypatch.setattr(patches, "_sglang_evict_params_cls", lambda: (
        lambda num_tokens=0, swa_num_tokens=0, mamba_num=0: SimpleNamespace(
            num_tokens=num_tokens, swa_num_tokens=swa_num_tokens, mamba_num=mamba_num)))
    # DSV4 keeps native child IDs, exposing only its physical backing manager.
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        full_attn_allocator=SimpleNamespace(), swa_attn_allocator=SimpleNamespace(),
        _kvcached_dsv4_backing=SimpleNamespace(manager=manager,
                                               native_page_bytes=manager.block_mem_size),
    )
    if hisparse:
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(
            logical_attn_allocator=scheduler.token_to_kv_pool_allocator,
            hisparse_attn_allocator=SimpleNamespace(kvcached_allocator=object()),
        )
    scheduler._kvcached_shrink_reclaimers = None
    assert patches._token_kv_managers(scheduler.token_to_kv_pool_allocator) == [manager]
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)
    with mock.patch.object(patches, "_sglang_evict_params_cls", return_value=SimpleNamespace):
        scheduler.on_idle()
    _assert_sglang_within_limit(scheduler)
    assert len(getattr(scheduler, "_kvcached_shrink_reclaimers")) == 1


@pytest.mark.parametrize("owner", ["native", "dsv4", "hisparse"])
@pytest.mark.parametrize("component", ["full", "swa"])
@pytest.mark.parametrize("pending", [None, "free_group", "hicache"])
def test_component_limit_reclaims_only_its_unprotected_prefix(
    monkeypatch, owner, component, pending
):
    """An active full prefix must not prevent reclaiming its expired SWA window.

    Conversely, shrinking FULL must not spend SWA-only eviction capacity.
    Real manager accounting verifies the target is applied only after frees.
    """
    from kvcached.integration.sglang import patches

    monkeypatch.setattr(kcm, "InternalPage", FakePage)
    monkeypatch.setattr(patches, "_sglang_evict_params_cls", lambda: lambda num_tokens=0, swa_num_tokens=0:
                        SimpleNamespace(num_tokens=num_tokens, swa_num_tokens=swa_num_tokens, mamba_num=0))
    managers = {name: _make_manager(False) for name in ("full", "swa")}
    cached: Dict[str, List[int]] = {}
    for name, manager in managers.items():
        blocks = manager.alloc(8 * BLOCKS_PER_PAGE)
        assert blocks is not None
        cached[name] = blocks
    children = {name: SimpleNamespace(free_group=None) for name in managers}
    allocator = SimpleNamespace(
        full_attn_allocator=children["full"], swa_attn_allocator=children["swa"],
        free_group=[] if pending == "free_group" else None,
    )
    if owner == "native":
        for name, child in children.items():
            child.kvcached_allocator = managers[name]
    else:
        allocator._kvcached_dsv4_backing = SimpleNamespace(manager=managers["swa"])
        allocator._kvcached_dsv4_full_backings = (SimpleNamespace(manager=managers["full"]),)
        # Duplicate discovery must not install duplicate callbacks.
        allocator._kvcached_dsv4_swa_backings = (allocator._kvcached_dsv4_backing,)
    exposed = (SimpleNamespace(logical_attn_allocator=allocator)
               if owner == "hisparse" else allocator)
    evictions = []
    deferred: List[int] = []
    writing = pending == "hicache"

    class Cache:
        page_size = 1
        token_to_kv_pool_allocator = allocator

        def full_evictable_size(self):
            return len(cached["full"]) if component == "full" else 0

        def swa_evictable_size(self):
            return len(cached["swa"]) if component == "swa" else 0

        def evict(self, params):
            full = params.num_tokens
            swa = getattr(params, "swa_num_tokens", 0)
            evictions.append((full, swa))
            count = full if component == "full" else swa
            assert count > 0
            assert (swa if component == "full" else full) == 0
            if writing:
                return
            victims = cached[component][:count]
            cached[component] = cached[component][count:]
            if allocator.free_group is not None:
                deferred.extend(victims)
            else:
                managers[component].free(victims)

    class Scheduler:
        def __init__(self):
            self.tree_cache = Cache()
            self.token_to_kv_pool_allocator = exposed
            self.ps = SimpleNamespace(tp_size=1, pp_size=1)

    scheduler = Scheduler()
    reclaimers = patches._register_shrink_reclaimers(scheduler)
    assert len(reclaimers) == 2
    manager = managers[component]
    from runtime_control_fake import attach_control
    attach_control(manager, monkeypatch)
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)
    other = managers["swa" if component == "full" else "full"]
    other_pages = set(other.page_allocator.inuse)
    patches._apply_kvcached_limits_on_idle(scheduler)
    assert evictions
    if pending:
        assert len(evictions) == 1
        assert manager.memory_limit_state()["status"] == "pending"
        assert len(manager.page_allocator.inuse) == 9
        writing = False
        allocator.free_group = None
        if deferred:
            manager.free(deferred)
        manager.reclaim_for_shrink()
    assert manager.memory_limit_state()["status"] == "converged"
    assert len(manager.page_allocator.inuse) <= LIMIT_PAGES
    assert 0 in manager.page_allocator.inuse  # Permanent sentinel survives.
    assert other.page_allocator.inuse == other_pages
    assert cached[component]  # Stop once the physical target is satisfied.


def test_full_only_dsa_reclaimer_reads_the_ordinary_radix_counter():
    from kvcached.integration.sglang import patches

    manager = SimpleNamespace(page_size=16, block_mem_size=16)
    backing = SimpleNamespace(manager=manager, native_page_bytes=8)
    cache = SimpleNamespace(page_size=4, evictable_size=lambda: 24,
                            full_evictable_size=lambda: 0)
    allocator = SimpleNamespace(page_size=4, _kvcached_native_dsa=True,
                                _kvcached_dsa_mla_backing=backing)
    scheduler = type("Scheduler", (), {"tree_cache": cache, "token_to_kv_pool_allocator": allocator})()
    reclaimer = patches._PrefixCacheShrinkReclaimer(scheduler, manager)
    assert reclaimer.count_pages() == 3


def test_dsv4_reclaimer_converts_physical_bytes_to_native_tokens():
    from kvcached.integration.sglang import patches
    manager = SimpleNamespace(page_size=16, block_mem_size=16)
    backing = SimpleNamespace(manager=manager, native_page_bytes=6)
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(page_size=4, swa_evictable_size=lambda: 24),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=4, _kvcached_dsv4_backing=backing))
    # SimpleNamespace cannot be weak-referenced; use a normal scheduler object.
    instance = type("Scheduler", (), vars(scheduler))()
    reclaimer = patches._PrefixCacheShrinkReclaimer(instance, manager)
    assert reclaimer.swa
    assert reclaimer._cache()[2] == 12
    assert reclaimer.count_pages() == 2


def _group_frees(cache, monkeypatch):
    """Free each evicted token separately, as radix nodes do, unless grouped."""
    allocator = cache.token_to_kv_pool_allocator
    groups = []
    evictions = cache.evictions = []

    def begin():
        assert allocator.free_group is None, "free groups cannot be nested"
        allocator.free_group = []
        groups.append(allocator.free_group)

    def end():
        pending, allocator.free_group = allocator.free_group, None
        if pending:
            cache.manager.free([block for victims in pending for block in victims])

    def evict(params):
        num_tokens = params.num_tokens
        cache.evicting_threads.append(threading.current_thread().name)
        victims, cache.cached = cache.cached[:num_tokens], cache.cached[num_tokens:]
        evictions.append(len(victims))
        for block in victims:
            if allocator.free_group is None:
                cache.manager.free([block])
            else:
                allocator.free_group.append([block])

    monkeypatch.setattr(allocator, "free_group_begin", begin, raising=False)
    monkeypatch.setattr(allocator, "free_group_end", end, raising=False)
    monkeypatch.setattr(cache, "evict", evict)
    return groups


def test_sglang_reclaim_frees_each_eviction_once(sglang_scheduler, monkeypatch):
    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache
    manager = cache.manager
    groups = _group_frees(cache, monkeypatch)
    frees = []
    original_free = manager.free

    def free(blocks):
        frees.append(len(blocks))
        return original_free(blocks)

    monkeypatch.setattr(manager, "free", free)
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    scheduler.on_idle()

    _assert_sglang_within_limit(scheduler)
    # One kvcached free per eviction instead of one per evicted token.
    assert frees == cache.evictions
    assert len(groups) == len(cache.evictions)
    assert cache.token_to_kv_pool_allocator.free_group is None


def test_sglang_reclaim_keeps_the_schedulers_free_group(sglang_scheduler, monkeypatch):
    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache
    manager = cache.manager
    groups = _group_frees(cache, monkeypatch)
    allocator = cache.token_to_kv_pool_allocator
    allocator.free_group_begin()
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    scheduler.on_idle()

    # Groups cannot nest: the frees wait for the scheduler, and reclaim does
    # not evict further meanwhile.
    assert len(groups) == 1
    assert len(cache.evictions) == 1
    assert manager.memory_limit_state()["status"] == "pending"
    allocator.free_group_end()
    manager.reclaim_for_shrink()
    _assert_sglang_within_limit(scheduler)


def test_sglang_reclaim_ends_its_free_group_when_eviction_fails(sglang_scheduler, monkeypatch):
    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache
    manager = cache.manager
    _group_frees(cache, monkeypatch)
    evict = cache.evict

    def failing_evict(num_tokens):
        evict(num_tokens)
        raise RuntimeError("injected eviction failure")

    monkeypatch.setattr(cache, "evict", failing_evict)
    freed = []
    original_free = manager.free

    def free(blocks):
        freed.extend(blocks)
        return original_free(blocks)

    monkeypatch.setattr(manager, "free", free)
    manager.set_memory_limit(manager.page_size * LIMIT_PAGES)

    with pytest.raises(RuntimeError, match="injected eviction failure"):
        scheduler.on_idle()

    # The evicted blocks are freed, not stranded in an open group.
    assert cache.token_to_kv_pool_allocator.free_group is None
    assert len(freed) == cache.evictions[0] > 0


def _companion(leases):
    """A lease-backed companion whose page IDs each take one lease page."""
    from kvcached.integration.sglang.native.companion import LeaseCompanion

    companion = object.__new__(LeaseCompanion)
    companion.leases = leases
    return companion


@pytest.mark.parametrize("native,physical,widest", [(1, 64, 1), (3, 64, 2)])
def test_lease_companion_geometry_counts_ids_per_physical_page(native, physical, widest):
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    manager = mock.Mock()
    leases = SWABacking(manager, native_pages=256, native_page_bytes=native, physical_page_bytes=physical)
    companion = _companion(leases)
    assert companion.shrink_geometry() == ({}, widest, -(-physical // native))
    # Physical page 0 is permanent padding; these IDs live past it.
    assert leases.acquire({70, 71, 200})
    owners, _, _ = companion.shrink_geometry()
    assert owners == dict(leases.refs) and sum(owners.values()) >= 3


def test_lease_companion_with_several_lease_pages_per_id_needs_its_own_geometry():
    from kvcached.integration.sglang.native.companion import LeaseCompanion

    class Tiled(LeaseCompanion):
        tiles_per_page = 4  # type: ignore[assignment]

    companion = object.__new__(Tiled)
    with pytest.raises(NotImplementedError):
        companion.shrink_geometry()


def test_qsa_pipeline_index_alone_votes_for_full_prefix_eviction(
        sglang_scheduler, tp_lockstep, monkeypatch):
    from kvcached.integration.sglang import patches
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    tp_lockstep.stages = 2
    scheduler = sglang_scheduler(tp_size=2, pp_size=2)
    cache = scheduler.tree_cache
    # Two full prefix IDs share a physical index page. A third ID remains
    # active on a separate page and must survive the eviction.
    index = mock.Mock(page_size=2, block_mem_size=2, in_shrink=True)
    backing = SWABacking(index, native_pages=8, native_page_bytes=1,
                         physical_page_bytes=2)
    assert backing.acquire({2, 3, 4})
    index.shrink_excess_pages.side_effect = lambda: int(1 in backing.refs)
    cache.cached[:] = [2, 3]
    allocator = scheduler.token_to_kv_pool_allocator
    allocator._pipeline_index = _companion(backing)
    del scheduler._kvcached_shrink_reclaimers
    monkeypatch.setattr(cache.manager, "free", lambda ids: backing.release(set(ids)))

    reclaimers = patches._register_shrink_reclaimers(scheduler)
    assert any(r.manager is index and not r.swa for r in reclaimers)
    _idle_round(scheduler)
    _idle_round(scheduler)
    assert tp_lockstep.reduces == [[1, 0, 0, 0], [1, 0, 0, 0]]
    assert cache.cached == []
    assert backing.live == {4}
    index.free.assert_called_once_with([1])


def test_bound_companion_alone_evicts_full_prefixes_on_one_rank(sglang_scheduler, monkeypatch):
    from kvcached.integration.sglang import patches
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    scheduler = sglang_scheduler()
    cache = scheduler.tree_cache
    # IDs 2 and 3 share a physical companion page; ID 4 stays active on another.
    index = mock.Mock(page_size=2, block_mem_size=2, in_shrink=True)
    backing = SWABacking(index, native_pages=8, native_page_bytes=1, physical_page_bytes=2)
    assert backing.acquire({2, 3, 4})
    index.shrink_excess_pages.side_effect = lambda: int(1 in backing.refs)
    cache.cached[:] = [2, 3]
    monkeypatch.setattr(cache.manager, "_block_backing", _companion(backing))
    monkeypatch.setattr(cache.manager, "free", lambda ids: backing.release(set(ids)))
    del scheduler._kvcached_shrink_reclaimers

    reclaimers = patches._register_shrink_reclaimers(scheduler)
    assert any(r.manager is index for r in reclaimers)
    (reclaim,), _ = index._register_shrink_reclaimer.call_args
    reclaim()
    assert cache.cached == []
    assert backing.live == {4}
    index.free.assert_called_once_with([1])


@pytest.mark.parametrize("sparse_position", [0, 1, 17, 64])
def test_qsa_index_shrink_follows_native_eviction_order(
        sglang_scheduler, tp_lockstep, monkeypatch, sparse_position):
    from kvcached.integration.sglang import patches
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    scheduler = sglang_scheduler(tp_size=2)
    cache = scheduler.tree_cache
    manager = mock.Mock(page_size=64, block_mem_size=64, in_shrink=True)
    leases = SWABacking(manager, native_pages=256, native_page_bytes=1, physical_page_bytes=64)
    dense = list(range(128, 192))
    order = dense[:sparse_position] + [64] + dense[sparse_position:]
    cache.cached[:] = order
    # ID 192 stays live outside the radix cache. Its singleton tile cannot
    # satisfy the quota and must not hold a dense-oldest run to one vote per ID.
    assert leases.acquire({*order, 192})
    manager.shrink_excess_pages.side_effect = lambda: max(0, len(leases.refs) - 2)
    index = _companion(leases)
    scheduler.token_to_kv_pool_allocator._pipeline_index = index
    del scheduler._kvcached_shrink_reclaimers
    monkeypatch.setattr(cache.manager, "free", lambda ids: leases.release(set(ids)))
    patches._register_shrink_reclaimers(scheduler)
    for _ in range(12):
        _idle_round(scheduler)
        if not manager.shrink_excess_pages():
            break
    assert not manager.shrink_excess_pages()
    assert 192 in leases.live
    assert tp_lockstep.reduces[0] == [1, 0, 0, 0]
    if sparse_position == 0:
        assert cache.cached == dense
        assert len(tp_lockstep.reduces) == 1
    elif sparse_position == 64:
        assert cache.cached == [64]
        assert len(tp_lockstep.reduces) <= 12
    else:
        # Once the victim order switches, only the remaining part of the
        # bounded step can evict newer prefixes.
        dropped = len(order) - len(cache.cached)
        assert sparse_position + 1 <= dropped <= sparse_position + 8
        assert cache.cached == order[dropped:]
    assert manager.free.call_count == 1



def test_qsa_tree_state_reclaim_requires_exact_nonquantized_pool():
    from enum import Enum

    from kvcached.integration.sglang import patches

    class Kind(Enum):
        MAMBA = 1

    component = SimpleNamespace(quantizes_checkpoints=False)
    manager = object()
    pool = SimpleNamespace(kvcached_allocator=manager)
    allocator = SimpleNamespace(state=SimpleNamespace(pool=pool), state_slots=SimpleNamespace(_budget_manager=manager))
    cache = SimpleNamespace(components={Kind.MAMBA: component}, mamba_evictable_size=lambda: 2,
                            kv_storage=lambda: SimpleNamespace(_allocator=allocator))
    assert patches._qsa_tree_state_manager(cache) is manager
    component.quantizes_checkpoints = True
    assert patches._qsa_tree_state_manager(cache) is None
    component.quantizes_checkpoints = False
    pool.kvcached_allocator = object()
    assert patches._qsa_tree_state_manager(cache) is None


@pytest.mark.parametrize("full_vote", [0, 4])
def test_qsa_tree_state_shrink_votes_only_for_evictable_slots(sglang_scheduler, tp_lockstep, monkeypatch, full_vote):
    from kvcached.integration.sglang import patches

    scheduler = sglang_scheduler(tp_size=2)
    cache = scheduler.tree_cache
    requests = []
    monkeypatch.setattr(cache, "mamba_evictable_size", lambda: 2, raising=False)
    monkeypatch.setattr(patches, "evict_prefix_cache", lambda cache, params: requests.append(params))
    manager = SimpleNamespace(page_size=16, block_mem_size=4, shrink_excess_pages=lambda: 3, in_shrink=False)
    reclaimer = patches._QsaMambaShrinkReclaimer(scheduler, manager)
    scheduler._kvcached_lockstep_idle_passes = patches._LOCKSTEP_SHRINK_INTERVAL - 1
    tp_lockstep.peer.extend([full_vote, 0, 0])
    patches._shrink_in_lockstep(scheduler, [reclaimer], ["group"])
    assert tp_lockstep.reduces == [[0, 0, 2, 0]]
    assert requests == [FakeEvictParams(num_tokens=full_vote, mamba_num=2)]

    # A PP cap is a negative page count at the tail of the reduction. It
    # must never mask the separate nonnegative Mamba state demand.
    capacity = SimpleNamespace(allocator=SimpleNamespace(kvcached_allocator=object()),
                               shrink_cap=lambda: 30, lower_to=mock.Mock(), trim=mock.Mock())
    scheduler.token_to_kv_pool_allocator._kvcached_capacity = capacity
    scheduler._kvcached_lockstep_idle_passes = patches._LOCKSTEP_SHRINK_INTERVAL - 1
    tp_lockstep.peer[:] = [full_vote, 0, 1, 0, -24]
    patches._shrink_in_lockstep(scheduler, [reclaimer], ["group"])
    assert tp_lockstep.reduces[-1] == [0, 0, 2, 0, -30]
    assert requests == [FakeEvictParams(num_tokens=full_vote, mamba_num=2)] * 2
    capacity.lower_to.assert_called_once_with(24)
    capacity.trim.assert_called_once_with()
    monkeypatch.setattr(reclaimer, "_scheduler", lambda: None)
    assert reclaimer.shrink_tokens() == 0


@pytest.mark.parametrize(("tiles_per_page", "excess", "refs", "evictable", "expected"), [
    (4, 1, 64, 512, 256),  # 64 four-token KV pages share a tile in each layer.
    (4, 3, 64, 512, 256),  # One run also frees its three peer layers' tiles.
    (4, 5, 2, 512, 12),    # Ten owner references, at most four removed per ID.
    (1, 3, 16, 512, 192),  # Three dense single-plane tiles need 48 full IDs.
    (6, 6, 64, 512, 256),  # Two FP4 layers, each with index, K-scale and V-scale planes.
    (4, 5, 64, 12, 12),    # Other KV pages are active or otherwise protected.
])
def test_qsa_index_vote_accounts_for_shared_tiles(sglang_scheduler, tiles_per_page, excess, refs, evictable, expected):
    from kvcached.integration.sglang import patches

    scheduler = sglang_scheduler()
    scheduler.tree_cache.page_size = 4
    scheduler.tree_cache.full_evictable_size = lambda: evictable
    manager = SimpleNamespace(page_size=64, block_mem_size=64, shrink_excess_pages=lambda: excess)
    # 64 one-byte tiles per physical page.
    index = SimpleNamespace(manager=manager,
                            shrink_geometry=lambda: (dict.fromkeys(range(8), refs), tiles_per_page, 64))
    assert patches._CompanionShrinkReclaimer(scheduler, index).shrink_tokens() == expected
