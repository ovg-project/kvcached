# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Real SGLang trees must release pages while retaining valid prefixes."""

import types
from array import array
from datetime import timedelta

import pytest
import torch

from kvcached.integration.sglang.page_eviction import (
    evict_prefix_cache,
    supports_page_aware_eviction,
)
from kvcached.integration.sglang.patches import UnifiedRadixCacheLimitPatch

pytest_plugins = ["test_sglang_auto_page_size_native"]


class Manager:
    block_mem_size = 1
    page_size = 4

    def __init__(self, blocks):
        self.allocated = set(blocks)
        self.page_allocator = self

    def group_indices_by_page(self, indices, block_mem_size):
        pages: dict[int, list[int]] = {}
        for block in indices:
            pages.setdefault(block // self.page_size, []).append(block)
        return pages

    def get_page_occupancy(self, pages):
        return {
            page: sum(block // self.page_size == page for block in self.allocated) for page in pages
        }

    def free(self, indices):
        self.allocated.difference_update(indices)


class Allocator:
    device = "cpu"
    storage = None
    has_window_pool = False

    def __init__(self, manager, page_size):
        self.kvcached_allocator = manager
        self.page_size = page_size
        self.free_group = None

    def free(self, indices):
        if self.free_group is not None:
            self.free_group.append(indices.clone())
        else:
            block_ids = torch.unique(indices // self.page_size).cpu().tolist()
            self.kvcached_allocator.free(block_ids)

    def free_segment(self, indices, start_pos):
        self.free(indices)


@pytest.fixture
def native():
    unified = pytest.importorskip("sglang.srt.mem_cache.unified_radix_cache")
    base = pytest.importorskip("sglang.srt.mem_cache.base_prefix_cache")
    init = pytest.importorskip("sglang.srt.mem_cache.cache_init_params")
    return types.SimpleNamespace(unified=unified, base=base, init=init)


def _tree_options(native, swa, page_size):
    if "tree_slots" in native.init.CacheInitParams.__dataclass_fields__:
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW, TreeSlot

        slots: tuple = (TreeSlot(component="FULL", family=TREE_TOKEN),)
        if swa:
            slots += (TreeSlot(component="SWA", family=TREE_WINDOW, window=2 * page_size),)
        # The eviction and backup assertions inspect actual Python tree nodes.
        return {"tree_slots": slots, "tree_core_backend": "python"}

    components: tuple = (native.unified.BASE_COMPONENT_TYPE,)
    if swa:
        components += (native.unified.ComponentType.SWA,)
    return {"tree_components": components}


def make_cache(native, blocks, page_size=1, policy="lru", swa=False, device="cpu"):
    manager = Manager(blocks)
    allocator = Allocator(manager, page_size)
    allocator.device = device
    if swa:
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

        full_allocator = allocator

        class HybridAllocator(SWATokenToKVPoolAllocator):
            def __init__(self):
                self.device = full_allocator.device
                self.page_size = page_size
                self.full_attn_allocator = full_allocator
                self.swa_attn_allocator = Allocator(Manager(blocks), page_size)

            def translate_loc_from_full_to_swa(self, indices):
                return indices.clone()

            def free_full_segment(self, indices, start_pos=0):
                self.full_attn_allocator.free(indices)

            def free_swa_segment(self, indices, start_pos=0):
                self.swa_attn_allocator.free(indices)

            def free_full(self, indices):
                self.free_full_segment(indices)

            def free_swa(self, indices):
                self.free_swa_segment(indices)

            def free_segment(self, indices, start_pos=0):
                self.free_swa_segment(indices, start_pos)
                self.free_full_segment(indices, start_pos)

            def free(self, indices):
                self.free_segment(indices)

        allocator = HybridAllocator()
    cache = native.unified.UnifiedRadixCache(
        native.init.CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            **_tree_options(native, swa, page_size),
            sliding_window_size=2 * page_size if swa else None,
            eviction_policy=policy,
        )
    )
    return cache, manager


def insert(native, cache, tokens, indices):
    cache.insert(
        native.base.InsertParams(
            key=native.unified.RadixKey(token_ids=array("q", tokens)),
            value=torch.tensor(indices, dtype=torch.int64, device=cache.device),
        )
    )


def match(native, cache, tokens):
    result = cache.match_prefix(
        native.base.MatchPrefixParams(
            key=native.unified.RadixKey(token_ids=array("q", tokens)),
        )
    )
    if hasattr(result, "device_prefix_len"):
        path = cache.path_device_indices(result.last_device_node)
        return path[:result.device_prefix_len].tolist(), result.last_device_node
    return result.device_indices.tolist(), result.last_device_node


def core(cache):
    return getattr(cache, "tree_core", cache)


def check_tree(cache):
    # Check the native tree/LRU/lock counters, not just freed block IDs.
    cache.sanity_check()


def _rollback_retention_rank(rank, rendezvous):
    """Construct a rank-local miss using real allocation and native tree code."""
    import torch.distributed as dist
    from sglang.srt.mem_cache import (
        base_prefix_cache,
        cache_init_params,
        unified_radix_cache,
    )
    from test_alloc_rollback import make_manager

    from kvcached.integration.sglang.patches import _sglang_return_journaled_blocks

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        native = types.SimpleNamespace(
            unified=unified_radix_cache, base=base_prefix_cache, init=cache_init_params,
        )
        manager = make_manager(fail_after=3)
        manager.world_size = 1  # SGLang's local pool ownership contract.
        manager._page_release_callbacks = ()
        assert manager.alloc(12) == list(range(12))
        # C=[0,1,2] shares page 0 with running block 3. A=[4,5,6]
        # shares page 1 with a hole; page 2 holds running blocks 8,9,10.
        manager.free([7, 11])
        cache = native.unified.UnifiedRadixCache(
            native.init.CacheInitParams(
                disable=False, req_to_token_pool=None,
                token_to_kv_pool_allocator=Allocator(manager, 1), page_size=1,
                tree_components=(native.unified.BASE_COMPONENT_TYPE,),
            )
        )
        insert(native, cache, [100, 101, 102], [0, 1, 2])  # Oldest: C.
        insert(native, cache, [200, 201, 202], [4, 5, 6])  # Newer: A.
        if rank == 0:
            attempt = manager.alloc(1)
            assert attempt == [7]
            _sglang_return_journaled_blocks([(manager, attempt)])
        # The other rank missed before allocating. The same retry now puts
        # B beside running blocks on rank 0, but beside cached A on rank 1.
        retry = manager.alloc(1)
        assert retry == ([11] if rank == 0 else [7])
        insert(native, cache, [300], retry)
        check_tree(cache)

        patch = UnifiedRadixCacheLimitPatch()
        assert patch.apply(native.unified)
        # Exercise the installed retention callback, without simulating a
        # serving request or calling the private eviction planner directly.
        cache._enforce_prefix_cache_retention(4)
        check_tree(cache)
        hits = [
            len(match(native, cache, tokens)[0])
            for tokens in ([100, 101, 102], [200, 201, 202], [300])
        ]
        all_hits = [None, None]
        dist.all_gather_object(all_hits, hits)
        assert all_hits == [[0, 3, 1], [0, 3, 1]], all_hits
        assert cache.full_evictable_size() == 4
    finally:
        dist.destroy_process_group()


def test_parallel_rollback_retention_keeps_logical_prefixes(native, tmp_path):
    """Two Gloo ranks, bounded fake pages, real manager and SGLang FULL trees."""
    torch.multiprocessing.spawn(
        _rollback_retention_rank,
        args=((tmp_path / "gloo").as_uri(),),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("page_size", [1, 2])
@pytest.mark.parametrize("swa_demand", [0, 3, 4, 6, 20])
@pytest.mark.parametrize("full_demand", [4, 5])
def test_hybrid_collateral_frees_reduce_one_native_fallback(
    native, monkeypatch, page_size, swa_demand, full_demand,
):
    cache, manager = make_cache(native, range(4, 12), page_size, swa=True)
    for block in [4, 8, 5, 9, 6, 10, 7, 11]:
        insert(
            native, cache,
            list(range(100 + block * page_size, 100 + (block + 1) * page_size)),
            list(range(block * page_size, (block + 1) * page_size)),
        )
    assert supports_page_aware_eviction(cache)
    calls = []
    original = cache.evict

    def evict(params):
        calls.append(params)
        return original(params)

    monkeypatch.setattr(cache, "evict", evict)
    params = native.base.EvictParams(
        num_tokens=full_demand * page_size, swa_num_tokens=swa_demand * page_size,
    )
    result = evict_prefix_cache(cache, params)
    expected = min(8, max(full_demand, swa_demand)) * page_size
    assert result == native.base.EvictResult(
        num_tokens_evicted=expected, swa_num_tokens_evicted=expected,
    )
    assert calls == [native.base.EvictParams(num_tokens=4 * page_size)] + (
        [native.base.EvictParams(
            num_tokens=(full_demand - 4) * page_size,
            swa_num_tokens=max(0, swa_demand - 4) * page_size,
        )]
        if swa_demand > 4 or full_demand > 4 else []
    )
    assert params.swa_num_tokens == swa_demand * page_size
    assert len(manager.allocated) == 8 - expected // page_size
    swa_manager = cache.token_to_kv_pool_allocator.swa_attn_allocator.kvcached_allocator
    assert swa_manager.allocated == manager.allocated
    check_tree(cache)


@pytest.mark.parametrize("page_size", [1, 2])
def test_hybrid_native_split_preserves_window_and_tombstones(native, page_size):
    cache, manager = make_cache(native, range(4, 12), page_size, swa=True)
    tokens = list(range(100, 100 + 8 * page_size))
    indices = list(range(4 * page_size, 12 * page_size))
    # Only the last four logical pages have SWA. Native insertion splits the
    # window boundary and caps the leaf at a window for lock granularity.
    cache.insert(native.base.InsertParams(
        key=native.unified.RadixKey(token_ids=array("q", tokens)),
        value=torch.tensor(indices), swa_evicted_seqlen=4 * page_size,
    ))
    swa_manager = cache.token_to_kv_pool_allocator.swa_attn_allocator.kvcached_allocator
    swa_manager.allocated.difference_update(range(4, 8))
    result = evict_prefix_cache(cache, native.base.EvictParams(num_tokens=2 * page_size))
    assert result.num_tokens_evicted == result.swa_num_tokens_evicted == 2 * page_size
    assert match(native, cache, tokens)[0] == indices[:6 * page_size]
    result = evict_prefix_cache(cache, native.base.EvictParams(num_tokens=2 * page_size))
    assert result.num_tokens_evicted == result.swa_num_tokens_evicted == 2 * page_size
    # FULL survives but no reusable trailing SWA window remains.
    assert manager.allocated == {4, 5, 6, 7}
    assert swa_manager.allocated == set()
    assert match(native, cache, tokens)[0] == []
    result = evict_prefix_cache(cache, native.base.EvictParams(num_tokens=2 * page_size))
    assert result.num_tokens_evicted == 4 * page_size  # native whole-node overshoot
    assert result.swa_num_tokens_evicted == 0
    check_tree(cache)


def test_hybrid_locked_window_survives_full_and_native_swa_eviction(native):
    cache, manager = make_cache(native, range(4, 12), swa=True)
    for block in range(4, 12):
        insert(native, cache, [100 + block], [block])
    _, node = match(native, cache, [104])
    receipt = cache.inc_lock_ref(node)
    result = evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4, swa_num_tokens=8))
    assert result.num_tokens_evicted == result.swa_num_tokens_evicted == 7
    assert manager.allocated == {4}
    assert match(native, cache, [104])[0] == [4]
    cache.dec_lock_ref(node, receipt.to_dec_params())
    check_tree(cache)


@pytest.mark.parametrize("swa_demand", [0, 6])
def test_hybrid_deferred_frees_count_once_before_pool_flush(native, swa_demand):
    cache, manager = make_cache(native, range(4, 12), swa=True)
    for block in [4, 8, 5, 9, 6, 10, 7, 11]:
        insert(native, cache, [100 + block], [block])
    allocator = cache.token_to_kv_pool_allocator
    for pool in (allocator.full_attn_allocator, allocator.swa_attn_allocator):
        pool.free_group = []
    result = evict_prefix_cache(
        cache, native.base.EvictParams(num_tokens=4, swa_num_tokens=swa_demand),
    )
    assert result.num_tokens_evicted == result.swa_num_tokens_evicted == max(4, swa_demand)
    assert manager.allocated == set(range(4, 12))
    check_tree(cache)
    for pool in (allocator.full_attn_allocator, allocator.swa_attn_allocator):
        pending, pool.free_group = pool.free_group, None
        for indices in pending:
            pool.free(indices)
    assert len(manager.allocated) == 8 - max(4, swa_demand)
    assert allocator.swa_attn_allocator.kvcached_allocator.allocated == manager.allocated
    assert set(cache._kvcached_radix_block_index.block_owners) == manager.allocated
    check_tree(cache)


def _check_retracted_host_match(scheduler):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    from kvcached.integration.sglang import hicache_retention as retention

    cache = scheduler.tree_cache
    cache.tree_core.set_hicache_enabled()
    retention.prefix_cache_retention._apply_prefix_cache_retention_update(
        {"revision": (1,), "limit_tokens": 0})
    scheduler.process_input_requests([])
    cache.check_hicache_events()
    for resumed in (False, True):
        req = Req(str(resumed), "", array("q", [10, 99]), SamplingParams(max_new_tokens=3))
        if resumed:
            req.output_ids.append(101)
            req.reset_for_retract()
        assert retention.request_slot(req) is None
        req.init_next_round_input(cache)
        prefix_len = req.prefix_len if hasattr(req, "prefix_len") else req.prefix_indices.numel()
        assert prefix_len == 0 and req.host_hit_length == int(resumed)


def _install_retention_scheduler(cache, patch):
    from kvcached.integration.sglang import autopatch

    class Scheduler:
        def __init__(self):
            self.tree_cache = cache
            self.world_group = types.SimpleNamespace(world_size=torch.distributed.get_world_size(),
                                                     cpu_group=torch.distributed.group.WORLD)
            self.enable_hierarchical_cache = True
            self._engine_paused = False

        def process_input_requests(self, requests):
            pass

    module = types.ModuleType("scheduler")
    setattr(module, "Scheduler", Scheduler)
    cache._enforce_prefix_cache_retention = lambda _: None
    cache.cache_controller = types.SimpleNamespace(
        write_policy="write_through", ack_write_queue=[], ack_load_queue=[], start_writing=lambda: None,
    )
    # Exercise the installed registry, version filter and scheduler constructor.
    # Other engine patches and model initialization are outside this cache fixture.
    def apply_selected(manager, hook):
        return hook.apply(module) if hook.patch_name == "distributed_hicache_retention" else True

    patch.setenv("ENABLE_KVCACHED", "true")
    patch.setenv("KVCACHED_AUTOPATCH", "true")
    patch.setattr(autopatch.PatchManager, "_apply_single_patch", apply_selected)
    autopatch._patch_sglang(types.ModuleType("sglang"))
    return Scheduler()


def _hicache_retention_rank(rank, rendezvous):
    import torch.distributed as dist
    from sglang.srt.mem_cache import base_prefix_cache, cache_init_params, unified_radix_cache
    from test_sglang_hicache_distributed_retention import _use_groups

    from kvcached.integration.sglang import hicache_retention as retention

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45),
    )
    try:
        _use_groups(dist.group.WORLD, None)
        native = types.SimpleNamespace(unified=unified_radix_cache, base=base_prefix_cache, init=cache_init_params)
        component = unified_radix_cache.BASE_COMPONENT_TYPE
        for scenario in ("different_keys", "different_backup", "same"):
            cache, manager = make_cache(native, range(2))
            cache.attn_tp_group = dist.group.WORLD
            nodes = []
            for i in range(2):
                tokens = [10 + i + (100 * rank if scenario == "different_keys" else 0)]
                insert(native, cache, tokens, [i])
                _, node_id = match(native, cache, tokens)
                node = cache.tree_core.node_by_id(node_id)
                if scenario != "different_backup" or i or rank == 0:
                    cache.tree_core.commit_backup(node.id, torch.tensor([50 + i]), {})
                nodes.append(node)
            with pytest.MonkeyPatch.context() as patch:
                policy = retention.prefix_cache_retention
                patch.setattr(policy, "_policy", policy._PrefixCacheRetentionPolicy(1))
                scheduler = _install_retention_scheduler(cache, patch)
                for _ in range(4):
                    scheduler.tree_cache.check_hicache_events()
                assert manager.allocated == {"different_keys": {0, 1}, "different_backup": {0}, "same": {1}}[scenario]
                assert [node.evicted for node in nodes] == [scenario == "same", scenario == "different_backup"]
                first_backup = nodes[0].component(component).host_value
                if scenario == "different_backup" and rank == 1:
                    assert first_backup is None
                else:
                    assert first_backup.tolist() == [50]
                assert nodes[1].component(component).host_value.tolist() == [51]
                if scenario == "same":
                    _check_retracted_host_match(scheduler)
    finally:
        dist.destroy_process_group()


def test_hicache_retention_preserves_unified_host_backups(native, tmp_path):
    cache, _ = make_cache(native, [])
    if not hasattr(getattr(cache, "tree_core", None), "commit_backup"):
        pytest.skip("requires SGLang's split UnifiedRadixCache tree core")
    torch.multiprocessing.spawn(
        _hicache_retention_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True,
    )


@pytest.mark.parametrize("policy", ["lru", "lfu"])
@pytest.mark.parametrize("session_field", [True, False], ids=["current", "pre_0_5_17"])
def test_page_selection_retains_scattered_old_prefixes(native, policy, session_field):
    cache, manager = make_cache(native, range(4, 12), policy=policy)
    if not session_field and hasattr(cache, "enable_session_radix_cache"):
        # SGLang <= 0.5.16 has no enable_session_radix_cache field.
        del cache.enable_session_radix_cache
    # Native eviction picks 4,8,5,9: both pages stay mapped. Page selection
    # picks one complete page instead, retaining the other four prefixes.
    order = [4, 8, 5, 9, 6, 10, 7, 11]
    for block in order:
        insert(native, cache, [100 + block], [block])

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))

    assert len(manager.allocated) == 4
    assert len({block // 4 for block in manager.allocated}) == 1
    assert cache.full_evictable_size() == 4
    for block in order:
        assert match(native, cache, [100 + block])[0] == (
            [block] if block in manager.allocated else []
        )
    check_tree(cache)


@pytest.mark.parametrize("page_size,budget", [(1, 4), (2, 7)])
def test_suffix_split_keeps_reusable_prefix(native, page_size, budget):
    cache, manager = make_cache(native, range(4, 12), page_size)
    tokens = list(range(100, 100 + 8 * page_size))
    indices = list(range(4 * page_size, 12 * page_size))
    insert(native, cache, tokens, indices)

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=budget))

    assert manager.allocated == {4, 5, 6, 7}
    assert match(native, cache, tokens)[0] == indices[: 4 * page_size]
    assert cache.full_evictable_size() == 4 * page_size
    assert set(cache._kvcached_radix_block_index.block_owners) == manager.allocated
    check_tree(cache)


@pytest.mark.parametrize("swa", [False, True])
def test_internal_suffix_closure_removes_children(native, swa):
    cache, manager = make_cache(
        native, [4, 5, 6, 7, 100, 150, 151, 152], page_size=2, swa=swa,
    )
    first = [10, 11, 12, 13, 14, 15, 20, 21]
    second = [10, 11, 12, 13, 14, 15, 30, 31]
    insert(native, cache, first, [200, 201, 8, 9, 10, 11, 12, 13])
    insert(native, cache, second, [300, 301, 302, 303, 304, 305, 14, 15])

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=8))

    assert manager.allocated == {100}
    assert match(native, cache, first)[0] == [200, 201]
    assert match(native, cache, second)[0] == [200, 201]
    check_tree(cache)


def test_locked_prefix_pins_its_physical_page(native):
    cache, manager = make_cache(native, range(4, 12))
    for block in range(4, 12):
        insert(native, cache, [100 + block], [block])
    _, locked = match(native, cache, [104])
    receipt = cache.inc_lock_ref(locked)

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))

    assert manager.allocated == {4, 5, 6, 7}
    assert match(native, cache, [104])[0] == [4]
    cache.dec_lock_ref(locked, receipt.to_dec_params())
    check_tree(cache)


def test_no_reclaimable_page_uses_native_lru(native):
    # Every cached block shares a page with a running block.
    cache, manager = make_cache(native, [4, 5, 8, 9])
    insert(native, cache, [100], [4])
    insert(native, cache, [101], [8])

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=1))

    assert manager.allocated == {5, 8, 9}
    assert match(native, cache, [101])[0] == [8]
    check_tree(cache)


@pytest.mark.parametrize("page_size", [1, 2])
def test_selected_and_native_fallback_count_actual_frees(native, monkeypatch, page_size):
    cache, manager = make_cache(native, range(4, 12), page_size)
    insert(
        native,
        cache,
        list(range(100, 100 + 8 * page_size)),
        list(range(4 * page_size, 12 * page_size)),
    )
    calls = []
    original = cache.evict

    def evict(params):
        calls.append(params)
        return original(params)

    monkeypatch.setattr(cache, "evict", evict)
    params = native.base.EvictParams(num_tokens=5 * page_size)
    result = evict_prefix_cache(cache, params)

    assert calls == [
        native.base.EvictParams(num_tokens=4 * page_size),
        native.base.EvictParams(num_tokens=page_size),
    ]
    # The fallback removes the whole retained node, overshooting its demand.
    assert result.num_tokens_evicted == 8 * page_size
    assert result.swa_num_tokens_evicted == result.mamba_num_evicted == 0
    assert params == native.base.EvictParams(num_tokens=5 * page_size)
    assert manager.allocated == set()
    assert cache._kvcached_radix_block_index.block_owners == {}
    check_tree(cache)


def test_failure_restores_cached_priority_and_allows_retry(native, monkeypatch):
    cache, manager = make_cache(native, range(4, 12))
    # Populate FullComponent's bound strategy before page-aware eviction.
    manager.allocated.add(100)
    insert(native, cache, [500], [100])
    cache.evict(native.base.EvictParams(num_tokens=1))
    for block in [4, 8, 5, 9, 6, 10, 7, 11]:
        insert(native, cache, [100 + block], [block])
    tree = core(cache)
    full = cache.components[native.unified.BASE_COMPONENT_TYPE]
    strategy = tree.eviction_strategy
    callback = getattr(full, "session_ref_eviction_strategy", None)
    original = cache.evict

    def failing_evict(params):
        raise RuntimeError("injected eviction failure")

    monkeypatch.setattr(cache, "evict", failing_evict)
    with pytest.raises(RuntimeError, match="injected eviction failure"):
        evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))
    assert tree.eviction_strategy is strategy
    assert getattr(full, "session_ref_eviction_strategy", None) is callback

    monkeypatch.setattr(cache, "evict", original)
    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))
    assert len({block // 4 for block in manager.allocated}) == 1
    assert tree.eviction_strategy is strategy
    assert getattr(full, "session_ref_eviction_strategy", None) is callback
    check_tree(cache)


@pytest.mark.parametrize("failure", ["split", "selected", "fallback", "budget_mismatch"])
@pytest.mark.parametrize("swa", [False, True])
def test_partial_failure_resyncs_index_and_restores_policy(native, monkeypatch, failure, swa):
    cache, manager = make_cache(native, range(4, 12), swa=swa)
    tokens = list(range(100, 108))
    # Bind the native callback before the operation to verify identity recovery.
    manager.allocated.add(100)
    insert(native, cache, [500], [100])
    cache.evict(native.base.EvictParams(num_tokens=1))
    if failure == "budget_mismatch":
        for block in [4, 8, 5, 9, 6, 10, 7, 11]:
            insert(native, cache, [100 + block], [block])
    else:
        insert(native, cache, tokens, list(range(4, 12)))
    tree = core(cache)
    full = cache.components[native.unified.BASE_COMPONENT_TYPE]
    strategy = tree.eviction_strategy
    callback = getattr(full, "session_ref_eviction_strategy", None)
    original_split = tree._split_node
    original_evict = cache.evict
    calls = []

    def split_then_fail(*args):
        original_split(*args)
        raise RuntimeError("injected partial failure")

    def evict_then_fail(params):
        calls.append(params.num_tokens)
        if failure == "budget_mismatch":
            return original_evict(native.base.EvictParams(num_tokens=1))
        result = original_evict(params)
        if failure == "selected" or len(calls) == 2:
            raise RuntimeError("injected partial failure")
        return result

    if failure == "split":
        monkeypatch.setattr(tree, "_split_node", split_then_fail)
    else:
        monkeypatch.setattr(cache, "evict", evict_then_fail)
    params = native.base.EvictParams(num_tokens=5 if failure == "fallback" else 4)
    error = (
        "exact selected-node budget" if failure == "budget_mismatch" else "injected partial failure"
    )
    with pytest.raises(RuntimeError, match=error):
        evict_prefix_cache(cache, params)

    assert manager.allocated == (
        set(range(4, 12))
        if failure == "split"
        else set()
        if failure == "fallback"
        else set(range(5, 12))
        if failure == "budget_mismatch"
        else {4, 5, 6, 7}
    )
    assert tree.eviction_strategy is strategy
    assert getattr(full, "session_ref_eviction_strategy", None) is callback
    assert set(cache._kvcached_radix_block_index.block_owners) == manager.allocated
    assert cache.full_evictable_size() == len(manager.allocated)
    if failure == "fallback":
        assert calls == [4, 1]
    check_tree(cache)

    monkeypatch.setattr(tree, "_split_node", original_split)
    monkeypatch.setattr(cache, "evict", original_evict)
    result = evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))
    assert result.num_tokens_evicted == (4 if failure != "fallback" else 0)
    assert result.swa_num_tokens_evicted == (result.num_tokens_evicted if swa else 0)
    assert result.mamba_num_evicted == 0
    assert manager.allocated == (
        {4, 5, 6, 7}
        if failure == "split"
        else {9, 10, 11}
        if failure == "budget_mismatch"
        else set()
    )
    assert set(cache._kvcached_radix_block_index.block_owners) == manager.allocated
    assert tree.eviction_strategy is strategy
    check_tree(cache)


def test_deferred_frees_keep_pages_mapped_until_group_flush(native):
    cache, manager = make_cache(native, range(4, 12))
    insert(native, cache, list(range(100, 108)), list(range(4, 12)))
    allocator = cache.token_to_kv_pool_allocator
    allocator.free_group = []

    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=4))

    assert manager.allocated == set(range(4, 12))
    assert cache.full_evictable_size() == 4
    pending, allocator.free_group = allocator.free_group, None
    for indices in pending:
        allocator.free(indices)
    assert manager.allocated == {4, 5, 6, 7}
    check_tree(cache)


@pytest.mark.parametrize(
    "unsupported",
    [
        "custom_swa",
        "mamba",
        "hicache",
        "session",
        "custom_core",
        "custom_component",
        "linker",
    ],
)
def test_unsupported_configurations_keep_native_eviction(native, monkeypatch, unsupported):
    cache, manager = make_cache(native, range(4, 12))
    if unsupported in ("custom_swa", "mamba"):
        cache.tree_components = (
            *cache.tree_components,
            getattr(
                native.unified.ComponentType, "SWA" if unsupported == "custom_swa" else "MAMBA",
            ),
        )
    elif unsupported == "hicache":
        cache.cache_controller = object()
    elif unsupported == "session":
        cache.enable_session_radix_cache = True
    elif unsupported == "custom_core":
        cache.tree_core = types.SimpleNamespace()
    elif unsupported == "custom_component":
        cache.components[native.unified.BASE_COMPONENT_TYPE] = object()
    else:
        core(cache).enable_external_cache_linker = True
    assert not supports_page_aware_eviction(cache)
    calls = []
    sentinel = object()

    def native_evict(params):
        calls.append(params)
        return sentinel

    monkeypatch.setattr(cache, "evict", native_evict)
    params = native.base.EvictParams(num_tokens=4)
    assert evict_prefix_cache(cache, params) is sentinel
    assert calls == [params]
    assert manager.allocated == set(range(4, 12))


def test_retention_hook_and_reset_use_unified_page_planner(native, monkeypatch):
    import kvcached.prefix_cache_retention as retention

    monkeypatch.setattr(retention, "_policy", retention._PrefixCacheRetentionPolicy(4))
    cache_cls = native.unified.UnifiedRadixCache
    original_init = cache_cls.__init__
    original_reset = cache_cls.reset
    monkeypatch.setattr(cache_cls, "cache_finished_req", lambda self, req: None)
    # Record patch mutations so pytest restores the real engine afterwards.
    monkeypatch.setattr(cache_cls, "__init__", original_init)
    monkeypatch.setattr(cache_cls, "reset", original_reset)
    monkeypatch.setattr(cache_cls, "_enforce_prefix_cache_retention", None, raising=False)
    patch = UnifiedRadixCacheLimitPatch()
    monkeypatch.setattr(patch.version_manager, "detect_version", lambda _: "0.5.20")
    assert patch.apply(native.unified)
    cache, manager = make_cache(native, range(4, 12))
    for block in [4, 8, 5, 9, 6, 10, 7, 11]:
        insert(native, cache, [100 + block], [block])

    cache.cache_finished_req(None)

    assert len({block // 4 for block in manager.allocated}) == 1
    assert cache._kvcached_radix_block_index is not None
    retention._policy.set_limit(0)
    assert manager.allocated == set()
    cache.reset()
    assert cache._kvcached_radix_block_index is None
    check_tree(cache)


@pytest.mark.parametrize("attention,buffers", [("MHA", 2), ("MLA", 1)])
@pytest.mark.parametrize("swa", [False, True])
def test_cuda_page_release_preserves_retained_kv(native, pools, attention, buffers, swa):
    iface, managers = pools
    cell_bytes = 256 * 1024
    raw = iface.alloc_kv_cache(
        (32, 1, cell_bytes // 2),
        torch.bfloat16,
        "cuda:0",
        2,
        page_size=2,
        attention_type=attention,
    )
    tensors = raw if attention == "MLA" else raw[0] + raw[1]
    manager = iface.get_kv_cache_manager(16, 2, cell_bytes, 2, num_kv_buffers=buffers)
    managers.append(manager)
    manager.wait_ready(timeout=10)
    allocated = manager.alloc(11)
    assert allocated == list(range(1, 12))
    allocator = Allocator(manager, page_size=2)
    allocator.device = "cuda:0"
    swa_manager = None
    swa_tensors = []
    if swa:
        swa_k, swa_v = iface.alloc_kv_cache(
            (32, 1, cell_bytes // 2), torch.bfloat16, "cuda:0", 2,
            page_size=2, group_id=1,
        )
        swa_tensors = swa_k + swa_v
        swa_manager = iface.get_kv_cache_manager(16, 2, cell_bytes, 2, group_id=1)
        managers.append(swa_manager)
        swa_manager.wait_ready(timeout=10)
        assert swa_manager.alloc(11) == allocated
        cache, _ = make_cache(native, [], page_size=2, swa=True, device="cuda:0")
        composite = cache.token_to_kv_pool_allocator
        composite.full_attn_allocator = allocator
        composite.swa_attn_allocator = Allocator(swa_manager, 2)
    else:
        cache = native.unified.UnifiedRadixCache(
            native.init.CacheInitParams(
                disable=False, req_to_token_pool=None,
                token_to_kv_pool_allocator=allocator, page_size=2,
                tree_components=(native.unified.BASE_COMPONENT_TYPE,),
            )
        )
    tensors += swa_tensors
    for block in allocated:
        for tensor in tensors:
            tensor[block * 2 : block * 2 + 2].fill_(block)
    torch.cuda.synchronize()
    for block in [4, 8, 5, 9, 6, 10, 7, 11]:
        insert(native, cache, [100 + block * 2, 101 + block * 2], [block * 2, block * 2 + 1])
    before = manager.page_allocator.get_num_inuse_pages()
    swa_before = (
        swa_manager.page_allocator.get_num_inuse_pages() if swa_manager is not None else 0
    )

    result = evict_prefix_cache(
        cache, native.base.EvictParams(num_tokens=8, swa_num_tokens=8 if swa else 0),
    )

    torch.cuda.synchronize()
    assert manager.operation_snapshot().operation_errors_total == 0
    assert result.num_tokens_evicted == 8
    assert result.swa_num_tokens_evicted == (8 if swa else 0)
    assert manager.page_allocator.get_num_inuse_pages() == before - 1
    if swa_manager is not None:
        assert swa_manager.operation_snapshot().operation_errors_total == 0
        assert swa_manager.page_allocator.get_num_inuse_pages() == swa_before - 1
    retained = [
        block
        for block in range(4, 12)
        if match(native, cache, [100 + block * 2, 101 + block * 2])[0]
    ]
    assert len(retained) == 4
    assert len({block // 4 for block in retained}) == 1
    for block in [1, 2, 3, *retained]:
        for tensor in tensors:
            assert torch.all(tensor[block * 2 : block * 2 + 2] == block).item()
    torch.cuda.synchronize()
    evict_prefix_cache(cache, native.base.EvictParams(num_tokens=cache.full_evictable_size()))
    manager.free([1, 2, 3])
    if swa_manager is not None:
        swa_manager.free([1, 2, 3])
        assert swa_manager.operation_snapshot().operation_errors_total == 0
    assert manager.operation_snapshot().operation_errors_total == 0
    check_tree(cache)


def test_agreed_host_victim_frees_its_host_copy(native, monkeypatch):
    """A write-back shrink whose host is full drops an agreed host-only leaf
    through the native per-leaf path."""
    from unittest.mock import Mock

    from kvcached.integration.sglang.hicache_retention import _evict_host

    cache, _ = make_cache(native, range(8))
    insert(native, cache, range(8), range(8))
    tree = cache.tree_core
    node = next(iter(tree.root_node.children.values()))
    node.component_data[native.unified.BASE_COMPONENT_TYPE].host_value = torch.arange(100, 108)
    demoted = tree.demote(node.id)
    cache._free_values(demoted.device_frees, demoted.host_frees)
    assert node in tree.evictable_host_leaves
    free_host = Mock()
    monkeypatch.setattr(cache.components[native.unified.BASE_COMPONENT_TYPE], "free_host_values", free_host)

    _evict_host(cache, [node])

    assert not tree.root_node.children and not tree.evictable_host_leaves
    assert free_host.call_args.args[0][0].tolist() == list(range(100, 108))
    check_tree(cache)
