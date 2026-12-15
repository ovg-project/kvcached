# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Resident DSA blocks spanning differently sized native layer pages."""

import copy
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest

from kvcached.integration.vllm.dense_dsa import DenseBlocks, DenseEvictionIndex, DenseLayout, Region


class PageBudget:
    def __init__(self, layout):
        self.pages = set(layout.null_pages())
        self.limit = layout.num_pages
        self.claims = []

    def wait_ready(self):
        pass

    def quarantined_exact_pages(self):
        return set()

    def dense_page_availability(self):
        return self.available_size(), frozenset(), self.available_size()

    def apply_resize_target(self):
        pass

    def reclaim_for_shrink(self):
        pass

    def available_size(self):
        return max(0, self.limit - len(self.pages))

    def alloc_exact(self, pages):
        assert self.pages.isdisjoint(pages)
        self.claims.append(pages)
        if len(pages) > self.available_size():
            return None
        self.pages.update(pages)
        return pages

    def free(self, pages):
        assert set(pages) <= self.pages
        self.pages.difference_update(pages)


def make_blocks():
    # 32 logical blocks, two 3-byte planes and one 5-byte plane.
    layout = DenseLayout(32, 64, 16, (Region(0, 3, 6, 2), Region(12, 5, 10, 1)))
    return DenseBlocks(layout, PageBudget(layout))


def required_pages(live):
    # Byte-address reference independent of the allocator's grouped intervals.
    return {(base + block * width + byte) // 16
            for base, width in [(0, 3), (96, 3), (192, 5)]
            for block in live | {0} for byte in range(width)}


def test_whole_batch_preserves_live_ids_and_retries(monkeypatch):
    blocks = make_blocks()
    assert blocks.alloc(3) == [1, 2, 3]
    before = blocks.manager.pages.copy()
    with monkeypatch.context() as patch:
        original_alloc = blocks.manager.alloc_exact

        def lose_headroom(pages):
            blocks.manager.limit = len(before) + 1
            return original_alloc(pages)

        patch.setattr(blocks.manager, "alloc_exact", lose_headroom)
        assert blocks.alloc(5) is None
    assert blocks.manager.pages == before and blocks.live == {1, 2, 3}
    assert blocks.manager.claims[-1] == [1, 7, 14]
    blocks.manager.limit = blocks.layout.num_pages
    assert blocks.alloc(5) == list(range(4, 9))
    blocks.free([7, 6, 8])
    assert blocks.manager.pages == required_pages(set(range(1, 6)))
    with pytest.raises(ValueError, match="live"):
        blocks.free([1, 1])
    blocks.free(list(range(1, 6)))
    assert blocks.manager.pages == {0, 6, 12}


def test_fragmentation_and_admission_match_native_byte_ranges():
    blocks = make_blocks()
    rng = random.Random(530)
    live: set[int] = set()
    universe = set(range(1, 32))
    for _ in range(250):
        if live and rng.randrange(3) == 0:
            released = rng.sample(sorted(live), rng.randint(1, len(live)))
            blocks.free(released)
            live.difference_update(released)
        else:
            blocks.manager.limit = rng.randint(len(required_pages(live)), 22)
            free = sorted(universe - live)
            affordable: list[int] = []
            for block in free:
                if len(required_pages(live | set(affordable) | {block})) <= blocks.manager.limit:
                    affordable.append(block)
            resident = [b for b in affordable if required_pages(live | {b}) == required_pages(live)]
            available = blocks.available_size()
            # Every quote must fit the byte-range oracle and do at least as
            # well as first-fit, even when it chooses different logical IDs.
            assert available >= len(affordable)
            quoted = copy.deepcopy(blocks).alloc(available)
            assert len(set(quoted)) == available
            assert len(required_pages(live | set(quoted))) <= blocks.manager.limit
            n = rng.randint(0, 32)
            forecast = blocks.missing_pages(n) if n <= available else None
            result = blocks.alloc(n)
            if n <= available:
                assert len(set(result)) == n
                assert set(result).isdisjoint(live)
                assert forecast == len(required_pages(live | set(result)) - required_pages(live))
                if n <= len(resident):
                    assert set(result) <= set(resident)
                else:
                    assert set(resident) <= set(result)
                live.update(result)
            else:
                assert result is None
        assert blocks.live == live
        assert blocks.manager.pages == required_pages(live)
        assert set(blocks.resident) == {b for b in universe - live
                                        if required_pages(live | {b}) == required_pages(live)}


def test_forecast_grant_admits_the_request_at_its_new_budget():
    blocks = make_blocks()
    blocks.alloc(20)
    blocks.free(list(range(5, 20)))
    held = len(blocks.manager.pages)
    blocks.manager.limit = held + 1
    assert blocks.available_size() < 5
    grant = blocks.missing_pages(5)
    blocks.manager.limit = held + grant
    assert len(blocks.alloc(5)) == 5


def test_quarantined_page_is_skipped_on_the_next_exact_claim(monkeypatch):
    blocks = make_blocks()
    bad = {1}  # First plane, offset 1; blocks 5 through 10 intersect it.
    original = blocks.manager.alloc_exact
    monkeypatch.setattr(blocks.manager, "quarantined_exact_pages", lambda: bad)
    monkeypatch.setattr(blocks.manager, "alloc_exact",
                        lambda pages: None if bad.intersection(pages) else original(pages))
    assert blocks.alloc(12) is None
    ids = blocks.alloc(12)
    assert len(ids) == 12 and set(ids).isdisjoint(range(5, 11))
    assert bad.isdisjoint(blocks.manager.pages)


def test_retained_pages_at_zero_headroom_are_priced_by_exact_id(monkeypatch):
    blocks = make_blocks()
    keep = required_pages({24}) - required_pages(set())
    monkeypatch.setattr(blocks.manager, "dense_page_availability", lambda: (0, frozenset(keep), len(keep)))
    def claim(pages):
        assert set(pages) <= keep
        return pages
    monkeypatch.setattr(blocks.manager, "alloc_exact", claim)
    n = blocks.available_size()
    assert n > len(blocks.resident)
    assert blocks.missing_pages(n) == 0
    ids = blocks.alloc(n)
    assert 24 in ids and required_pages(set(ids)) == blocks.manager.pages | keep


def test_fragmented_batch_uses_more_ids_at_the_same_physical_cost():
    page = 2**21
    layout = DenseLayout(1024, 64, page, (Region(0, 8448, 5, 60), Region(300, 41984, 21, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    blocks.alloc(1023)
    blocks.free([*range(200, 600), *range(700, 900)])
    before = set(blocks.manager.pages)
    blocks.manager.limit = len(before) + 60
    assert blocks.available_size() >= 147
    assert blocks.missing_pages(147) == 60
    assert len(blocks.alloc(147)) == 147
    assert len(blocks.manager.pages - before) == 60


def test_unchanged_eviction_count_does_not_walk_cached_offsets(monkeypatch):
    blocks = make_blocks()
    ids = blocks.alloc(20)
    index = DenseEvictionIndex(blocks)
    for block in ids:
        index.add(block)
    expected = len(required_pages(set(ids)) - required_pages(set()))
    monkeypatch.setattr(index, "_candidates", lambda: pytest.fail("scanned unchanged owners"))
    assert index.whole_pages() == index.whole_pages() == expected
    index.remove(10)
    blocks.free([10])
    index.changed([10])
    assert index.whole_pages() == len(blocks.manager.pages - required_pages(set()))


@pytest.mark.parametrize("holes, retained_region, retained_offset, budget, requested, expected", [
    ([(495, 912)], 1, None, 60, 63, 60),
    ([(495, 912)], 0, 2, 60, 63, 60),
    ([], 1, 2, 60, 98, 60),
    ([], 1, 2, 60, 49, 1),
    ([], 1, 2, 120, 49, 1),
    ([(200, 600), (700, 900)], 1, 11, 0, 147, 1),
    ([(200, 600), (700, 900)], 1, 11, 300, 297, 181),
])
def test_batch_demand_with_one_hole_or_partial_retention(monkeypatch, holes, retained_region, retained_offset,
                                                          budget, requested, expected):
    layout = DenseLayout(1024, 64, 2**21, (Region(0, 8448, 5, 60), Region(300, 41984, 21, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    if holes:
        blocks.alloc(1023)
        blocks.free([block for start, stop in holes for block in range(start, stop)])
    region = layout.regions[retained_region]
    retained = (frozenset() if retained_offset is None else frozenset(
        region.start + region.pages_per_layer * layer + retained_offset for layer in range(59)))
    assert retained.isdisjoint(blocks.manager.pages)
    monkeypatch.setattr(blocks.manager, "dense_page_availability", lambda: (budget, retained, budget + len(retained)))
    assert blocks.missing_pages(requested) == expected
    budget = max(budget, expected)
    before = blocks.manager.pages.copy()
    blocks.manager.pages.update(retained)
    def claim(pages):
        new = set(pages) - blocks.manager.pages
        assert len(new) <= budget
        blocks.manager.pages.update(new)
        return pages
    monkeypatch.setattr(blocks.manager, "alloc_exact", claim)
    assert len(blocks.alloc(requested)) == requested
    assert len(blocks.manager.pages - before - retained) == expected


def test_narrow_retention_cannot_discount_wide_layer_shortfall(monkeypatch):
    layout = DenseLayout(1024, 64, 2**21, (Region(0, 8448, 5, 60), Region(300, 41984, 21, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    retained = frozenset(5 * layer + offset for layer in range(60) for offset in range(1, 5)) - {1}
    monkeypatch.setattr(blocks.manager, "dense_page_availability", lambda: (0, retained, len(retained)))
    blocks.available_size()
    affordable = blocks._affordable_runs
    def probe(budget):
        assert budget >= 420
        return affordable(budget)
    monkeypatch.setattr(blocks, "_affordable_runs", probe)
    assert blocks.missing_pages(350) == 420


def test_resident_only_operations_reuse_the_cold_plans(monkeypatch):
    blocks = make_blocks()
    retained = frozenset({4})
    monkeypatch.setattr(blocks.manager, "dense_page_availability", lambda: (1, retained, 2))
    initial = blocks.available_size()
    monkeypatch.setattr(blocks, "_ranked_runs", lambda _: pytest.fail("unchanged cold plan was rebuilt"))
    for _ in range(5):
        ids = blocks.alloc(1)
        assert blocks.available_size() == initial - 1
        blocks.free(ids)
        assert blocks.available_size() == initial


def test_forecast_finds_a_smaller_grant_even_if_an_intermediate_grant_fails():
    blocks = make_blocks()
    ids = blocks.alloc(30)
    blocks.free([block for block in ids if block not in {3, 6, 8, 12, 29}])
    held = len(blocks.manager.pages)
    blocks.manager.limit = held + 6
    assert blocks.available_size() == 20
    blocks.manager.limit = held + 1
    assert blocks.missing_pages(20) == 5
    blocks.manager.limit = held + 5
    assert len(blocks.alloc(20)) == 20


def test_forecast_uses_the_cheaper_grant_when_it_admits_the_batch(monkeypatch):
    page = 2**21
    layout = DenseLayout(2048, 64, page, (Region(0, 8448, 9, 60), Region(540, 41984, 41, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    blocks.alloc(500)
    blocks.free(list(range(1, 499)))
    held = len(blocks.manager.pages)
    for budget in (300, 0, 240):
        blocks.manager.limit = held + budget
        assert blocks.available_size() < 350
        assert blocks.missing_pages(350) == 360
        with monkeypatch.context() as patch:
            patch.setattr(blocks, "_affordable_runs", lambda _: pytest.fail("rescanned stalled demand"))
            assert blocks.missing_pages(350) == 360
    blocks.manager.limit = held + 360
    assert len(blocks.alloc(350)) == 350


def test_backed_holes_leave_only_the_cold_suffix_to_price(monkeypatch):
    page = 2**21
    layout = DenseLayout(32768, 64, page, (Region(0, 8448, 132, 60), Region(7920, 41984, 656, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    blocks.alloc(8192)
    blocks.free(list(range(1, 4096, 2)))
    held = len(blocks.manager.pages)
    blocks.manager.limit = held + 300
    assert blocks.available_size() < 2500
    with monkeypatch.context() as patch:
        patch.setattr(blocks, "_affordable_runs", lambda _: pytest.fail("probed fully backed holes"))
        assert blocks.missing_pages(2500) == blocks.missing_pages(2501) == 600
    blocks.manager.limit = held + 600
    assert len(blocks.alloc(2501)) == 2501


@pytest.mark.parametrize("index_layers", [59, 60])
def test_forecast_prices_each_regions_shortfall_separately(monkeypatch, index_layers):
    page = 2**21
    layout = DenseLayout(32768, 64, page, (Region(0, 8448, 132, index_layers),
                                          Region(132 * index_layers, 41984, 656, 60)))
    blocks = DenseBlocks(layout, PageBudget(layout))
    ids = blocks.alloc(16384)
    # Alternate holes in fully backed pages, then drop two of every five MLA
    # pages while retaining an owner in each overlapping index page.
    def release(block):
        if block < 2048:
            return block % 2
        first = block * 41984 // page
        last = ((block + 1) * 41984 - 1) // page
        return any(offset % 5 in (2, 3) for offset in range(first, last + 1))

    blocks.free([block for block in ids if release(block)])
    held = len(blocks.manager.pages)
    blocks.manager.limit = held + 60
    assert blocks.available_size() < 2500
    probes = []
    affordable = blocks._affordable_runs

    def count_probe(budget):
        probes.append(budget)
        return affordable(budget)

    monkeypatch.setattr(blocks, "_affordable_runs", count_probe)
    assert blocks.missing_pages(2500) == 1800
    assert probes[0] == 1740 and len(probes) <= 2
    blocks.manager.limit = held + 1800
    assert len(blocks.alloc(2500)) == 2500


def test_zero_headroom_skips_an_unbacked_hole():
    blocks = make_blocks()
    blocks.alloc(24)
    blocks.free([*range(7, 16), 20])
    blocks.manager.limit = len(blocks.manager.pages)
    assert blocks.alloc(2) == [7, 8]
    blocks.manager.limit += 1
    assert blocks.missing_pages(1) == 0
    assert blocks.alloc(1) == [20]


def test_eviction_counts_physical_pages_and_protects_active_neighbors():
    blocks = make_blocks()
    ids = blocks.alloc(15)
    index = DenseEvictionIndex(blocks)
    active = {5, 11}
    for block in ids:
        if block not in active:
            index.add(block)
    before = set(blocks.manager.pages)
    assert index.whole_pages() == len(before - required_pages(active))
    victims = index.victims(len(ids), max_pages=1)
    assert victims and active.isdisjoint(victims)
    for block in victims:
        index.remove(block)
    blocks.free(victims)
    assert blocks.manager.pages == required_pages(set(ids) - set(victims))
    assert blocks.manager.pages < before


@pytest.fixture
def dense_pool(monkeypatch):
    from kvcached.integration.vllm.patches import ElasticBlockPoolPatch

    backing = make_blocks()
    manager = backing.manager
    interfaces = ModuleType("kvcached.integration.vllm.interfaces")
    setattr(interfaces, "get_kv_cache_manager", lambda *args, **kwargs: manager)
    monkeypatch.setitem(sys.modules, interfaces.__name__, interfaces)

    class Block:
        def __init__(self, block_id):
            self.block_id = block_id
            self.ref_cnt = 0
            self.is_null = False
            self.block_hash = None

        def reset_hash(self):
            self.block_hash = None

    mod = SimpleNamespace(KVCacheBlock=Block, BlockPool=object)
    patch = ElasticBlockPoolPatch()
    patch.detected_version = "0.20.0"
    patch.inject_elastic_block_pool(mod)
    return mod.ElasticBlockPool(32, 64, 1, 1, True, dense_layout=backing.layout)


def test_dense_reuse_evicts_priority_blocks_before_ordinary_prefixes(dense_pool):
    pool = dense_pool
    blocks = pool.get_new_blocks(31)
    ordinary, priority = blocks[:2]
    keys = [b"ordinary", b"priority"]
    pool.cache_full_blocks(SimpleNamespace(block_hashes=keys), blocks[:2], 0, 2, 64, 0)
    pool.free_blocks([ordinary])
    pool.free_blocks([priority], evict_first=True)
    assert pool.get_new_blocks(1) == [priority]
    assert pool.get_cached_block(keys[0], [0]) == [ordinary]
    assert pool.get_cached_block(keys[1], [0]) is None


def test_scheduler_keeps_cached_prefix_when_exact_claim_loses_headroom(monkeypatch, dense_pool):
    from kvcached.integration.vllm.patches import KVCacheManagerAllocateSlotsPatch
    from kvcached.utils import KVCachePoolExhausted

    pool = dense_pool
    manager = pool.kv_cache_manager
    prefix = pool.get_new_blocks(3)
    hashes = [bytes([i]) for i in range(3)]
    pool.cache_full_blocks(SimpleNamespace(block_hashes=hashes), prefix, 0, 3, 64, 0)
    pool.free_blocks(prefix)
    before = manager.pages.copy()
    # Advisory headroom is stale by the time another engine's claim completes.
    monkeypatch.setattr(manager, "alloc_exact", lambda pages: None)
    with pytest.raises(KVCachePoolExhausted):
        pool.get_new_blocks(12)
    assert manager.pages == before
    assert all(pool.get_cached_block(key, [0])[0] is block for key, block in zip(hashes, prefix))
    single = SimpleNamespace(req_to_blocks=defaultdict(list), num_cached_block={}, block_pool=pool)

    def attach_hit(request_id, hit):
        assert request_id not in single.num_cached_block
        pool.touch([hit])
        single.req_to_blocks[request_id].append(hit)
        single.num_cached_block[request_id] = 1

    coord = SimpleNamespace(block_pool=pool, single_type_managers=[single],
                            get_num_blocks_to_allocate=lambda: 12, allocate_new_computed_blocks=attach_hit,
                            allocate_new_blocks=pool.get_new_blocks)

    class CacheManager:
        coordinator = coord

        def allocate_slots(self, request):
            n = coord.get_num_blocks_to_allocate()
            coord.allocate_new_computed_blocks(request.request_id, prefix[0])
            single.req_to_blocks[request.request_id].extend(coord.allocate_new_blocks(1))
            return coord.allocate_new_blocks(n)

    wrapper = KVCacheManagerAllocateSlotsPatch()
    wrapper.detected_version = "0.20.0"
    wrapper.patch_allocate_slots(SimpleNamespace(KVCacheManager=CacheManager))
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    native = CacheManager()
    step_before = pool._dense_blocks.step_blocks
    for _ in range(2):
        assert native.allocate_slots(SimpleNamespace(request_id="waiting")) is None
        assert not single.num_cached_block and not single.req_to_blocks and prefix[0].ref_cnt == 0
        assert pool._dense_blocks.step_blocks == step_before
    # A smaller batch can reuse the LRU prefix without a new physical page.
    manager.limit = len(before)
    manager.take_step_alloc_blocks = lambda: 0
    manager.dense_demand_pages = lambda n: n
    demand: list[int] = []
    manager.post_demand = demand.append
    pool.begin_demand_step()
    reused = pool.get_new_blocks(3)
    assert len({block.block_id for block in reused}) == 3
    assert manager.pages == before
    pool.post_demand_blocks(0)
    assert demand == [pool._dense_blocks.missing_pages(len(reused))]
    assert demand[0] > 0

    layout = DenseLayout(1024, 64, 2**21, (Region(0, 8448, 5, 60), Region(300, 41984, 21, 60)))
    retained = frozenset(301 + 21 * layer for layer in range(59))
    pool._dense_blocks = DenseBlocks(layout, manager)
    manager.dense_page_availability = lambda: (0, retained, len(retained))
    pool.post_demand_blocks(49)
    assert demand[-1] == 1


def test_priority_targets_require_all_owners_of_a_physical_page():
    from kvcached.integration.vllm.patches import _kvcached_target_pages

    dense = make_blocks()
    ids = dense.alloc(16)
    requests = [SimpleNamespace(request_id="a"), SimpleNamespace(request_id="b")]
    # Leave IDs 5 and 11 outside the running queue (for example, a retained copy).
    by_request = {"a": [i for i in ids if i < 10 and i != 5],
                  "b": [i for i in ids if i >= 10 and i != 11]}
    pool = SimpleNamespace(_dense_blocks=dense, blocks=[SimpleNamespace(ref_cnt=1)] * 32)
    scheduler = SimpleNamespace(kv_cache_manager=SimpleNamespace(
        block_pool=pool, get_block_ids=lambda request_id: [by_request[request_id]]))
    targets = _kvcached_target_pages(scheduler, SimpleNamespace(get_page_occupancy=dict), requests)
    assert {p for p, _ in targets} == required_pages(set(ids)) - required_pages({5, 11})
    for page, owners in targets:
        assert owners == [req for req in requests if page in required_pages(set(by_request[req.request_id]))]


def test_025_fp8_mode_is_restored_only_on_dense_mla(monkeypatch):
    from kvcached.integration.vllm.patches import GPUModelRunnerPatch

    @dataclass(frozen=True)
    class Spec:
        page_size_bytes: int
        cache_dtype_str: str | None = None
        kv_quant_mode: int = 0
        model_version: str | None = None

    iface = ModuleType("vllm.v1.kv_cache_interface")
    setattr(iface, "MLAAttentionSpec", Spec)
    setattr(iface, "KVQuantMode", SimpleNamespace(NONE=0))
    setattr(iface, "get_kv_quant_mode", lambda dtype: 1 if dtype == "fp8_ds_mla" else 0)
    monkeypatch.setitem(sys.modules, iface.__name__, iface)
    index = Spec(8448)
    mla = Spec(41984, "fp8_ds_mla")

    class Runner:
        def get_kv_cache_spec(self):
            return {"mla": mla, "index": index}

    assert GPUModelRunnerPatch().patch_dense_fp8_spec(Runner)
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert Runner().get_kv_cache_spec()["mla"] is mla
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    specs = Runner().get_kv_cache_spec()
    assert specs["mla"].kv_quant_mode == 1 and specs["index"] is index
