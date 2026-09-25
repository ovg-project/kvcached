# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Exact-ID manager contracts with a deterministic, GPU-free page backend."""
import ast
import functools
import operator
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from threading import Event, RLock
from types import SimpleNamespace
from typing import Any

import pytest

from kvcached import cross_page
from kvcached.cross_page import CrossPageLayout, _PageFrontier, block_pages


@pytest.fixture(scope="module", autouse=True)
def native_planner(tmp_path_factory):
    """Run the C++ planner in a CPU process in builds without the GPU module."""
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path_factory.mktemp("cross-page") / "planner"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-I", str(root / "csrc/inc"), str(root / "tests/cpp/cross_page_driver.cpp"),
                    "-o", str(binary)], check=True)
    with subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc, pytest.MonkeyPatch.context() as patch:
        def plan(gains, joins, order, budget, need, count_only, reserved):
            assert proc.stdin and proc.stdout
            print(len(gains), budget, need, int(count_only), reserved, *gains, *joins, *order,
                  file=proc.stdin, flush=True)
            score, size, *values = map(int, proc.stdout.readline().split())
            return values[size:], score, values[:size]

        patch.setattr(cross_page, "_plan_pages", plan)
        yield


class UnsafeMapping(RuntimeError):
    pass


class RejectedResize(RuntimeError):
    pass


class Page:
    def __init__(self, page_id, page_size=16):
        self.page_id = page_id
        self.page_size = page_size
        self.free = []

    @staticmethod
    def get_block_range(page_id, page_size, block_size):
        return ((page_id * page_size + block_size - 1) // block_size,
                (page_id + 1) * page_size // block_size)

    def init(self, block_size, max_block_id=None):
        start, end = self.get_block_range(self.page_id, self.page_size, block_size)
        if max_block_id is not None:
            end = min(end, max_block_id)
        self.free = list(range(start, end))

    def get_free_blocks(self):
        return list(self.free)

    def num_free_blocks(self):
        return len(self.free)

    def alloc_exact(self, ids):
        if not set(ids) <= set(self.free):
            return False
        self.free = [i for i in self.free if i not in ids]
        return True

    def full(self):
        return not self.free


class Backend:
    allocatable_page_ids: Any

    def __init__(self):
        self.calls = []
        self.released = []
        self.fail_page = None
        self.failure = None
        self.page_size = 16
        self.resize_target = -1
        self.reserved_pages = 0

    def get_num_reserved_pages(self):
        return self.reserved_pages

    def allocatable_page_snapshot(self, limit=None, neighbors=()):
        return self.allocatable_page_ids(limit, neighbors), self.reserved_pages

    def get_num_free_pages(self):
        return 8

    def get_resize_target(self):
        return self.resize_target

    def try_alloc_page_at(self, page_id):
        self.calls.append(page_id)
        if page_id == self.fail_page:
            if self.failure is not None:
                raise self.failure
            return None
        return Page(page_id, self.page_size)

    def free_pages(self, page_ids):
        self.released.extend(page_ids)


def make_manager():
    source = Path(__file__).resolve().parents[1] / 'kvcached/kv_cache_manager.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'KVCacheManager')
    selected = {'alloc_exact', '_alloc_exact_ready', '_alloc_exact_impl', '_release_unclaimed_exact_pages',
                'can_alloc_exact', '_can_alloc_exact_ready', '_exact_claim_preflight',
                'exact_recovery_quote', '_acquire_block_backing', 'invalidate_physical_capacity',
                'take_step_alloc_blocks', 'free',
                '_apply_resize_target', '_retiring_page_ids', '_unreusable_page_ids'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name in selected]
    # Extract the production methods, not copies, without importing torch or
    # loading the compiled GPU extension. Calls to the native layer are fakes.
    synchronized = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'synchronized')
    after_init = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == '_after_post_init')
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
                        names=[ast.alias(name='annotations')], level=0), synchronized, after_init, cls],
                        type_ignores=[])
    namespace: dict[str, Any] = {'operator': operator, 'InternalPage': Page,
                 'StateConsistencyError': UnsafeMapping,
                 'QuarantinedResizeError': RejectedResize,
                 'logger': SimpleNamespace(warning=lambda message: None),
                 'functools': functools, 'nullcontext': nullcontext}
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    manager = namespace['KVCacheManager']()
    namespace['block_pages'] = block_pages
    manager._lock = RLock()
    manager._growth_retry = None  # The method-only fixture omits class defaults.
    manager._virtual_num_blocks = 32
    manager._logical_allocated_blocks = 0
    manager.reserve_null_block = True
    manager.block_mem_size = 4
    manager.page_size = 16
    manager.num_layers = 2
    manager.num_kv_buffers = 1
    manager.reserved_blocks = []
    manager.full_pages = {}
    manager.avail_pages = {}
    manager.num_avail_blocks = 0
    manager._retired_pages = []
    manager.in_shrink = False
    manager.page_allocator = Backend()
    manager._operation_counters = {}
    manager._increment_operation_counter = lambda key, value=1: manager._operation_counters.update(
        {key: manager._operation_counters.get(key, 0) + value})
    manager._record_operation_error = lambda *args, **kwargs: None
    manager._wait_post_init = lambda: None
    manager.wait_ready = lambda: None
    manager.available_size = lambda: 32
    manager._get_cached_avail_physical_pages = lambda: 8
    manager.resize = lambda size: None
    manager._record_native_fatal = lambda operation, exc: isinstance(exc, UnsafeMapping)
    manager.failures = []
    manager._lifecycle = SimpleNamespace(mark_failed=lambda reason, exc: manager.failures.append(exc))
    return manager


def test_exact_quote_passes_only_unmapped_pages_and_carries_shared_bytes():
    manager = make_manager()
    assert manager.alloc_exact([4]) == [4]
    calls = []

    def quote(pages):
        calls.append(pages)
        return 32, [3], 0

    manager.page_allocator.exact_recovery_quote = quote
    assert manager.exact_recovery_quote([5, 8]) == (32, [3], 0)
    assert calls == [[2]]
    assert manager.page_allocator.calls == [1]


def test_exact_quote_with_no_local_headroom_or_reserves():
    manager = make_manager()
    manager.available_size = lambda: 0
    manager._get_cached_avail_physical_pages = lambda: 0
    manager.page_allocator.exact_recovery_quote = lambda pages: (32 * len(pages), [], 0)
    assert manager.alloc_exact([8]) is None
    assert manager.exact_recovery_quote([8]) == (32, [], 0)


def test_paired_exact_miss_preserves_existing_page_and_reserved_ids():
    from unittest.mock import Mock

    manager = make_manager()
    assert manager.alloc_exact([4]) == [4]
    manager.reserved_blocks = [4]
    backing = Mock()
    manager._block_backing = backing
    backing.recover_full.return_value = False
    backing.can_acquire.return_value = False
    assert not manager.can_alloc_exact([4, 8])
    claims = []

    def acquire(ids, *, placement):
        assert placement == [4, 8]
        claims.append(list(ids))
        return len(claims) > 1

    backing.acquire.side_effect = acquire
    assert manager.alloc_exact([4, 8]) is None
    assert manager.reserved_blocks == [4] and set(manager.avail_pages) == {1}
    assert manager.page_allocator.released == [2]
    assert manager.alloc_exact([4, 8]) == [4, 8]
    assert claims == [[8], [8]]


def test_paired_exact_claim_refreshes_a_cached_miss_after_peer_release():
    from unittest.mock import Mock

    manager = make_manager()
    manager._block_backing = Mock()
    manager._block_backing.can_acquire.return_value = True
    manager._block_backing.acquire.return_value = True
    manager._block_backing.recover_full.return_value = False
    manager._avail_physical_pages_cache = 0
    manager._get_cached_avail_physical_pages = lambda: 1 if manager._avail_physical_pages_cache is None else 0
    assert manager.can_alloc_exact([4])
    assert manager.alloc_exact([4]) == [4]
    assert manager.page_allocator.calls == [1]


@pytest.mark.parametrize('ids', [[], [1]])
def test_exact_claim_waits_without_holding_initialization_lock(ids):
    manager = make_manager()
    waiting, ready = Event(), Event()

    def wait_ready():
        waiting.set()
        assert ready.wait(3), 'test initialization was not released'

    manager.wait_ready = wait_ready
    manager._wait_post_init = wait_ready
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(manager.alloc_exact, ids)
        try:
            assert waiting.wait(1)
            assert not result.done() and not manager.page_allocator.calls
            acquired = manager._lock.acquire(timeout=1)
            try:
                assert acquired, 'exact allocation blocked the initialization thread'
            finally:
                if acquired:
                    manager._lock.release()
        finally:
            ready.set()
        assert result.result(timeout=1) == ids


def test_exact_claim_propagates_initialization_failure_before_mapping():
    manager = make_manager()
    failure = RuntimeError('null reservation failed')

    def wait_ready():
        raise failure

    manager.wait_ready = wait_ready
    with pytest.raises(RuntimeError) as caught:
        manager.alloc_exact([1])
    assert caught.value is failure
    assert not manager.page_allocator.calls
    assert not manager._operation_counters


def page_for(manager, page_id, free):
    page = Page(page_id, manager.page_size)
    page.free = list(free)
    manager.avail_pages[page_id] = page
    manager.num_avail_blocks += len(free)
    return page


@pytest.mark.parametrize('ids,error', [([1, 1], ValueError), ([-1], ValueError),
                                      ([32], ValueError), ([0], ValueError),
                                      ([True], TypeError), ([1.5], TypeError)])
def test_invalid_request_is_rejected_before_mapping(ids, error):
    manager = make_manager()
    with pytest.raises(error):
        manager.alloc_exact(ids)
    assert manager.page_allocator.calls == []
    assert not manager.avail_pages


def test_cross_page_claim_maps_both_pages_and_rolls_back_a_partial_miss():
    manager = make_manager()
    manager.block_mem_size = 6
    manager._cross_page = CrossPageLayout(6, 16, 32)
    manager.page_allocator.fail_page = 1
    assert manager.alloc_exact([2]) is None  # bytes 12..17
    assert manager.page_allocator.released == [0]
    assert not manager.avail_pages and not manager._cross_page.live
    manager.page_allocator.fail_page = None
    assert manager.alloc_exact([2]) == [2]
    assert not manager.can_alloc_exact([2])
    assert manager._cross_page.pins(0) == manager._cross_page.pins(1) == 1


def free_page_snapshot(pages):
    def snapshot(limit=None, neighbors=()):
        return list(dict.fromkeys([*pages[:limit], *(p for p in neighbors if p in pages)]))
    return snapshot


def test_cross_page_placement_skips_an_unusable_page_under_one_grant():
    manager = make_manager()
    layout = CrossPageLayout(3, 4, 12)
    manager.full_pages[0] = Page(0)
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([4, 5])
    assert layout.choose(manager, 1, 1) == [7]
    assert sum(map(len, layout.growth(manager, 1))) == 1
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([1, 2])
    assert layout.demand(manager, 3, 0) == 2
    assert layout.demand(manager, 3, 1) == 1


def test_cross_page_prefill_fits_on_one_partial_page():
    manager = make_manager()
    layout = CrossPageLayout(3, 16, 24)
    for pid, free in ((0, [1]), (1, [6]), (2, [11, 12, 13])):
        page_for(manager, pid, free)
    assert layout.choose(manager, 3, 0) == [11, 12, 13]
    assert layout.choose(manager, 3, 0, packed=True) == [1, 6, 11]


def test_cross_page_capacity_prices_adjacent_grants_together():
    manager = make_manager()
    layout = CrossPageLayout(5, 8, 20)
    manager.full_pages = dict.fromkeys([0, 1, 10, 11])
    layout.live.update([1, 17])
    free = [12, 2, 3, 4, 5, 6, 7, 8, 9]
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    assert sum(map(len, layout.growth(manager, 2))) >= 3
    assert len(layout.choose(manager, 3, 2)) == 3
    assert layout.demand(manager, 3, 0) == 2


def test_cross_page_spends_one_grant_even_with_more_headroom():
    manager = make_manager()
    layout = CrossPageLayout(3, 4, 13_336)
    manager.full_pages = dict.fromkeys([0, 1])
    layout.live.add(1)
    free = [5, 6, 3, 4, *range(7, 10_002), 2]
    limits = []

    def snapshot(limit=None, neighbors=()):
        limits.append(limit)
        return free_page_snapshot(free)(limit, neighbors)

    manager.page_allocator.allocatable_page_ids = snapshot
    assert sum(map(len, layout.growth(manager, 1))) == 2
    assert layout.choose(manager, 2, 7) == [3, 2]
    assert layout.demand(manager, 2, 0) == 1
    assert None not in limits and max(limits) <= 16
    free[:] = [4, 2]
    manager.page_allocator.reserved_pages = 1
    assert layout.choose(manager, 1, 1) == [3]
    assert layout.demand(manager, 1, 1) == 0


@pytest.mark.parametrize("stride", [3, 6])
def test_cross_page_fragmented_capacity_and_demand(stride):
    manager = make_manager()
    layout = CrossPageLayout(3, 4, 4_000)
    manager.full_pages = dict.fromkeys(range(0, 3_000, stride))
    free = [p for p in range(3_000) if p not in manager.full_pages]
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    assert layout.growth_capacity(manager, 200) == 300
    assert sum(map(len, layout.growth(manager, 200))) == 300
    manager.page_allocator.get_num_free_pages = lambda: len(free)
    assert layout.demand(manager, 300, 0) == 200


@pytest.mark.parametrize("gains,joins", [
    ([1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]),
    ([0, 1, 2, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0, 1]),
])
def test_fragmented_capacity_and_placement_match_all_page_subsets(gains, joins):
    pages = list(range(len(gains)))
    frontier = _PageFrontier(pages, gains, joins)

    def blocks(selected):
        return sum(gains[p] + (joins[p] if p - 1 in selected else 0) for p in selected)

    for budget in range(len(pages) + 1):
        expected = max(blocks(subset) for subset in combinations(pages, budget))
        assert frontier.placement(budget, None, count_only=True) == ([], expected)
        selected, score = frontier.placement(budget, None)
        assert len(set(selected)) == budget
        assert blocks(selected) == score == expected


def test_equal_page_counts_prefer_native_reserves_and_whole_blocks():
    manager = make_manager()
    manager.full_pages = dict.fromkeys([0])
    manager.page_allocator.reserved_pages = 2
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([3, 2, 1, 4])
    layout = CrossPageLayout(5, 8, 8)
    ids = layout.choose(manager, 3, 3)
    claimed = {p for bid in ids for p in block_pages(bid, 5, 8)} - {0}
    assert len(claimed) == 2 and len(claimed & {2, 3}) == 1
    assert layout.demand(manager, 3, 2) == 0

    manager.full_pages = dict.fromkeys([0, 1, 3])
    manager.page_allocator.reserved_pages = 0
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([7, 4, 2, 5, 6, 8])
    layout = CrossPageLayout(3, 4, 12)
    layout.live.add(1)
    assert layout.choose(manager, 1, 1) == [3]


def test_mixed_reserves_remain_preferred_when_the_native_prefix_is_short():
    manager = make_manager()
    manager.full_pages = dict.fromkeys([0])
    manager.page_allocator.reserved_pages = 2
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([1, 4, 2, 3])
    layout = CrossPageLayout(5, 8, 8)
    ids = layout.choose(manager, 5, 3)
    assert len(set(ids)) == 5
    assert {p for bid in ids for p in block_pages(bid, 5, 8)} - {0} == {1, 3, 4}


@pytest.mark.parametrize("budget", [2, 3, 4])
def test_use_idle_reserve_even_if_the_first_fresh_page_needs_two_reserves(budget):
    manager = make_manager()
    manager.full_pages = dict.fromkeys([0, 2])
    manager.page_allocator.reserved_pages = 2
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([4, 5, 3, 1])
    layout = CrossPageLayout(3, 4, 8)
    assert set(layout.choose(manager, 3, budget)) == {7, 1, 2}


def test_choose_two_matching_reserves_without_trimming():
    manager = make_manager()
    manager.full_pages = {0: None}
    manager.page_allocator.reserved_pages = 3
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([4, 7, 5, 2, 6, 3, 1])
    layout = CrossPageLayout(3, 4, 10)
    ids = layout.choose(manager, 4, 4)
    claimed = {p for bid in ids for p in block_pages(bid, 3, 4)} - {0}
    assert len(ids) == 4 and len(claimed) == 3 and len(claimed - {4, 7, 5}) == 1


def test_mixed_page_path_matches_feasible_reserve_subsets():
    layout = CrossPageLayout(3, 4, 12)
    held = {0}
    pages = [4, 7, 5, 8, 2, 6, 3, 1]
    reserved = pages[:4]
    manager = make_manager()
    manager.full_pages = dict.fromkeys(held)
    manager.page_allocator.reserved_pages = len(reserved)
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(pages)

    def gain(group):
        return sum(set(block_pages(i, 3, 4)) <= held.union(group) for i in range(1, 12))

    for budget in range(4, 9):
        groups = [s for k in range(1, budget + 1) for s in combinations(pages, k)]
        for need in range(1, 13):
            feasible = [s for s in groups if gain(s) >= need]
            ids = layout.choose(manager, need, budget)
            if not feasible:
                assert ids is None
                continue
            assert ids is not None and len(set(ids)) == need
            claimed = {p for bid in ids for p in block_pages(bid, 3, 4)} - held
            assert len(claimed) <= budget
            minimum = min(map(len, feasible))
            optimum = min(len(set(s) - set(reserved)) for s in feasible if len(s) == minimum)
            assert len(claimed - set(reserved)) <= optimum


def test_large_optional_reserve_search_keeps_the_feasible_grant():
    manager = make_manager()
    held = set(range(0, 6000, 510))
    reserved = [5 + 255 * i + i // 2 for i in range(10)]
    free = reserved + [p for p in range(6000) if p not in held and p not in reserved]
    manager.full_pages = dict.fromkeys(held)
    manager.page_allocator.reserved_pages = len(reserved)
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    layout = CrossPageLayout(255, 256, 6000 * 256 // 255)
    ids = layout.choose(manager, 300, 300)
    assert len(set(ids)) == 300
    assert len({p for i in ids for p in block_pages(i, 255, 256)} - held) <= 300
    ids = layout.choose(manager, 300, 302)
    claimed = {p for i in ids for p in block_pages(i, 255, 256)} - held
    assert len(set(ids)) == 300 and len(claimed) <= 302
    assert len(claimed - set(reserved)) <= 292


def test_optimal_one_page_request_uses_only_the_native_head():
    manager = make_manager()
    manager.full_pages = dict.fromkeys([0, 1, 3])
    layout = CrossPageLayout(3, 4, 12)
    layout.live.add(1)
    calls = []
    def fetch(limit=None, neighbors=()):
        calls.append((limit, len(neighbors)))
        return free_page_snapshot([2, 4, 5, 6, 7, 8])(limit, neighbors)
    manager.page_allocator.allocatable_page_ids = fetch
    assert layout.choose(manager, 2, 1) == [3, 2]
    assert calls == [(1, 0)]


def test_contiguous_growth_never_fetches_the_whole_pool(monkeypatch):
    manager = make_manager()
    manager.full_pages = {0: None}
    layout = CrossPageLayout(3, 4, 40_000)
    reads = []

    def fetch(limit=None, neighbors=()):
        assert limit == 5 and not neighbors
        reads.append(limit)
        return list(range(1, 6))

    manager.page_allocator.allocatable_page_ids = fetch
    monkeypatch.setattr(cross_page, "_plan_pages", lambda *args: pytest.fail("unneeded search"))
    assert layout.choose(manager, 7, 30_000) is not None
    assert layout.growth_capacity(manager, 5) == 7
    assert reads == [5, 5]


def test_rotated_prefix_at_byte_bound_avoids_full_search(monkeypatch):
    manager = make_manager()
    layout = CrossPageLayout(3, 4, 40_000)
    free = [*range(3, 30_000), 0, 1, 2]
    reads = []

    def fetch(limit=None, neighbors=()):
        assert limit == 15_000 and not neighbors
        reads.append(limit)
        return free[:limit]

    manager.page_allocator.allocatable_page_ids = fetch
    manager.page_allocator.get_num_free_pages = lambda: len(free)
    monkeypatch.setattr(cross_page, "_plan_pages", lambda *args: pytest.fail("unneeded search"))
    assert layout.growth_capacity(manager, 15_000) == 20_000
    assert layout.demand(manager, 20_000, 0) == 15_000
    assert sorted(layout.choose(manager, 20_000, len(free))) == list(range(4, 20_004))
    assert reads == [15_000] * 3


def test_two_idle_pages_beat_a_single_fresh_page():
    manager = make_manager()
    manager.full_pages = {0: None}
    manager.page_allocator.reserved_pages = 2
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([3, 6, 2, 1])
    layout = CrossPageLayout(3, 4, 12)
    assert layout.choose(manager, 2, 4) == [4, 8]


def test_reversed_rotated_free_list_fits_the_grant():
    manager = make_manager()
    manager.full_pages = dict.fromkeys(range(0, 240, 3))
    free = [i for i in reversed(range(240)) if i not in manager.full_pages]
    free.append(free.pop(0))
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    layout = CrossPageLayout(3, 4, 320)
    ids = layout.choose(manager, 24, 16)
    assert len(set(ids)) == 24
    claimed = {p for bid in ids for p in block_pages(bid, 3, 4)} - manager.full_pages.keys()
    assert len(claimed) == 16 and claimed <= set(free)


def test_required_tail_page_can_join_sixteen_other_grants():
    manager = make_manager()
    manager.full_pages = dict.fromkeys([*range(0, 240, 3), 1])
    free = [i for i in reversed(range(240)) if i not in manager.full_pages]
    free.append(free.pop(0))
    free.remove(2)
    free.append(2)
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    layout = CrossPageLayout(3, 4, 320)
    layout.live.add(1)
    ids = layout.choose(manager, 26, 17)
    claimed = {p for bid in ids for p in block_pages(bid, 3, 4)} - manager.full_pages.keys()
    assert 2 in claimed and len(claimed) == 17 and len(set(ids)) == 26


def test_tied_placement_recovers_all_blocks_with_nine_grants():
    manager = make_manager()
    manager.full_pages = dict.fromkeys(range(0, 240, 6))
    free = [p for p in reversed(range(240)) if p not in manager.full_pages]
    free = free[3:] + free[:3]
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    layout = CrossPageLayout(9, 16, 240 * 16 // 9)
    ids = layout.choose(manager, 18, 9)
    claimed = {p for bid in ids for p in block_pages(bid, 9, 16)} - manager.full_pages.keys()
    assert len(claimed) == 9 and len(set(ids)) == 18


def test_tied_pairs_use_the_native_head_and_cache_exact_counts(monkeypatch):
    pages = list(range(80))
    layout = _PageFrontier(pages, [1] * len(pages), [0, 1] * 40)
    assert layout.placement(2, None, count_only=True) == ([], 3)
    assert layout._counts == [0, 1, 3]
    assert layout.placement(2, None) == ([0, 1], 3)
    assert layout.placement(4, None) == ([0, 1, 2, 3], 6)
    caps = set()
    for pages_used in range(6, 55, 2):
        assert layout.placement(pages_used, None, count_only=True)[1] == pages_used * 3 // 2
        caps.add(len(layout._counts))
    assert len(caps) <= 5
    monkeypatch.setattr(cross_page, "_plan_pages", lambda *args: pytest.fail("repeated capacity search"))
    assert layout.placement(2, None, count_only=True) == ([], 3)
    assert layout.placement(54, 82) == ([], 81)


def test_fragmented_demand_uses_one_snapshot_and_one_native_call(monkeypatch):
    manager = make_manager()
    manager.full_pages = dict.fromkeys(range(0, 1200, 6))
    free = [p for p in range(1200) if p not in manager.full_pages]
    manager.page_allocator.allocatable_page_ids = free_page_snapshot(free)
    manager.page_allocator.get_num_free_pages = lambda: len(free)
    geometry = (425, 2048, 1200 * 2048 // 425)
    need = CrossPageLayout(*geometry).growth_capacity(manager, 600)
    plan = cross_page._plan_pages
    probes = []

    def track(gains, joins, order, budget, target, count_only, reserved):
        probes.append((budget, target))
        return plan(gains, joins, order, budget, target, count_only, reserved)

    monkeypatch.setattr(cross_page, "_plan_pages", track)
    snapshots = []

    def snapshot():
        snapshots.append(1)
        return free, 0

    manager.page_allocator.allocatable_page_snapshot = snapshot
    assert CrossPageLayout(*geometry).demand(manager, need, 0) == 600
    assert snapshots == [1]
    assert probes == [(len(free), need)]


def test_greedy_success_cannot_cap_the_next_request():
    # 425 KiB blocks on 2 MiB pages. With 0, 5 and 8 held, a greedy
    # placement uses pages 1 and 2. Only pages 6 and 7 unlock eleven.
    manager = make_manager()
    manager.full_pages = dict.fromkeys([0, 5, 8])
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([1, 2, 3, 4, 6, 7])
    layout = CrossPageLayout(425, 2048, 9 * 2048 // 425)
    assert len(layout.choose(manager, 10, 2)) == 10
    assert layout.growth_capacity(manager, 2) == 11
    assert sorted(layout.choose(manager, 11, 2)) == list(range(28, 39))
    assert layout.demand(manager, 11, 0) == 2
    assert layout.choose(manager, 12, 2) is None


def test_cross_page_reserve_and_whole_slot_are_used_first():
    manager = make_manager()
    layout = CrossPageLayout(3, 4, 12)
    manager.full_pages = dict.fromkeys([0, 1])
    layout.live.add(1)
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([5, 2])
    manager.page_allocator.reserved_pages = 1
    assert layout.choose(manager, 1, 2) == [7]
    assert layout.demand(manager, 1, 1) == 0
    manager.page_allocator.allocatable_page_ids = free_page_snapshot([2])
    manager.page_allocator.reserved_pages = 0
    assert layout.choose(manager, 1, 1) == [3]


def test_claim_preserves_requested_order_and_other_allocations():
    manager = make_manager()
    original = page_for(manager, 0, [2, 3])  # 0 reserved null, 1 live.
    assert manager.alloc_exact([7, 2, 5]) == [7, 2, 5]
    assert original.free == [3]
    assert manager.avail_pages[1].free == [4, 6]
    assert manager.num_avail_blocks == 3
    assert manager.page_allocator.calls == [1]
    assert manager._operation_counters['allocated_blocks_total'] == 3


def test_existing_conflict_preflights_the_whole_batch():
    manager = make_manager()
    original = page_for(manager, 0, [2, 3])
    assert manager.alloc_exact([7, 1]) is None
    assert manager.page_allocator.calls == []
    assert original.free == [2, 3]


def test_exact_capacity_query_does_not_claim_or_apply_resize():
    manager = make_manager()
    original = page_for(manager, 0, [2, 3])
    manager.page_allocator.resize_target = 64
    manager.resize = lambda _: pytest.fail('capacity query applied a resize')
    assert manager.can_alloc_exact([2, 4])
    assert not manager.can_alloc_exact([1])
    manager._priority_retired_ids = {1}
    assert not manager.can_alloc_exact([2, 4])
    manager._priority_retired_ids.clear()
    manager._get_cached_avail_physical_pages = lambda: 0
    assert not manager.can_alloc_exact([2, 4])
    assert manager.can_alloc_exact([2])
    assert manager.can_alloc_exact([])
    assert not manager.page_allocator.calls
    assert original.free == [2, 3]
    assert manager.reserved_blocks == []
    assert not manager._operation_counters
    assert not hasattr(manager, '_step_alloc_blocks')


@pytest.mark.parametrize('failure', [None, RuntimeError('capacity unavailable')])
def test_later_page_miss_unwinds_only_new_pages(failure):
    manager = make_manager()
    original = page_for(manager, 0, [2, 3])
    manager.reserved_blocks = [1]
    manager.page_allocator.fail_page = 2
    manager.page_allocator.failure = failure
    for _ in range(3):
        assert manager.alloc_exact([2, 4, 8, 1]) is None
        assert original.free == [2, 3]
        assert manager.reserved_blocks == [1]
        assert set(manager.avail_pages) == {0}
        assert manager.num_avail_blocks == 2
    assert manager.page_allocator.released == [1, 1, 1]
    manager.page_allocator.fail_page = None
    assert manager.alloc_exact([2, 4, 8, 1]) == [2, 4, 8, 1]
    assert manager.reserved_blocks == []


def test_fatal_map_failure_is_not_a_retry_or_a_release():
    manager = make_manager()
    manager.page_allocator.fail_page = 2
    manager.page_allocator.failure = UnsafeMapping('mapping outcome unknown')
    with pytest.raises(UnsafeMapping):
        manager.alloc_exact([4, 8])
    assert manager.page_allocator.released == []
    assert manager.failures == [manager.page_allocator.failure]
    assert manager.avail_pages[1].free == [4, 5, 6, 7]


def test_claiming_an_existing_reservation_does_not_allocate_again():
    manager = make_manager()
    page = page_for(manager, 0, [3])
    manager.reserved_blocks = [1, 2]
    assert manager.alloc_exact([2, 1]) == [2, 1]
    assert page.free == [3]
    assert manager.num_avail_blocks == 1
    assert manager.reserved_blocks == []
    assert manager.page_allocator.calls == []


def test_live_reuse_removes_only_its_own_retirement():
    manager = make_manager()
    page_for(manager, 1, [4, 5, 6, 7])
    manager._retired_pages = [(1, [1, 2]), (2, [3])]
    assert manager.alloc_exact([4]) == [4]
    assert manager._retired_pages == [(1, [2]), (2, [3])]


def test_capacity_limit_blocks_even_a_physically_available_exact_page():
    manager = make_manager()
    page_for(manager, 0, [2, 3])
    manager.page_allocator.get_num_free_pages = lambda: 0
    assert not manager.can_alloc_exact([4])
    assert manager.alloc_exact([4]) is None
    assert manager.page_allocator.calls == []
    assert manager.can_alloc_exact([2])
    assert manager.alloc_exact([2]) == [2]


def test_exact_capacity_uses_requested_page_geometry():
    manager = make_manager()
    manager.block_mem_size = 7
    manager.page_allocator.get_num_free_pages = lambda: 1
    manager._get_cached_avail_physical_pages = lambda: 1
    # Ordinary allocation sees one block on page 1. Exact page 3 has two.
    manager.available_size = lambda: 1
    assert manager.can_alloc_exact([7, 8])
    assert manager.alloc_exact([7, 8]) == [7, 8]
    assert manager.page_allocator.calls == [3]


def test_exact_capacity_propagates_native_health_failure():
    manager = make_manager()
    failure = UnsafeMapping('background mapping failed')
    seen = []

    def fail():
        raise failure

    manager.page_allocator.get_num_free_pages = fail
    manager._record_native_fatal = lambda operation, exc: seen.append((operation, exc))
    with pytest.raises(UnsafeMapping):
        manager.can_alloc_exact([4])
    assert seen == [('alloc_exact', failure)]
    assert not manager.page_allocator.calls


def test_empty_request_does_not_map_or_resize():
    manager = make_manager()
    manager.resize = lambda size: pytest.fail('unexpected resize')
    manager.page_allocator.resize_target = 16
    assert manager.alloc_exact(iter([])) == []
    assert manager.page_allocator.calls == []


def test_zero_resize_target_is_applied_before_an_exact_claim():
    manager = make_manager()
    page = page_for(manager, 0, [2, 3])
    applied = []

    def resize(size):
        applied.append(size)
        manager.in_shrink = True
        manager._retired_pages = [(1, [0])]

    manager.resize = resize
    manager._runtime_control = SimpleNamespace(apply=lambda: resize(0))
    assert manager.alloc_exact([2]) is None
    assert applied == [0]
    assert page.free == [2, 3]
    assert manager.page_allocator.calls == []


@pytest.mark.parametrize('ids', [[4], [8], [2, 4], [2, 8]])
def test_pending_shrink_rejects_retired_or_unmapped_ids_atomically(ids):
    manager = make_manager()
    active = page_for(manager, 0, [2, 3])
    retired = page_for(manager, 1, [4, 5, 6, 7])
    manager._retired_pages = [(9, [1])]
    manager.in_shrink = True
    # Eligible free blocks elsewhere cannot satisfy a claim for these IDs.
    manager.available_size = lambda: 2
    assert manager.alloc_exact(ids) is None
    assert active.free == [2, 3]
    assert retired.free == [4, 5, 6, 7]
    assert manager._retired_pages == [(9, [1])]
    assert manager.page_allocator.calls == []


def test_pending_shrink_can_claim_a_nonretiring_resident_page():
    manager = make_manager()
    page_for(manager, 0, [2, 3])
    retired = page_for(manager, 1, [4, 5, 6, 7])
    manager._retired_pages = [(9, [1])]
    manager.in_shrink = True
    assert manager.alloc_exact([2]) == [2]
    assert retired.free == [4, 5, 6, 7]
    assert manager._retired_pages == [(9, [1])]


@pytest.mark.parametrize('protected', ['promised', 'retained'])
def test_priority_retirement_rejects_exact_claim_before_any_mutation(protected):
    manager = make_manager()
    first = page_for(manager, 0, [2, 3])
    retired = page_for(manager, 1, [4, 5, 6, 7])
    manager._retired_pages = [(9, [1])]
    manager._priority_retired_ids = {1} if protected == 'promised' else set()
    manager._priority_retained_ids = {1} if protected == 'retained' else set()
    assert not manager.in_shrink
    assert manager.alloc_exact([2, 4, 8]) is None
    assert not manager.page_allocator.calls
    assert first.free == [2, 3]
    assert retired.free == [4, 5, 6, 7]
    assert manager._retired_pages == [(9, [1])]
    assert manager._priority_retired_ids == ({1} if protected == 'promised' else set())
    manager._priority_retired_ids.clear()
    manager._priority_retained_ids.clear()
    assert manager.alloc_exact([4]) == [4]
    assert not manager._retired_pages
    assert manager.page_allocator.calls == []


def test_sparse_ids_require_physical_pages_not_just_free_blocks():
    manager = make_manager()
    manager.available_size = lambda: 4
    manager._get_cached_avail_physical_pages = lambda: 1
    assert manager.alloc_exact([4, 8, 12, 16]) is None
    assert manager.page_allocator.calls == []
    assert not manager.avail_pages


def test_exact_claim_counts_only_pages_that_are_not_already_resident():
    manager = make_manager()
    page_for(manager, 0, [2, 3])
    manager._get_cached_avail_physical_pages = lambda: 1
    assert manager.alloc_exact([2, 4, 5, 6, 7]) == [2, 4, 5, 6, 7]
    assert manager.page_allocator.calls == [1]


def test_exact_claim_can_use_preallocated_physical_backing():
    manager = make_manager()
    manager._get_cached_avail_physical_pages = lambda: 0
    manager.page_allocator.reserved_pages = 1
    assert manager.alloc_exact([4]) == [4]
    assert manager.page_allocator.calls == [1]


def test_exact_claim_rejects_logical_id_tail_before_mapping():
    manager = make_manager()
    manager.max_block_id = 6
    with pytest.raises(ValueError, match='logical ID bound'):
        manager.alloc_exact([4, 6])
    assert manager.page_allocator.calls == []
    assert manager.alloc_exact([4]) == [4]
    assert manager.avail_pages[1].free == [5]


def test_unrequested_reservations_cannot_pay_for_fresh_exact_ids():
    manager = make_manager()
    manager.logical_num_blocks = 4
    manager._logical_allocated_blocks = 4
    manager.reserved_blocks = [1, 2]
    page_for(manager, 0, [3])
    assert manager.alloc_exact([3]) is None
    assert manager.page_allocator.calls == []
    assert manager.alloc_exact([1, 2]) == [1, 2]
    assert manager._logical_allocated_blocks == 4
    assert manager._step_alloc_blocks == 0


def test_exact_claim_accounts_only_fresh_blocks_in_logical_and_step_limits():
    manager = make_manager()
    manager.logical_num_blocks = 6
    manager._logical_allocated_blocks = 2
    manager.reserved_blocks = [1]
    page_for(manager, 0, [2, 3])
    assert manager.alloc_exact([1, 2, 4]) == [1, 2, 4]
    assert manager._logical_allocated_blocks == 4
    assert manager._step_alloc_blocks == 2


def test_returned_exact_claims_only_cancel_this_rounds_fresh_ids():
    manager = make_manager()
    manager._wait_post_init = lambda: None
    manager._free = lambda indices, **kwargs: (len(indices), False)
    page_for(manager, 0, [1, 2, 3])
    assert manager.alloc_exact([1]) == [1]
    manager.take_step_alloc_blocks(track_exact=True)
    assert manager.alloc_exact([2, 3]) == [2, 3]
    manager.free([1, 2])
    assert manager.take_step_alloc_blocks() == 1
