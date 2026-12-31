# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""SGLang 1.0.0 native page allocation over elastic backing.

The fake native allocator follows SGLang 1.0.0's PagedTokenToKVPoolAllocator:
allocations take the head of ``free_pages``, ``need_sort`` stages freed pages
until a merge sorts them back, and every free returns through
``_release_page_ids``. It returns page IDs instead of token indices.
"""

import importlib.metadata
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path
from typing import Any, List, Optional

import pytest

from kvcached.integration.sglang.native import allocator as native_allocator
from kvcached.integration.sglang.patches import (
    _sglang_batch_allocation_zone,
    _sglang_return_journaled_blocks,
)
from kvcached.utils import KVCachePoolExhausted

PAGE = 4


class Pages(list):
    """Enough of a 1-D int64 tensor for the allocator."""

    reads = 0  # tolist() calls, each a host sync on a real GPU tensor

    def __getitem__(self, item: Any) -> Any:
        value = super().__getitem__(item)
        return Pages(value) if isinstance(item, slice) else value

    def tolist(self) -> List[int]:
        Pages.reads += 1
        return list(self)

    def numel(self) -> int:
        return len(self)

    def new_empty(self, size: int) -> "Pages":
        assert size == 0
        return Pages()


def _new_pages(seq_lens: List[int], prefix_lens: Optional[List[int]] = None,
               decode: bool = False) -> int:
    if decode:
        return sum((length - 1) % PAGE == 0 for length in seq_lens)
    assert prefix_lens is not None
    return sum(-(-end // PAGE) - -(-start // PAGE) for start, end in zip(prefix_lens, seq_lens))


@pytest.fixture(autouse=True)
def sglang_utils(monkeypatch):
    utils: Any = types.ModuleType("sglang.srt.mem_cache.utils")
    utils.get_num_new_pages = lambda seq_lens, page_size, prefix_lens=None, decode=False: (
        _new_pages(seq_lens, prefix_lens, decode))
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.utils", utils)
    monkeypatch.setattr(native_allocator, "_page_ids_tensor", lambda ids, device: Pages(ids))
    Pages.reads = 0


class NativePaged:
    free_pages: Pages
    staged: List[int]

    def __init__(self, size, page_size, dtype, device, kvcache, need_sort):
        self.size = size
        self.page_size = page_size
        self.device = device
        self.num_pages = size // page_size
        self.need_sort = need_sort
        self.evictions: List[int] = []
        self.clear()

    def available_size(self):
        return (len(self.free_pages) + len(self.staged)) * self.page_size

    def merge_and_sort_free(self):
        if self.staged:
            self.free_pages = Pages(sorted([*self.free_pages, *self.staged]))
            self.staged = []

    def _take(self, count):
        taken, self.free_pages = self.free_pages[:count], self.free_pages[count:]
        return list(taken)

    def alloc(self, need_size):
        count = need_size // self.page_size
        if count > len(self.free_pages):
            self.merge_and_sort_free()
        if count > len(self.free_pages):
            return None
        return self._take(count)

    def alloc_extend(self, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu,
                     last_loc, extend_num_tokens, num_new_pages=None):
        bound = extend_num_tokens // self.page_size + len(prefix_lens) + 1
        if bound > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages is None:
            num_new_pages = _new_pages(seq_lens_cpu, prefix_lens_cpu)
        if num_new_pages > len(self.free_pages):
            return None
        return self._take(num_new_pages)

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
        if len(seq_lens) > len(self.free_pages):
            self.merge_and_sort_free()
        count = _new_pages(seq_lens_cpu, decode=True)
        if count > len(self.free_pages):
            return None
        return self._take(count)

    def evict_to_free_tokens(self, tree_cache, num_tokens):
        self.evictions.append(num_tokens)

    def check_decode_capacity(self, *, num_tokens, tree_cache, requests=None, spec_algorithm=None):
        self.evict_to_free_tokens(tree_cache, num_tokens)
        return self.available_size() >= num_tokens

    def free_page_ids(self, page_ids):
        self._release_page_ids(Pages(page_ids))

    def _release_page_ids(self, *page_ids):
        released = [page for ids in page_ids for page in ids]
        if self.need_sort:
            self.staged.extend(released)
        else:
            self.free_pages = Pages([*released, *self.free_pages])

    def clear(self):
        self.free_pages = Pages(range(1, self.num_pages + 1))
        self.staged = []


class Manager:
    """Block IDs are native page IDs; ``budget`` is the physical headroom."""

    def __init__(self, budget, num_pages):
        self.budget = budget
        self.num_pages = num_pages
        self.live: set = set()
        self.clears = 0

    def alloc(self, count):
        if count > self.available_size():
            return None
        ids = [page for page in range(1, self.num_pages + 1) if page not in self.live][:count]
        self.live.update(ids)
        return ids

    def free(self, ids):
        assert set(ids) <= self.live, "page freed without backing"
        self.live.difference_update(ids)

    def available_size(self):
        return min(self.budget, self.num_pages) - len(self.live)

    def clear(self):
        self.live.clear()
        self.clears += 1



class Pool:
    allocation_label = None

    def __init__(self, size, budget):
        self.size = size
        self.kvcached_allocator = Manager(budget, size // PAGE)


class Fallback:
    def __init__(self, *args):
        self.args = args


def make(budget=100, size=16 * PAGE, need_sort=False, eligible=True,
         mixin=native_allocator.NativeBackedPagedAllocatorMixin, paged=NativePaged):
    cls = native_allocator.build_native_paged_allocator_cls(
        paged, lambda: Fallback, lambda size, kvcache: eligible, mixin)
    pool = Pool(size, budget)
    return cls(size, page_size=PAGE, dtype=None, device="cuda", kvcache=pool,
               need_sort=need_sort), pool.kvcached_allocator


def extend(allocator, prefix_lens, seq_lens):
    extend_tokens = sum(end - start for start, end in zip(prefix_lens, seq_lens))
    return allocator.alloc_extend(prefix_lens, prefix_lens, seq_lens, seq_lens,
                                  None, extend_tokens)


def test_native_free_list_starts_empty_and_grows_by_mapped_pages():
    allocator, manager = make()
    assert list(allocator.free_pages) == []
    assert manager.live == set()

    assert extend(allocator, [0, 0], [5, 3]) == [1, 2, 3]
    # kvcached supplies exactly the shortfall.
    assert manager.live == {1, 2, 3}
    assert list(allocator.free_pages) == []
    assert Pages.reads == 0


def test_freed_pages_go_back_to_kvcached():
    allocator, manager = make()
    assert allocator.alloc(4 * PAGE) == [1, 2, 3, 4]
    allocator.free_page_ids([2, 1])
    assert list(allocator.free_pages) == []
    assert manager.live == {3, 4}
    # kvcached chooses the IDs SGLang reuses.
    assert allocator.alloc(2 * PAGE) == [1, 2]
    assert manager.live == {1, 2, 3, 4}


def test_sorted_pool_keeps_the_elastic_allocator():
    # PD stages freed pages behind a reuse guard this slice does not keep.
    allocator, _ = make(need_sort=True)
    assert isinstance(allocator, Fallback)
    assert allocator.args[-1] is True


def test_supply_miss_leaves_the_native_free_list_untouched():
    allocator, manager = make(budget=2)
    assert extend(allocator, [0], [3 * PAGE]) is None
    assert list(allocator.free_pages) == []
    assert manager.live == set()

    with _sglang_batch_allocation_zone():
        with pytest.raises(KVCachePoolExhausted):
            extend(allocator, [0], [3 * PAGE])
    assert manager.live == set()


def test_available_size_counts_native_free_pages_and_supply():
    allocator, _ = make(budget=3)
    assert allocator.available_size() == 3 * PAGE
    allocator.alloc(PAGE)
    assert allocator.available_size() == 2 * PAGE
    allocator, _ = make(budget=100)
    assert allocator.available_size() == 16 * PAGE


@pytest.mark.parametrize("triton,debug", [(True, False), (False, False), (True, True)])
def test_native_fused_decode_writes_only_after_supply(triton, debug):
    writes = []

    class FusedPaged(NativePaged):
        def __init__(self, *args):
            super().__init__(*args)
            self.use_triton_kernels = triton
            self.debug_mode = debug
            self.supports_fused_decode_write = False

        def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc, req_to_token_write=None):
            writes.append(req_to_token_write)
            return super().alloc_decode(seq_lens, seq_lens_cpu, last_loc)

    allocator, manager = make(budget=0, paged=FusedPaged)
    assert allocator.supports_fused_decode_write == (triton and not debug)
    lens = [PAGE + 1, 3]
    write = (object(), object()) if allocator.supports_fused_decode_write else None
    assert allocator.alloc_decode(lens, lens, None, req_to_token_write=write) is None
    assert not writes
    manager.budget = 1
    assert allocator.alloc_decode(lens, lens, None, req_to_token_write=write) == [1]
    assert writes == [write]


def test_decode_gate_supplies_the_pages_decode_takes():
    allocator, manager = make(budget=6)
    extend(allocator, [0, 0, 0, 0], [PAGE] * 4)
    assert manager.live == {1, 2, 3, 4}

    assert allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert manager.live == {1, 2, 3, 4, 5, 6}
    lens = [PAGE + 1] * 2
    assert allocator.alloc_decode(lens, lens, None) == [5, 6]


@pytest.fixture
def demand_round():
    from kvcached.integration.sglang import patches

    patches._SGLANG_DEMAND.open = True
    patches._SGLANG_DEMAND.need = None
    yield patches._SGLANG_DEMAND
    patches._SGLANG_DEMAND.open = False
    patches._SGLANG_DEMAND.need = None


def test_decode_gate_fails_when_supply_misses(demand_round):
    allocator, manager = make(budget=1)
    assert not allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert manager.live == set()
    assert demand_round.need == 2


def test_decode_gate_remembers_the_companion_placement_that_missed(monkeypatch, demand_round):
    from kvcached.integration.sglang.native.companion import LeaseCompanion

    allocator, manager = make()
    companion = object.__new__(LeaseCompanion)
    companion._decode_attempt = None
    companion.failed_decode = ()

    def alloc(count):
        # The manager picked IDs 1 and 2; the companion could not back them.
        if companion._decode_attempt is not None:
            companion._decode_attempt = (1, 2)
        return None

    monkeypatch.setattr(manager, "alloc", alloc)
    monkeypatch.setattr(manager, "_block_backing", companion, raising=False)
    assert not allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    # post_demand prices this placement, not only the page count.
    assert companion.failed_decode == (1, 2)
    assert companion._decode_attempt is None


def test_decode_gate_fails_when_the_budget_overstates_supply(monkeypatch, demand_round):
    # A budget round can count pages the manager no longer has: the native
    # gate passes and the supply itself misses.
    allocator, manager = make(budget=1)
    monkeypatch.setattr(native_allocator, "_sglang_budget_available", lambda manager: 100)
    assert not allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert manager.live == set()
    assert demand_round.need == 2


def test_decode_gate_empties_the_list_when_a_peer_misses(monkeypatch):
    # This rank supplied its pages; a TP peer could not. Keeping them would
    # leave this rank's available_size() above its peer's.
    allocator, manager = make(budget=6)
    monkeypatch.setattr(native_allocator, "_sglang_group_capacity_miss", lambda local: True)
    assert not allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert list(allocator.free_pages) == []
    assert manager.live == set()
    assert allocator.available_size() == 6 * PAGE


def test_decode_gate_keeps_the_supply_when_every_rank_fits(monkeypatch):
    allocator, manager = make(budget=6)
    monkeypatch.setattr(native_allocator, "_sglang_group_capacity_miss", lambda local: local)
    assert allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert manager.live == {1, 2}
    assert Pages.reads == 0


def test_batch_rollback_returns_what_the_native_kernels_took():
    """A TP peer's miss rolls back a batch this rank allocated. The native
    kernels took pages from the list, including ones a decode gate had left
    there, and kvcached must get all of them back."""
    allocator, manager = make()
    assert allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert manager.live == {1, 2}

    with _sglang_batch_allocation_zone() as journal:
        assert sorted(extend(allocator, [0], [4 * PAGE])) == [1, 2, 3, 4]
        assert sorted(extend(allocator, [0], [PAGE])) == [5]
    assert Pages.reads == 0
    # The manager asserts no page is freed twice.
    _sglang_return_journaled_blocks(journal)
    assert manager.live == set()
    assert list(allocator.free_pages) == []


def test_completed_prefill_drops_rollback_state_before_decode():
    allocator, manager = make()
    assert allocator.check_decode_capacity(num_tokens=PAGE, tree_cache=None)
    snapshot = weakref.ref(allocator.free_pages)
    with _sglang_batch_allocation_zone():
        assert sorted(extend(allocator, [0], [2 * PAGE])) == [1, 2]

    assert snapshot() is None
    assert allocator.check_decode_capacity(num_tokens=PAGE, tree_cache=None)
    assert manager.live == {1, 2, 3}


def test_local_miss_rollback_empties_the_list():
    allocator, manager = make(budget=3)
    assert allocator.check_decode_capacity(num_tokens=PAGE, tree_cache=None)
    with _sglang_batch_allocation_zone() as journal:
        with pytest.raises(KVCachePoolExhausted):
            extend(allocator, [0], [4 * PAGE])
        _sglang_return_journaled_blocks(journal)
    assert manager.live == set()
    assert list(allocator.free_pages) == []


def test_clear_returns_every_page():
    allocator, manager = make()
    extend(allocator, [0], [2 * PAGE])
    allocator.clear()
    assert manager.clears == 1
    assert manager.live == set()
    assert list(allocator.free_pages) == []
    assert extend(allocator, [0], [PAGE]) == [1]


def test_ineligible_pool_keeps_the_elastic_allocator():
    allocator, _ = make(eligible=False)
    assert isinstance(allocator, Fallback)
    assert allocator.args[0] == 16 * PAGE


class MHA:
    allocation_label = None
    kvcached_allocator = object()
    size = 64


class MLA(MHA):
    use_dsa = False


class Subclass(MHA):
    pass


class HybridLinear:
    """The pool SGLang builds for hybrid linear-attention models."""

    size = 64

    def __init__(self, full_kv_pool: Any) -> None:
        self.full_kv_pool = full_kv_pool

    @property
    def kvcached_allocator(self) -> Any:
        return self.full_kv_pool.kvcached_allocator


class QSA(HybridLinear):
    pass


def _pool(cls: type, **attrs: Any) -> Any:
    pool = cls()
    for name, value in attrs.items():
        setattr(pool, name, value)
    return pool


@pytest.mark.parametrize("kvcache,size,expected", [
    (MHA(), 64, True),
    (MLA(), 64, True),
    (HybridLinear(MHA()), 64, True),
    (HybridLinear(MLA()), 64, True),
    (MHA(), 128, False),  # HiSparse and DCP widen the logical size.
    (Subclass(), 64, False),  # Specialized pools.
    (_pool(MLA, use_dsa=True), 64, False),
    (QSA(MHA()), 64, False),
    (HybridLinear(Subclass()), 64, False),
    (HybridLinear(_pool(MHA, size=32)), 64, False),
])
def test_eligibility(kvcache, size, expected):
    assert native_allocator.native_backing_eligible(
        size, kvcache, (MHA, MLA), HybridLinear) is expected


def _qsa(full: Any) -> Any:
    pool = QSA(full)
    pool._kvcached_qsa_index = object()  # type: ignore[attr-defined]
    return pool


@pytest.mark.parametrize("kvcache,expected", [
    (_qsa(_pool(Subclass, _kvcached_qsa_full_pool=True)), True),
    (_qsa(Subclass()), False),  # Not kvcached's QSA full pool.
    (_qsa(_pool(Subclass, _kvcached_qsa_full_pool=True, kvcached_allocator=None)), False),
])
def test_qsa_full_pool_eligibility(kvcache, expected):
    assert native_allocator.native_backing_eligible(
        64, kvcache, (MHA, MLA), HybridLinear) is expected


def test_standalone_pool_with_a_swa_label_is_not_eligible():
    assert not native_allocator.native_backing_eligible(
        64, _pool(MHA, allocation_label="SWA"), (MHA, MLA), HybridLinear)


@pytest.mark.parametrize("kvcache,pipeline,expected", [
    (_pool(MHA, allocation_label="Full"), False, True),
    (_pool(MHA, allocation_label="SWA"), False, True),
    (MLA(), False, True),  # An elastic MLA sub-pool carries no label.
    (_pool(MHA, allocation_label="SWA"), True, False),  # A pipeline.
    (MLA(), True, False),
    (None, False, False),  # DSV4's full side.
    (_pool(MHA, _kvcached_dsv4_backing=object()), False, False),  # DSV4.
    (_pool(MHA, allocation_label="MiniMax MSA-v1 main NVFP4"), False, False),
    (_pool(Subclass, allocation_label="SWA"), False, False),
])
def test_swa_sub_pool_eligibility(kvcache, pipeline, expected):
    assert native_allocator.swa_sub_pool_eligible(64, kvcache, (MHA, MLA), pipeline) is expected


def test_blocked_pipeline_keeps_the_elastic_allocator():
    assert not native_allocator.native_backing_eligible(
        64, MHA(), (MHA, MLA), HybridLinear,
        pipeline_blocker="speculative decoding is enabled")


@pytest.mark.parametrize("kvcache", [
    _pool(MHA, kvcached_allocator=None),
    HybridLinear(_pool(MHA, kvcached_allocator=None)),  # Pure Mamba.
])
def test_zero_layer_pool_is_not_eligible(kvcache):
    assert not native_allocator.native_backing_eligible(64, kvcache, (MHA, MLA), HybridLinear)


class SWAComposite:
    """SGLang's SWA allocator, as far as its decode gate reads it."""

    page_size = PAGE

    def __init__(self, full_budget=100, swa_budget=100, swa_req_ring=False):
        self.full_attn_allocator, self.full = make(budget=full_budget)
        self.swa_attn_allocator, self.swa = make(budget=swa_budget)
        self.swa_req_ring = swa_req_ring

    def available_size(self):
        return min(self.full_attn_allocator.available_size(),
                   self.swa_attn_allocator.available_size())

    def check_decode_capacity(self, *, num_tokens, tree_cache, requests=None, spec_algorithm=None):
        children = native_allocator.swa_native_children(self)

        def native_gate(allocator, **kwargs):
            return allocator.available_size() >= kwargs["num_tokens"]

        return native_allocator.check_swa_decode_capacity(
            self, children, native_gate, num_tokens=num_tokens, tree_cache=tree_cache,
            requests=requests, spec_algorithm=spec_algorithm)


def test_swa_decode_gate_supplies_both_sides():
    composite = SWAComposite()
    assert composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert composite.full.live == composite.swa.live == {1, 2}
    lens = [PAGE + 1] * 2
    assert composite.full_attn_allocator.alloc_decode(lens, lens, None) == [1, 2]
    assert composite.swa_attn_allocator.alloc_decode(lens, lens, None) == [1, 2]
    assert Pages.reads == 0


def test_swa_decode_gate_returns_both_sides_when_one_is_short(monkeypatch):
    # The native gate passes on an overstated count; the SWA supply misses
    # after the full side was supplied.
    composite = SWAComposite(swa_budget=1)
    monkeypatch.setattr(native_allocator, "_sglang_budget_available", lambda manager: 100)
    assert not composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert composite.full.live == composite.swa.live == set()
    assert list(composite.full_attn_allocator.free_pages) == []


def test_swa_decode_gate_returns_both_sides_when_a_peer_misses(monkeypatch):
    composite = SWAComposite()
    votes = []

    def group_miss(local):
        votes.append((local, composite.full.live.copy(), composite.swa.live.copy()))
        return len(votes) == 2  # A peer fails to supply pages.

    monkeypatch.setattr(native_allocator, "_sglang_group_capacity_miss", group_miss)
    assert not composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert votes == [(False, set(), set()), (False, {1, 2}, {1, 2})]
    assert composite.full.live == composite.swa.live == set()


@pytest.mark.parametrize("side", ["full", "swa"])
def test_swa_tp_priority_on_one_rank_preserves_both_prefixes(monkeypatch, side):
    from test_sglang_capacity_miss import FakeGloo, _install_queue_groups, _run_ranks

    from kvcached.integration.sglang import patches

    gloo = FakeGloo(2)
    _install_queue_groups(monkeypatch, gloo, world_size=2)
    ranks = [SWAComposite(), SWAComposite()]
    manager = getattr(ranks[0], side)
    manager.occupied_pages = lambda: 1

    def decode(rank):
        if rank == 0:
            patches._SGLANG_DEMAND.preempt = (manager, 0)
        prefix = ["cached"]

        def native_gate(allocator, *, tree_cache, **kwargs):
            tree_cache.clear()
            return True

        allocator = ranks[rank]
        children = native_allocator.swa_native_children(allocator)
        fits = native_allocator.check_swa_decode_capacity(
            allocator, children, native_gate, num_tokens=PAGE, tree_cache=prefix,
            requests=[object(), object()])
        return fits, prefix

    assert _run_ranks([lambda: decode(0), lambda: decode(1)]) == [(False, ["cached"])] * 2
    assert gloo.rounds == [[0, 1]]


def test_swa_decode_gate_reads_a_non_native_sides_priority(monkeypatch):
    # Only the full side is native; the other side's manager holds an ask.
    composite = SWAComposite()
    elastic_manager = object()
    composite.swa_attn_allocator = types.SimpleNamespace(kvcached_allocator=elastic_manager)
    monkeypatch.setattr(native_allocator, "_sglang_priority_decode_miss",
                        lambda manager, requests: manager is elastic_manager)
    assert not composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert composite.full.live == set()


def test_swa_decode_gate_fails_when_the_smaller_side_is_short(demand_round):
    composite = SWAComposite(swa_budget=1)
    assert not composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert composite.full.live == composite.swa.live == set()
    assert demand_round.need == 2


class FusedSWAPaged(NativePaged):
    """SGLang 1.0.1's paged allocator: a fused decode with ``swa`` takes the
    same pages from the SWA side's free list in the same launch."""

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc, req_to_token_write=None, swa=None):
        count = _new_pages(seq_lens_cpu, decode=True)
        sides = [self] if swa is None else [self, swa[0]]
        if any(count > len(side.free_pages) for side in sides):
            return None
        taken = [side._take(count) for side in sides]
        return taken[0] if swa is None else taken


def test_swa_fused_decode_supplies_the_swa_side():
    """1.0.1's SWA allocator calls only the full side's alloc_decode, passing
    the SWA side, so the SWA side must hold its pages before the launch."""
    full, full_manager = make(paged=FusedSWAPaged)
    swa_side, swa_manager = make(budget=1, paged=FusedSWAPaged)
    lens = [PAGE + 1]
    # Without a decode gate first, the full side supplies the SWA side too.
    assert full.alloc_decode(lens, lens, None, swa=(swa_side, None)) == [[1], [1]]
    assert full_manager.live == swa_manager.live == {1}

    # A short SWA side fails before the launch takes anything.
    assert full.alloc_decode(lens, lens, None, swa=(swa_side, None)) is None
    assert swa_manager.live == {1}
    assert list(swa_side.free_pages) == []


def test_swa_ring_decode_gate_supplies_only_the_full_side():
    # A per-request ring never allocates from the SWA sub-allocator.
    composite = SWAComposite(swa_req_ring=True)
    assert composite.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    assert composite.full.live == {1, 2}
    assert composite.swa.live == set()


def test_swa_batch_rollback_returns_the_first_side_when_the_second_misses():
    """SGLang's composite runs the full side, then the SWA side. A miss on
    the SWA side must give back what the full side's kernels took."""
    composite = SWAComposite(swa_budget=1)
    with _sglang_batch_allocation_zone() as journal:
        assert extend(composite.full_attn_allocator, [0], [2 * PAGE]) == [1, 2]
        with pytest.raises(KVCachePoolExhausted):
            extend(composite.swa_attn_allocator, [0], [2 * PAGE])
        _sglang_return_journaled_blocks(journal)
    assert composite.full.live == composite.swa.live == set()
    assert list(composite.full_attn_allocator.free_pages) == []


@pytest.fixture
def platform_module(monkeypatch):
    cuda: Any = types.ModuleType("sglang.srt.platforms.cuda")
    cuda.CudaSRTPlatform = type("CudaSRTPlatform", (), {})
    rocm: Any = types.ModuleType("sglang.srt.platforms.rocm")
    rocm.RocmSRTPlatform = type("RocmSRTPlatform", (), {})
    sail: Any = types.ModuleType("sglang.srt.platforms.sail")
    sail.is_sail_available = lambda: False
    platforms = types.ModuleType("sglang.srt.platforms")
    monkeypatch.setattr(platforms, "_is_cpu_available", lambda: os.getenv("SGLANG_USE_CPU_ENGINE") == "1", raising=False)
    monkeypatch.setitem(sys.modules, "sglang.srt.platforms", platforms)
    monkeypatch.setitem(sys.modules, "sglang.srt.platforms.cuda", cuda)
    monkeypatch.setitem(sys.modules, "sglang.srt.platforms.rocm", rocm)
    monkeypatch.setitem(sys.modules, "sglang.srt.platforms.sail", sail)
    monkeypatch.delitem(sys.modules, "kvcached.integration.sglang.native.platform", raising=False)
    import kvcached.integration.sglang.native.platform as module
    from kvcached.integration.version_utils import VersionManager
    monkeypatch.setattr(VersionManager.get_instance(), "detect_version", lambda name: "1.0.0")
    torch: Any = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True),
                                       version=types.SimpleNamespace(hip=None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("KVCACHED_AUTOPATCH", "1")
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.delenv("SGLANG_USE_CPU_ENGINE", raising=False)
    return module


def test_platform_activates_only_for_kvcached_on_sglang_1_0(platform_module, monkeypatch):
    assert platform_module.activate() == (
        "kvcached.integration.sglang.native.platform.KVCachedCudaPlatform")

    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert platform_module.activate() is None
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    from kvcached.integration.version_utils import VersionManager
    monkeypatch.setattr(VersionManager.get_instance(), "detect_version", lambda name: "0.5.23")
    assert platform_module.activate() is None


@pytest.mark.parametrize("resolved,expected", [("kvcached", True), ("other", False), (None, False)])
def test_serves_native_allocator_reads_the_resolved_platform(platform_module, resolved, expected):
    platforms = sys.modules["sglang.srt.platforms"]
    instances = {"kvcached": platform_module.KVCachedCudaPlatform(),
                 "other": sys.modules["sglang.srt.platforms.cuda"].CudaSRTPlatform(), None: None}
    platforms._current_platform = instances[resolved]  # type: ignore[attr-defined]
    assert platform_module.serves_native_allocator() is expected


def test_platform_extends_rocm_on_hip(platform_module):
    sys.modules["torch"].version.hip = "6.4"
    assert platform_module.activate() == (
        "kvcached.integration.sglang.native.platform.KVCachedRocmPlatform")


def test_platform_serves_the_allocator_hook_on_both_gpus(platform_module, monkeypatch):
    monkeypatch.setattr(platform_module, "native_paged_allocator_cls", lambda: "native")
    for name, base in (("KVCachedCudaPlatform", "CudaSRTPlatform"),
                       ("KVCachedRocmPlatform", "RocmSRTPlatform")):
        cls = getattr(platform_module, name)
        assert base in [klass.__name__ for klass in cls.__mro__]
        assert cls().get_paged_allocator_cls() == "native"


@pytest.mark.parametrize("override", ["cpu_engine", "cpu_dist", "sail"])
def test_platform_stays_default_where_sglang_picks_another_platform(
        platform_module, monkeypatch, override):
    if override == "cpu_engine":
        monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "1")
    elif override == "cpu_dist":
        monkeypatch.setattr(sys.modules["sglang.srt.platforms"], "_is_cpu_available", lambda: True)
    else:
        monkeypatch.setattr(sys.modules["sglang.srt.platforms.sail"], "is_sail_available", lambda: True)
    assert platform_module.activate() is None


def test_platform_stays_default_without_a_gpu(platform_module, monkeypatch):
    monkeypatch.setattr(sys.modules["torch"].cuda, "is_available", lambda: False)
    assert platform_module.activate() is None


def test_swa_module_gets_a_narrowed_hook(platform_module, monkeypatch):
    monkeypatch.setattr(platform_module, "_swa_native_allocator_cls", lambda module: "swa-native")

    class Base:
        def check_decode_capacity(self, **kwargs):
            return "sglang"

    class Composite(Base):
        def check_decode_capacity(self, **kwargs):  # kvcached's elastic wrapper
            return "elastic"

    platform = platform_module.KVCachedCudaPlatform()
    platform.device_name = "cuda"
    module = types.SimpleNamespace(current_platform=platform, SWATokenToKVPoolAllocator=Composite,
                                   BaseTokenToKVPoolAllocator=Base)
    assert platform_module.hide_paged_allocator_hook(module)
    assert module.current_platform.get_paged_allocator_cls() == "swa-native"
    assert module.current_platform.device_name == "cuda"
    # Without a native child, the gate kvcached's other patches installed runs.
    assert Composite().check_decode_capacity(num_tokens=1, tree_cache=None) == "elastic"
    gate = Composite.check_decode_capacity
    module.current_platform = platform
    assert platform_module.hide_paged_allocator_hook(module)
    assert Composite.check_decode_capacity is gate  # wrapped once

    other = types.SimpleNamespace(current_platform=types.SimpleNamespace())
    assert not platform_module.hide_paged_allocator_hook(other)


@pytest.mark.parametrize("stages,expected", [(1, True), (2, False)])
def test_pipeline_keeps_qsa_on_the_elastic_allocator(platform_module, monkeypatch, stages, expected):
    """A pipeline reserves QSA decode pages across stages in the elastic allocator."""
    from kvcached.integration.sglang import rank_groups
    from kvcached.integration.sglang.scheduler import pipeline

    class Paged:
        pass

    paged: Any = types.ModuleType("sglang.srt.mem_cache.allocator.paged")
    paged.PagedTokenToKVPoolAllocator = Paged
    allocator_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator")
    allocator_mod.PagedTokenToKVPoolAllocator = Paged
    memory_pool: Any = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    memory_pool.ElasticMHATokenToKVPool = MHA
    memory_pool.ElasticHybridLinearKVPool = HybridLinear
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.allocator", allocator_mod)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.allocator.paged", paged)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.memory_pool", memory_pool)
    monkeypatch.setattr(rank_groups, "pipeline_stages", lambda: stages)
    monkeypatch.setattr(pipeline, "pipeline_capacity_blocker", lambda: None)
    platform_module.native_paged_allocator_cls.cache_clear()
    try:
        eligible = platform_module.native_paged_allocator_cls()._eligible
        assert eligible(64, _qsa(_pool(Subclass, _kvcached_qsa_full_pool=True))) is expected
        assert eligible(64, MHA())  # Other pools still take the pipeline's capacity.
    finally:
        platform_module.native_paged_allocator_cls.cache_clear()


def test_paged_swa_allocator_keeps_its_dispatch_under_the_hook():
    """DSV4's paged SWA children, one with kvcache=None, keep native IDs."""
    try:
        version = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("Requires an installed SGLang")
    if version not in ("1.0.0", "1.0.1"):
        pytest.skip("Requires SGLang 1.0.0 or 1.0.1")
    env = dict(os.environ, ENABLE_KVCACHED="true", KVCACHED_AUTOPATCH="true")
    subprocess.run([sys.executable, str(Path(__file__).parent / "native/sglang_native_swa_hook.py")],
                   env=env, check=True, timeout=300)


def test_prefill_miss_returns_the_batch_and_the_retry_runs(monkeypatch):
    """Through the scheduler: a supply miss in alloc_for_extend sends the
    batch back to the queue with nothing taken, and once pages are free the
    next round runs it."""
    from test_sglang_capacity_miss import FakeManager, FakeReq, Pipeline, _dec_calls

    from kvcached.integration.sglang import patches

    monkeypatch.setattr(patches, "_is_supported_gpu_device", lambda device: True)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    cls = native_allocator.build_native_paged_allocator_cls(
        NativePaged, lambda: Fallback, lambda size, kvcache: True)
    manager = FakeManager(2)
    pool = types.SimpleNamespace(kvcached_allocator=manager, size=16)
    allocator = cls(16, page_size=1, dtype=None, device="cuda", kvcache=pool, need_sort=False)
    pipeline = Pipeline(monkeypatch, rows=4, mamba_slots=None, tokens=0,
                        token_allocator=(allocator, manager))
    assert pipeline.applied == (True, True)
    reqs = [FakeReq("a"), FakeReq("b")]
    pipeline.enqueue(*reqs)
    before = pipeline.free_state()

    # The batch needs 4 pages and kvcached can supply 2.
    assert pipeline.round() == (None, pipeline.running_batch)
    assert pipeline.free_state() == before
    assert manager.alloc_calls == [4]
    assert list(allocator.free_pages) == []
    assert pipeline.scheduler.waiting_queue == reqs
    assert [call[1] for call in _dec_calls(pipeline.tree_cache)] == ["node-a", "node-b"]
    assert pipeline.tree_cache.printed == 0

    manager.free_ids = list(range(1, 17))
    batch, _ = pipeline.round()
    assert [req.rid for req in batch.reqs] == ["a"]
    assert reqs[0].kv.holds_kv
    assert pipeline.scheduler.waiting_queue == [reqs[1]]
    assert manager.free_ids == list(range(5, 17))
    assert list(allocator.free_pages) == []


def test_tp_peer_miss_unwinds_the_native_allocator(monkeypatch):
    """Two ranks on native allocators; only rank 1's supply misses. Both
    requeue, rank 0 gets back the pages its native kernels took, and both
    lists end empty, so the ranks count the same capacity on the retry."""
    from test_sglang_capacity_miss import (
        FakeGloo,
        FakeManager,
        FakeReq,
        Pipeline,
        _install_queue_groups,
        _run_ranks,
    )

    from kvcached.integration.sglang import patches

    monkeypatch.setattr(patches, "_is_supported_gpu_device", lambda device: True)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    gloo = FakeGloo(2)
    _install_queue_groups(monkeypatch, gloo, world_size=2)
    cls = native_allocator.build_native_paged_allocator_cls(
        NativePaged, lambda: Fallback, lambda size, kvcache: True)
    ranks = []
    for supply in (16, 2):
        manager = FakeManager(supply)
        pool = types.SimpleNamespace(kvcached_allocator=manager, size=16)
        allocator = cls(16, page_size=1, dtype=None, device="cuda", kvcache=pool, need_sort=False)
        ranks.append(Pipeline(monkeypatch, rows=4, mamba_slots=None, tokens=0,
                              token_allocator=(allocator, manager)))
    reqs = [[FakeReq("a"), FakeReq("b")] for _ in ranks]
    for rank, rank_reqs in zip(ranks, reqs):
        rank.enqueue(*rank_reqs)
    before = [rank.free_state() for rank in ranks]

    results = _run_ranks([rank.round for rank in ranks])

    states = [rank.state(rank_reqs, result)
              for rank, rank_reqs, result in zip(ranks, reqs, results)]
    assert states[0] == states[1]
    assert states[0]["has_batch"] is False
    assert states[0]["queued"] == ["a", "b"]
    assert [rank.free_state() for rank in ranks] == before
    assert gloo.rounds == [[0, 1]]
    assert sorted(ranks[0].token_manager.free_ids) == list(range(1, 17))
    assert [list(rank.token_allocator.free_pages) for rank in ranks] == [[], []]

    ranks[1].token_manager.free_ids = list(range(1, 17))
    results = _run_ranks([rank.round for rank in ranks])
    states = [rank.state(rank_reqs, result)
              for rank, rank_reqs, result in zip(ranks, reqs, results)]
    assert states[0] == states[1]
    assert states[0]["batch"] == ["a"]
    assert gloo.rounds == [[0, 1], [0, 0]]


@pytest.mark.parametrize("blocker,votes,expected", [
    (None, 4, True),
    ("the native paged allocator is not in use", 0, False),  # every rank kept the elastic one
])
def test_pipeline_capacity_needs_every_rank(monkeypatch, blocker, votes, expected):
    from kvcached.integration.sglang.scheduler import pipeline

    monkeypatch.setattr(pipeline, "_pipeline_capacity_blocker", lambda scheduler: blocker)
    monkeypatch.setattr(pipeline, "sum_pipeline_counts",
                        lambda scheduler, local, phase: votes)
    scheduler = types.SimpleNamespace(ps=types.SimpleNamespace(tp_size=2, pp_size=2, tp_rank=0, pp_rank=1))
    assert pipeline.select_pipeline_capacity(scheduler) is expected


def test_native_pipeline_rank_refuses_to_start_without_agreement(monkeypatch):
    # Its stages would each report their own GPU's headroom and diverge.
    from kvcached.integration.sglang.scheduler import pipeline

    monkeypatch.setattr(pipeline, "_pipeline_capacity_blocker", lambda scheduler: None)
    monkeypatch.setattr(pipeline, "sum_pipeline_counts", lambda scheduler, local, phase: 3)
    scheduler = types.SimpleNamespace(ps=types.SimpleNamespace(tp_size=2, pp_size=2, tp_rank=0, pp_rank=1))
    with pytest.raises(RuntimeError, match="cannot take the capacity"):
        pipeline.select_pipeline_capacity(scheduler)


def test_pipeline_capacity_vote_survives_an_unknown_layout(monkeypatch):
    from kvcached.integration.sglang.scheduler import pipeline

    def broken(scheduler):
        raise AttributeError("no runtime context")

    votes_cast: List[int] = []

    def cast_vote(scheduler, local, phase):
        votes_cast.append(local)
        return local

    monkeypatch.setattr(pipeline, "_pipeline_capacity_blocker", broken)
    monkeypatch.setattr(pipeline, "sum_pipeline_counts", cast_vote)
    scheduler = types.SimpleNamespace(ps=types.SimpleNamespace(tp_size=1, pp_size=2, tp_rank=0, pp_rank=0))
    assert not pipeline.select_pipeline_capacity(scheduler)
    assert votes_cast == [0]  # the rank still votes, so no peer waits on it
