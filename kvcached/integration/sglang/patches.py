# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
SGLang-specific patches using unified patch infrastructure.
"""

import contextlib
import functools
import importlib
import inspect
import math
import os
import sys
import threading
import time
import types
import weakref
from abc import ABCMeta
from contextvars import ContextVar
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import torch

from kvcached import prefix_cache_retention
from kvcached.control import get_prefix_cache_retention_limit
from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.sglang import SGLANG_1X_RANGE
from kvcached.integration.sglang.page_eviction import (
    evict_prefix_cache,
)
from kvcached.integration.sglang.rank_groups import (
    pipeline_stages,
    pool_runner,
    pp_cpu_group,
    queue_cpu_groups,
    reduce_counts,
    stage_cpu_groups,
)
from kvcached.integration.sglang.scheduler.admission import admission_module, admission_module_name
from kvcached.integration.sglang.scheduler.config import (
    QSA_PREVIEW_VERSION,
    supports_qsa,
)
from kvcached.integration.sglang.scheduler.pipeline import (
    managed_dsv4_allocator as _sglang_dsv4_demand_allocator,
    scheduler_parallel,
)
from kvcached.integration.version_utils import (
    VersionAwarePatch,
    VersionRange,
    version_range,
)
from kvcached.kv_geometry import backing_blocks_for_capacity, check_page_geometry
from kvcached.prefix_cache_retention import (
    _apply_prefix_cache_retention_update,
    _read_prefix_cache_retention_update,
)
from kvcached.utils import (
    CONTIGUOUS_LAYOUT,
    MAX_CACHED_SWA_TOKENS,
    PAGE_SIZE,
    KVCachedConfigError,
    KVCachePoolExhausted,
    get_kvcached_logger,
    get_page_size_for_block,
)

if TYPE_CHECKING:
    from kvcached.integration.sglang.interfaces import CompanionHooks

BYTES_PER_GB = 1024**3
_CAPACITY_QUERY_FAILED = -(1 << 63)
_INTERLEAVED_PD_LAYOUT_ERROR = (
    "the interleaved elastic KV layout has no per-layer contiguous "
    "regions, so PD transfer cannot register it. Use the per-layer layout "
    "(KVCACHED_CONTIGUOUS_LAYOUT=false) or disable kvcached "
    "(ENABLE_KVCACHED=false) for disaggregation.")
_INTERLEAVED_KV_COPY_MAX_LOCS = 64
PAGED_FREE_CPU_UNIQUE_MAX_INDICES = 4096

# SGLang jumped from 0.5.23 to 1.0.0. Keep the release windows separate so
# intermediate source builds never pick up the shared patches by accident.
SGLANG_ALL_RANGE = f"stable,>=0.5.13,<0.5.24 || {SGLANG_1X_RANGE} || =={QSA_PREVIEW_VERSION}"

logger = get_kvcached_logger()

# A pool constructor alone cannot distinguish a target from a draft sharing
# the target's allocator. Keep that identity scoped to the owning runner call.
_dsv4_pool_context: ContextVar[Optional[tuple[bool, Any]]] = ContextVar(
    "kvcached_dsv4_pool_context", default=None
)


def _qsa_defers_release() -> bool:
    # Request/Mamba pools may be created before the QSA full KV constructor.
    # Every manager on this worker must select the same retirement policy.
    if pipeline_stages() <= 1 or not supports_qsa():
        return False
    try:
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
        from sglang.srt.runtime_context import process_model_config
    except ImportError:
        return False
    return parse_qsa_profile(process_model_config().hf_config) is not None


def _is_supported_gpu_device(device: str) -> bool:
    device_str = str(device).lower()
    return device_str.startswith("cuda") or device_str.startswith("hip")


def _sglang_free_immediately(allocator: Any) -> bool:
    """True when a free should release memory now instead of joining a group.

    SGLang up to 0.5.18 tracks free-group state with an
    ``is_not_in_free_group`` flag next to an always-present ``free_group``
    list; 0.5.19 removed the flag and made ``free_group is None`` the
    not-in-group sentinel.
    """
    flag = getattr(allocator, "is_not_in_free_group", None)
    if flag is not None:
        return bool(flag)
    return allocator.free_group is None


def _sglang_free_group_copy(allocator: Any, free_index: Any) -> Any:
    """Deferred tensors are cloned on SGLang 0.5.19+ so a caller cannot
    mutate a queued view before the group flushes; older releases defer the
    tensor as passed."""
    copy_for_free_group = getattr(allocator, "_copy_for_free_group", None)
    if copy_for_free_group is not None:
        return copy_for_free_group(free_index)
    return free_index


def _sglang_reset_free_group(allocator: Any) -> None:
    """Reset free-group state to not-in-group under either protocol."""
    if hasattr(allocator, "is_not_in_free_group"):
        allocator.is_not_in_free_group = True
        allocator.free_group = []
    else:
        allocator.free_group = None


def _sglang_pool_has_zero_attention_layers(kvcache: Any) -> bool:
    """True when the pool's attention side holds zero layers.

    SGLang builds zero-layer attention pools for models without
    full-attention layers: the ``full_kv_pool`` inside
    ``HybridLinearKVPool`` for pure Mamba2 models, and the full-attention
    sub-pool of ``SWAKVPool`` for all-SWA models. Such a pool owns no KV
    memory (native allocates no buffers for it), so there is nothing for
    kvcached to manage and the elastic allocators defer to the native
    ones. Composite pools are unwrapped through ``full_kv_pool``.
    """
    if kvcache is None:
        return False
    attention_pool = getattr(kvcache, "full_kv_pool", kvcache)
    return getattr(attention_pool, "layer_num", None) == 0


class _ElasticAllocatorMeta(ABCMeta):
    """Keep native zero-layer fallbacks valid for downstream type checks."""

    def __instancecheck__(cls, instance: Any) -> bool:
        if super().__instancecheck__(instance):
            return True
        native_cls = getattr(cls, "_native_allocator_cls", None)
        return (native_cls is not None and isinstance(instance, native_cls)
                and (getattr(instance, "_kvcached_zero_attention", False) is True
                     or getattr(instance, "_kvcached_native_dsa", False) is True))


_SGLANG_BATCH_ALLOCATION = threading.local()


@contextlib.contextmanager
def _sglang_prefill_requests(requests):
    """The requests native admission passed to this extend allocation."""
    previous = getattr(_SGLANG_BATCH_ALLOCATION, "requests", ())
    _SGLANG_BATCH_ALLOCATION.requests = requests
    try:
        yield
    finally:
        _SGLANG_BATCH_ALLOCATION.requests = previous


@contextlib.contextmanager
def _sglang_batch_allocation_zone(
    *, requests=(), session_handoffs: Optional[List[Callable[[], None]]] = None,
):
    """Mark the window in which an allocation miss is fatal to SGLang.

    SGLang's allocators report a miss by returning None, and every caller
    inside ``alloc_for_extend`` turns that None into a RuntimeError or an
    assert, because native pools are static and the admission budget cannot
    be wrong. Inside this window the elastic allocators raise
    ``KVCachePoolExhausted`` instead, so the miss reaches the kvcached wrapper
    before SGLang's error path prints the radix tree and exits the scheduler.
    Outside the window the None contract is unchanged, which
    ``alloc_group_begin`` and the lazy ping-pong slot rely on.

    The window also journals every token block the elastic token allocators
    hand out inside it. A composite allocator runs its sub-allocators in
    turn, so a miss in the second leaves the first's blocks with nobody to
    return them, and a TP peer's miss leaves this rank's whole allocation
    without a batch. The journal is what gives those blocks back. Yields the
    journal, a list of ``(manager, block_ids)`` in allocation order.
    """
    previous = getattr(_SGLANG_BATCH_ALLOCATION, "active", False)
    previous_journal = getattr(_SGLANG_BATCH_ALLOCATION, "journal", None)
    previous_handoffs = getattr(_SGLANG_BATCH_ALLOCATION, "session_handoffs", None)
    previous_supplies = getattr(_SGLANG_BATCH_ALLOCATION, "native_supplies", None)
    journal: List[Tuple[Any, Optional[List[int]]]] = []
    _SGLANG_BATCH_ALLOCATION.active = True
    _SGLANG_BATCH_ALLOCATION.journal = journal
    _SGLANG_BATCH_ALLOCATION.session_handoffs = session_handoffs
    _SGLANG_BATCH_ALLOCATION.native_supplies = {}
    try:
        with _sglang_prefill_requests(requests):
            yield journal
    finally:
        _SGLANG_BATCH_ALLOCATION.active = previous
        _SGLANG_BATCH_ALLOCATION.journal = previous_journal
        _SGLANG_BATCH_ALLOCATION.session_handoffs = previous_handoffs
        _SGLANG_BATCH_ALLOCATION.native_supplies = previous_supplies


def _sglang_journal_blocks(manager: Any, block_ids: Any) -> None:
    """Record token blocks a manager handed out.

    The open budget round's tally takes them whenever a round is open, and
    the batch window's journal takes them while the window is active.
    """
    block_ids = list(block_ids)
    _sglang_budget_move(manager, -len(block_ids))
    if not getattr(_SGLANG_BATCH_ALLOCATION, "active", False):
        return
    journal = getattr(_SGLANG_BATCH_ALLOCATION, "journal", None)
    if journal is not None:
        journal.append((manager, block_ids))


def _sglang_free_blocks(manager: Any, block_ids: List[int]) -> None:
    """Return blocks to the manager and credit them to the open budget round."""
    manager.free(block_ids)
    _sglang_budget_move(manager, len(block_ids))


def _sglang_journal_undo(undo: Callable[[], None]) -> None:
    """Record a rollback step that is more than giving blocks back.

    For an allocator that keeps pages of its own, such as SGLang's native
    free list, a rollback must also reset that list. Runs in the same
    newest-first order as the block entries.
    """
    if not getattr(_SGLANG_BATCH_ALLOCATION, "active", False):
        return
    journal = getattr(_SGLANG_BATCH_ALLOCATION, "journal", None)
    if journal is not None:
        journal.append((undo, None))


def _sglang_return_journaled_blocks(journal: List[Tuple[Any, Optional[List[int]]]]) -> None:
    """Give journaled blocks back to the managers that handed them out.

    Newest first, at the manager level, with the ids the manager returned:
    nothing has bound them yet, so no allocator-side bookkeeping exists to
    undo, and a free group cannot defer them. An entry without ids is an
    undo step from ``_sglang_journal_undo``.
    """
    while journal:
        owner, block_ids = journal.pop()
        if block_ids is None:
            owner()
        elif block_ids:
            _sglang_free_blocks(owner, block_ids)


def _sglang_group_capacity_miss(local_miss: bool) -> bool:
    """Agree with the ranks sharing the waiting queue whether a step misses.

    Every rank must issue the same collectives in the same order. Native
    SWA votes before eviction and, if all ranks proceed, again after page
    supply. Only the flag is rank-local. A MAX all-reduce over the CPU group of
    each queue group turns a miss on any rank into the verdict of all, the
    way ``_reduce_sglang_world_min_bytes`` shares one capacity at profile
    time. Without a peer the local verdict stands and nothing is reduced.

    The verdict is agreed within a stage only. The stages of a pipeline
    build their batches apart, so a miss recovered on one stage would leave
    the others waiting on its sends. Until a stage-wide verdict exists, a
    pipeline keeps SGLang's own behaviour: a prefill miss is fatal and the
    decode gate is native.
    """
    return bool(reduce_counts([int(local_miss)], queue_cpu_groups(), "MAX")[0])


_SGLANG_BUDGET = threading.local()


class _HybridPrefillBudget:
    """Price pending attention blocks and Mamba slots against one GPU grant.

    A group preallocation is temporary. Count only slots handed to requests
    (the round's delta) and slots still to be bound by alloc_req_slots.
    """

    def __init__(self, pool: Any, managers: Sequence[Any], counts: Sequence[int]) -> None:
        self.token, self.mamba = managers
        self.token_free, self.slot_free, self.headroom = counts
        self.pool = pool
        self.reclaim: Optional[Tuple[Any, int, int]] = None
        self.tracking = getattr(pool, "mamba_initial_tracking_slots", 0)
        if not hasattr(pool, "mamba_initial_tracking_slots") and pool.enable_mamba_extra_buffer:
            self.tracking = (1 if pool.enable_mamba_extra_buffer_lazy
                             else pool.mamba_ping_pong_track_buffer_size)

    def pending_slots(self, req: Any) -> int:
        native = getattr(getattr(self.pool, "state", None), "pending_request_slots", None)
        if native is not None:  # SGLang 1.0
            return native(self.pool, req)
        slots = int(not req.kv.holds_mamba)
        if req.kv.mamba_ping_pong_track_buffer is None:
            slots += self.tracking
        return slots

    @staticmethod
    def growth(manager: Any, missing: int) -> int:
        per_page = manager.page_size // manager.block_mem_size
        return -(-max(0, missing) // per_page) * manager._memory_limit_page_bundle_bytes()

    def fits(self, adder: Any, req: Any, blocks: int, page_size: int,
             budget: "_SGLangBudgetRound") -> bool:
        # Native unified allocators already price the state in token units.
        if getattr(adder, "_mamba_slot_cost", 0):
            return True
        if not adder.can_run_list:
            # MIN can combine a token shortage on one rank and a slot
            # shortage on another. Never strand the queue on that estimate:
            # a single TP request can still use the agreed rollback path.
            if budget.agreed:
                return True
            # A lone request need only back its first chunk, not a forecast
            # of its entire decode. Never rebill a partial prefix page.
            fill = len(req.full_untruncated_fill_ids)
            prefix = getattr(req, "prefix_len", None)
            if prefix is None:
                prefix = len(req.prefix_indices)
            if adder.rem_chunk_tokens is not None:
                fill = min(fill, prefix + adder.rem_chunk_tokens)
            blocks = max(0, -(-fill // page_size) - -(-prefix // page_size))
        # Track only newly selected requests, including a continuation which
        # add_chunked_req may have selected before the first add_one_req.
        selected = adder.can_run_list
        count, pending = getattr(adder, "_kvcached_pending_slots", (0, 0))
        while count < len(selected):
            pending += self.pending_slots(selected[count])
            count += 1
        adder._kvcached_pending_slots = count, pending
        slots = pending + self.pending_slots(req) + getattr(req, "mamba_host_hit_length", 0)
        token_need = blocks - self.token_free - budget.delta[id(self.token)]
        slot_need = slots - self.slot_free - budget.delta[id(self.mamba)]
        # The native token budget covers attention-only growth. With separate
        # pools it does not gate Mamba, even when attention is fully backed.
        if slot_need <= 0:
            return True
        token_bytes = self.growth(self.token, token_need)
        state_bytes = self.growth(self.mamba, slot_need)
        if token_bytes + state_bytes <= self.headroom:
            return True
        # Each native check only evicts its own shortfall. An abundant
        # cache cannot pay for growth the other pool would still attempt.
        has_state_cache = _sglang_has_state_cache(adder)
        if has_state_cache and max(token_bytes, state_bytes) > self.headroom:
            cache = adder.tree_cache
            slots_due = self._shortfall(self.mamba, slot_need, self.headroom)
            blocks_due = self._shortfall(self.token, token_need, self.headroom)
            slot_credit = block_credit = 0
            with adder._lock_node(req.last_node):
                if slots_due and not getattr(cache, "request_mamba_only", False):
                    slot_credit = min(slots_due, cache.mamba_evictable_size())
                if blocks_due:
                    block_credit = min(blocks_due, cache.full_evictable_size() // page_size)
            if (self.growth(self.mamba, slot_need - slot_credit)
                    + self.growth(self.token, token_need - block_credit) <= self.headroom):
                return True
        # Neither scalar check necessarily evicts when both pass separately.
        # Finish a partial batch first. For a blocked single-rank head, wait
        # until SGLang has unwound the match before asking its cache to evict.
        if not selected and has_state_cache:
            deficit = token_bytes + state_bytes - self.headroom
            slots_to_free = self._shortfall(self.mamba, slot_need, state_bytes - deficit)
            blocks_to_free = self._shortfall(self.token, token_need, token_bytes - deficit)
            self.reclaim = (adder.tree_cache, slots_to_free, blocks_to_free * page_size)
        return False

    @staticmethod
    def _shortfall(manager: Any, need: int, remaining: int) -> int:
        pages = max(0, remaining) // manager._memory_limit_page_bundle_bytes()
        return max(0, need - pages * (manager.page_size // manager.block_mem_size))

    def reclaim_for_retry(self) -> None:
        if self.reclaim is None:
            return
        cache, slots, tokens = self.reclaim
        # Recheck actual backing next round. An evictable count alone does
        # not guarantee progress, so try attention if state eviction did nothing.
        slots = 0 if getattr(cache, "request_mamba_only", False) else min(slots, cache.mamba_evictable_size())
        if slots:
            params = _sglang_evict_params_cls()(num_tokens=0, mamba_num=slots)
            result = evict_prefix_cache(cache, params)
            if getattr(result, "mamba_num_evicted", 0) or getattr(result, "num_tokens_evicted", 0):
                return
        if (tokens := min(tokens, cache.full_evictable_size())):
            _evict_shrink_tokens(cache, tokens, swa=False)


class _SGLangBudgetRound:
    """The counts the ranks sharing a waiting queue agreed on for one round.

    ``agreed`` holds, per manager, the group minimum of the manager's
    ``available_size()`` at the start of the round, and ``delta`` follows the
    blocks the round itself hands out and takes back through the elastic
    allocators. Their sum is what every count read returns while the round
    is open. The sum stays identical on every rank because the ranks run the
    same batch, whereas a live count would move with the other process on
    that rank's GPU (``KVCacheManager.available_size`` re-reads the physical
    free pages after every allocation).
    """

    def __init__(self, managers: Sequence[Any], agreed: Sequence[int]) -> None:
        self.managers = list(managers)  # keeps the ids valid for the round
        self.agreed = {id(m): int(count) for m, count in zip(managers, agreed)}
        self.delta = {id(m): 0 for m in managers}
        self.hybrid: Optional[_HybridPrefillBudget] = None

    def available(self, manager: Any) -> Optional[int]:
        key = id(manager)
        if key not in self.agreed:
            return None
        return max(0, self.agreed[key] + self.delta[key])

    def move(self, manager: Any, blocks: int) -> None:
        key = id(manager)
        if key in self.delta:
            self.delta[key] += blocks


def _sglang_open_budget_round() -> Optional[_SGLangBudgetRound]:
    return getattr(_SGLANG_BUDGET, "round", None)


def _sglang_budget_available(manager: Any) -> int:
    """The manager's free count as admission should read it.

    Inside a budget round that covers the manager this is the agreed count
    plus the round's own moves; outside one it is the manager's live count.
    """
    budget_round = _sglang_open_budget_round()
    if budget_round is not None:
        agreed = budget_round.available(manager)
        if agreed is not None:
            return agreed
    return int(manager.available_size())


def _sglang_budget_move(manager: Any, blocks: int) -> None:
    """Debit (negative) or credit blocks of ``manager`` in the open round."""
    budget_round = _sglang_open_budget_round()
    if budget_round is not None and manager is not None:
        budget_round.move(manager, blocks)


def _sglang_budget_managers(scheduler: Any) -> List[Any]:
    """The kvcached managers whose counts admission reads, in a fixed order.

    The token allocator's manager, or the managers of the SWA composite's
    full and SWA children, then the Mamba pool's. The walk is the same on
    every rank, so the counts line up position by position in the reduce.
    """
    token_allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if token_allocator is None:
        tree_cache = getattr(scheduler, "tree_cache", None)
        token_allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    req_pool = getattr(scheduler, "req_to_token_pool", None)
    mamba_allocator = getattr(req_pool, "mamba_allocator", None)
    owners = (
        token_allocator,
        getattr(token_allocator, "full_attn_allocator", None),
        getattr(token_allocator, "swa_attn_allocator", None),
        getattr(mamba_allocator, "mamba_pool", None),
    )
    managers: List[Any] = []
    for owner in owners:
        manager = getattr(owner, "kvcached_allocator", None)
        if manager is not None and all(manager is not seen for seen in managers):
            managers.append(manager)
    return managers


def _sglang_log_budget_round(scheduler: Any, managers: Sequence[Any],
                             local: Sequence[int], agreed: Sequence[int]) -> None:
    if list(local) == list(agreed):
        return
    now = time.monotonic()
    last = getattr(scheduler, "_kvcached_budget_log_at", None)
    if last is not None and now - last < 10.0:
        return
    scheduler._kvcached_budget_log_at = now
    pools = ", ".join(
        f"{getattr(manager, 'pool_name', None) or 'pool'} local={here} agreed={shared}"
        for manager, here, shared in zip(managers, local, agreed))
    logger.info(
        "kvcached admission budget follows the shortest rank of the queue "
        "group: %s", pools)


@contextlib.contextmanager
def _sglang_budget_round(scheduler: Any):
    """One scheduling round in which the queue group reads one budget.

    Under TP every rank's kvcached pool reports its own GPU's physical
    headroom, while SGLang's scheduler expects every rank of a waiting queue
    to take the same decisions from these counts: the ``PrefillAdder``
    budget, the Mamba shortfall ``alloc_req_slots`` evicts, the token
    shortfall ``evict_from_tree_cache`` evicts before every allocation and
    inside the decode gate. Different counts build different batches, or
    evict different amounts and let the radix trees drift apart, and the
    forward desyncs either way. At the start of the round every rank reads
    its managers' counts and one MIN all-reduce over the queue groups (the
    same groups as ``_sglang_group_capacity_miss``) makes the smallest the
    budget of all; the elastic allocators serve it, plus the round's own
    moves, until the round closes. The reduce runs whatever the local
    counts, once per outermost round, so every rank issues it the same
    number of times, and it precedes the MAX reduces of the attempts the
    round makes. Without a queue group scalar reads stay local; a hybrid
    prefill still tracks physical growth across its two pools.
    A pipeline opens no round: the miss patches keep SGLang's
    own behaviour there until a stage-wide verdict exists, and the budget
    follows them.
    """
    from kvcached.integration.sglang.scheduler.rank_coordination import active

    if active() is not None or _sglang_open_budget_round() is not None:
        yield
        return
    if pipeline_stages() != 1:
        yield
        return
    groups = queue_cpu_groups()
    pool = getattr(scheduler, "req_to_token_pool", None)
    if not groups and not (getattr(pool, "mamba_allocator", None) is not None
                           and getattr(scheduler, "waiting_queue", None)):
        yield
        return
    managers = _sglang_budget_managers(scheduler)
    # Only the two elastic, uniform pools share this geometry. SWA,
    # cross-page placement and native-owned state keep their own checks.
    hybrid = (len(managers) == 2
              and getattr(managers[0], "pool_name", None) == "mha"
              and getattr(managers[1], "pool_name", None) == "mamba"
              and all(m.page_size % m.block_mem_size == 0 for m in managers))
    if not managers or not (groups or hybrid):
        yield
        return
    # Read unrounded headroom before available_size so the two units share
    # one TTL sample. Single-rank scalar reads continue to use live counts.
    headroom = managers[1].physical_headroom_bytes() if hybrid else 0
    local = [int(manager.available_size()) for manager in managers] if groups else []
    if hybrid:
        # Reuse the existing MIN. No per-request collective or ledger read.
        local.extend((managers[0].backed_blocks(), managers[1].backed_blocks(), headroom))
    agreed = reduce_counts(local, groups, "MIN")
    if groups:
        _sglang_log_budget_round(scheduler, managers, local[:len(managers)], agreed[:len(managers)])
    budget = _SGLangBudgetRound(managers, agreed if groups else ())
    if hybrid:
        budget.hybrid = _HybridPrefillBudget(pool, managers, agreed[-3:])
    _SGLANG_BUDGET.round = budget
    try:
        yield
        if budget.hybrid is not None:
            budget.hybrid.reclaim_for_retry()
    finally:
        _SGLANG_BUDGET.round = None


_SGLANG_DEMAND = threading.local()


class _PrefillAllocationMiss(NamedTuple):
    """First local allocator rejection in the selected native extend."""
    pool: Any
    requested: Any
    unit: str
    requests: tuple


def native_prefill_allocation_miss() -> Optional[_PrefillAllocationMiss]:
    """Local miss from the current scheduling round, through demand publication."""
    return getattr(_SGLANG_DEMAND, "allocation_miss", None)


# An asker's shortfall drops to zero between its admission rounds. Without this
# grace period each drop would slow the release to the idle hook's cadence.
_PRIORITY_RELEASE_GRACE = 0.5


def _sglang_idle_hook_reclaims(scheduler: Any) -> bool:
    """Whether this round can leave the priority reclaim to the idle hook.

    An empty queue does not prove the hook runs: a chunked prefill between
    chunks and a DP-attention idle batch both skip it. So the hook must have
    run on the previous pass and SGLang must call itself idle. While a higher
    priority is taking memory, every round reclaims, as the hook alone is slow.
    """
    hook_ran = getattr(scheduler, "_kvcached_idle_hook_ran", False)
    scheduler._kvcached_idle_hook_ran = False
    try:
        manager = _sglang_demand_manager(scheduler)
        group = getattr(manager, "_priority_reclaim_group", None)
        releasing = (group.active if group is not None
                     else getattr(manager, "_priority_reclaim_active", False))
        now = time.monotonic()
        if releasing and not getattr(manager, "in_shrink", False):
            scheduler._kvcached_priority_release_seen_at = now
        seen_at = getattr(scheduler, "_kvcached_priority_release_seen_at", None)
        if not hook_ran or (seen_at is not None and now - seen_at < _PRIORITY_RELEASE_GRACE):
            return False
        is_fully_idle = getattr(scheduler, "is_fully_idle", None)
        return callable(is_fully_idle) and bool(is_fully_idle())
    except Exception:  # never fail a scheduling round
        return False


@contextlib.contextmanager
def _sglang_demand_round(scheduler: Any):
    """Post the round's need for new memory as the KV demand.

    #585's watermarks keep free memory from lower priorities for a
    higher-priority instance. The level is overwritten every scheduling
    round: the blocks the round allocated plus those of its first request
    that did not fit, beyond what the pool still holds free, as a forecast of
    the next round. Rounds nest (``get_new_batch_prefill`` and
    ``update_running_batch`` inside ``get_next_batch_to_run``); only the
    outermost one posts.

    After a prefill misses for memory, SGLang skips prefill until one of its
    own requests finishes. Under kvcached another instance can free the
    memory instead, so once the pool can back the missed request again the
    round lets SGLang retry; until then a round that does not try one
    carries the last miss over while requests wait.
    """
    if getattr(_SGLANG_DEMAND, "open", False):
        yield
        return
    request_state = _sglang_request_state(scheduler)
    if request_state is not None and _sglang_parallel_size(scheduler) == 1:
        # Exact claims do not drive shrink callbacks. Reclaim before promising
        # row leases; backend failures must escape the best-effort reporting.
        for member in request_state.managers():
            member.apply_resize_target()
            member.reclaim_for_shrink()
    _SGLANG_DEMAND.open = True
    _SGLANG_DEMAND.hybrid_miss = None
    _SGLANG_DEMAND.allocation_miss = None
    _SGLANG_DEMAND.need = None
    _SGLANG_DEMAND.prefill_tried = False
    _SGLANG_DEMAND.prefill_miss = None
    _SGLANG_DEMAND.prefill_input_blocks = 0
    _SGLANG_DEMAND.need_overlap = 0
    _SGLANG_DEMAND.prefill_retry_budget = None
    _SGLANG_DEMAND.prefill_retry_reservation = None
    _SGLANG_DEMAND.prefill_retry = False
    try:
        manager = _sglang_demand_manager(scheduler)
        if manager is not None:
            native = _sglang_dsv4_demand_allocator(scheduler)
            managers = _token_kv_managers(native) if native is not None else [manager]
            request_state = _sglang_request_state(scheduler)
            if native is not None and request_state is not None:
                managers += request_state.managers()
            for member in managers:
                if native is None:
                    member.take_step_alloc_blocks()
                else:
                    member.take_step_alloc_blocks(track_exact=True)
            _sglang_retry_prefill_if_backed(scheduler, manager)
    except Exception as error:  # never fail a scheduling round
        logger.warning("Could not start a KV demand round: %s", error)
    _sglang_begin_preemption(
        scheduler,
        0 if _sglang_idle_hook_reclaims(scheduler) else _sglang_reclaim_for_priority(scheduler))
    try:
        yield
    finally:
        need = _SGLANG_DEMAND.need
        miss = _SGLANG_DEMAND.prefill_miss
        if _SGLANG_DEMAND.prefill_tried:
            scheduler._kvcached_prefill_retry = _SGLANG_DEMAND.prefill_retry and miss is None
        _SGLANG_DEMAND.open = False
        _SGLANG_DEMAND.need = None
        if miss is not None:
            scheduler._kvcached_prefill_miss = miss
            scheduler._kvcached_prefill_retry_budget = _SGLANG_DEMAND.prefill_retry_budget
            scheduler._kvcached_prefill_retry_reservation = _SGLANG_DEMAND.prefill_retry_reservation
        elif _SGLANG_DEMAND.prefill_tried or not getattr(scheduler, "waiting_queue", None):
            scheduler._kvcached_prefill_miss = None
            scheduler._kvcached_prefill_demand = None
            scheduler._kvcached_prefill_retry_budget = None
        elif need is None:
            need = getattr(scheduler, "_kvcached_prefill_demand",
                           getattr(scheduler, "_kvcached_prefill_miss", None))
        _sglang_end_preemption()
        try:
            _sglang_post_demand(scheduler, need or 0)
        finally:
            _SGLANG_DEMAND.hybrid_miss = None
            _SGLANG_DEMAND.allocation_miss = None


def _sglang_retry_prefill_if_backed(scheduler: Any, manager: Any) -> None:
    """Retry a known miss when backed, or probe after an admitted NO_TOKEN.

    Only without TP: each rank reads its own GPU's memory, and ranks that
    disagree on whether to try a prefill would schedule different batches.
    """
    if _sglang_parallel_size(scheduler) != 1:
        return
    miss = getattr(scheduler, "_kvcached_prefill_miss", None)
    batch = getattr(scheduler, "running_batch", None)
    # NO_TOKEN can follow a successful admission. Give the *next* waiting
    # request one native attempt; the admitted request's size is not its gate.
    # If it cannot fit, that attempt records its own miss and waits normally.
    if (getattr(scheduler, "_kvcached_prefill_retry", False)
            and batch is not None and getattr(batch, "batch_is_full", False)
            and getattr(scheduler, "waiting_queue", None)):
        scheduler._kvcached_prefill_retry = False
        batch.batch_is_full = False
        return
    if (miss and batch is not None and getattr(batch, "batch_is_full", False)
            and getattr(scheduler, "waiting_queue", None)
            and _sglang_prefill_miss_is_backed(scheduler, manager, miss)):
        batch.batch_is_full = False


def _sglang_begin_preemption(scheduler: Any, pages: int) -> None:
    """Let this round's decode retract requests until ``pages`` are free.

    The last tier of #585's reclaim: a higher priority's demand is still
    short after this pool's empty pages and prefix cache. The decode capacity
    gate then reports a miss while too few pages have emptied, so SGLang's
    own retract path picks and requeues the requests. Skipped while frees are
    grouped: retracted requests would free nothing until the group ends, and
    the gate would retract every request but one.
    """
    _SGLANG_DEMAND.preempt = None
    manager = _sglang_demand_manager(scheduler)
    if pages <= 0 or getattr(manager, "occupied_pages", None) is None:
        return
    if _frees_are_deferred(getattr(scheduler, "token_to_kv_pool_allocator", None)):
        return
    _SGLANG_DEMAND.preempt = (manager, manager.occupied_pages() - pages)


def _sglang_end_preemption() -> None:
    preempt = getattr(_SGLANG_DEMAND, "preempt", None)
    _SGLANG_DEMAND.preempt = None
    if preempt is None:
        return
    manager, _ = preempt
    try:
        group = getattr(manager, "_priority_reclaim_group", None)
        if group is not None:
            group.finish()
            return
        manager._refund_priority_reserve()
        manager.post_reclaimable_levels()
    except Exception as error:  # never fail a scheduling round
        logger.warning("Could not release KV memory for a higher priority: %s", error)


def _sglang_preemption_pending(manager: Any) -> bool:
    preempt = getattr(_SGLANG_DEMAND, "preempt", None)
    if preempt is not None:
        group = getattr(preempt[0], "_priority_reclaim_group", None)
        if group is not None:
            return any(manager is member for member in group.members) and group.pending()
    return (preempt is not None and preempt[0] is manager
            and manager.occupied_pages() > preempt[1])


def _sglang_priority_decode_miss(manager: Any, requests: Any) -> bool:
    if not _sglang_preemption_pending(manager):
        return False
    # Retraction unlocks radix prefixes without necessarily freeing their
    # pages. Reclaim that cache before asking native code for another victim.
    group = getattr(manager, "_priority_reclaim_group", None)
    members = group.members if group is not None else (manager,)
    for member in members:
        if group is not None:
            pages = -(-min(group.asks[2], group.limit) // member._memory_limit_page_bundle_bytes())
        else:
            pages = max(0, manager.occupied_pages() - _SGLANG_DEMAND.preempt[1])
        evict = getattr(member, "evict_cache_pages", None)
        if pages and evict is not None:
            evict(pages)
            member._refund_priority_reserve()
    # Native retraction aborts the last request and beam groups on a failed
    # gate. A priority ask must not turn a physically healthy batch into OOM.
    if requests is None:
        requests = getattr(_SGLANG_DEMAND, "decode_requests", None)
    retractable = (requests is not None and len(requests) > 1
                   and not any(getattr(req, "beam_group", None) is not None for req in requests))
    return retractable and _sglang_preemption_pending(manager)


def _sglang_prefill_miss_is_backed(scheduler: Any, manager: Any, miss: int) -> bool:
    budget = getattr(scheduler, "_kvcached_prefill_retry_budget", None)
    if budget is None:
        # Legacy/ignore_eos retries use the same remaining requirement we post:
        # admitted inputs are now allocated, but output reservations remain.
        demand = getattr(scheduler, "_kvcached_prefill_demand", None)
        if _sglang_dsv4_demand_allocator(scheduler) is not None:
            allocator = scheduler.token_to_kv_pool_allocator
            need = miss if demand is None else demand
            return allocator.available_size() >= need * allocator.page_size
        return manager.available_size() >= (miss if demand is None else demand)
    reservation = getattr(scheduler, "_kvcached_prefill_retry_reservation", None)
    running = getattr(getattr(scheduler, "running_batch", None), "reqs", None)
    if reservation is not None and running is not None:
        estimate, previous_offset, previous_ratio = reservation
        tracker = getattr(scheduler, "new_token_ratio_tracker", None)
        ratio = getattr(tracker, "current", getattr(scheduler, "new_token_ratio", previous_ratio))
        # Use the native estimator: decode progress and ratio decay both change
        # reservation without adding physical capacity. Do not freeze the miss
        # at its old reservation, or prefix-loop suppression can starve it.
        context = types.SimpleNamespace(new_token_ratio=ratio)
        current_offset = sum(estimate(context, req) for req in running)
        if getattr(scheduler, "is_mixed_chunk", False):
            current_offset += len(running)
        if current_offset < previous_offset:
            # A fractional reduction can cross a strict gate without reaching
            # the old rounded threshold. Let native admission decide once;
            # another rejection records the new reservation and capacity.
            return True
    if callable(budget):
        return budget()
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    cache = getattr(scheduler, "tree_cache", None)
    for available_name, evictable_name, previous in budget:
        owner = allocator
        for part in available_name.split("."):
            owner = getattr(owner, part, None)
        if callable(owner):
            current = owner()
        elif available_name == "available_size":
            page_size = max(1, int(getattr(scheduler, "page_size", 1) or 1))
            current = manager.available_size() * page_size
        else:
            continue  # Do not substitute another pool's capacity.
        evictable = getattr(cache, evictable_name, None) if evictable_name else None
        if callable(evictable):
            current += evictable()
        if current > previous:
            # This is progress, not an admission prediction. Native code checks
            # all its gates; another miss replaces the baseline.
            return True
    return False


def _sglang_has_state_cache(adder: Any) -> bool:
    if hasattr(adder, "is_hybrid_ssm_cache"):
        return bool(adder.is_hybrid_ssm_cache)
    # 1.0.1 no longer mirrors this cache property on PrefillAdder.
    return bool(adder.tree_cache.supports_mamba())


def _sglang_prefill_retry_budgets(adder: Any) -> Any:
    """Snapshot native resource budgets before a candidate temporarily pins cache."""
    memory = getattr(adder, "memory_budget", None)
    if memory is not None:
        # 0.5.21 moved the counters into the budget. Let its implementation
        # select the right cache, window and CP units before and after a miss.
        window = "remaining_window_tokens" if hasattr(type(memory), "remaining_window_tokens") else "remaining_swa"
        has_window = adder.is_hybrid_swa
        has_slots = getattr(adder, "rem_mamba_slots", None) is not None
        has_state_cache = has_slots and _sglang_has_state_cache(adder)
        state_slots = getattr(memory, "has_state_slots", False)

        def capacities():
            values = [memory.remaining_total + memory.total_offset]
            if has_window:
                values.append(getattr(memory, window) + memory.swa_offset)
            if has_slots:
                free = memory.allocator.mamba_allocator.schedulable_available_size()
                values.append(free + (memory.tree_cache.mamba_evictable_size() if has_state_cache else 0))
            elif state_slots:
                # Match fixed-pool PrefillBudget.state_slots_fit in 1.0.1.
                cache = memory.tree_cache
                free = memory.allocator.state_slots.schedulable_available_size()
                if cache.supports_mamba() and not cache.request_mamba_only:
                    free += cache.mamba_evictable_size(include_pinned=False)
                values.append(free)
            return values

        before = capacities()
        return lambda: any(now > old for now, old in zip(capacities(), before))
    remaining = getattr(adder, "rem_total_tokens", None)
    if remaining is None:
        return None  # Legacy adapters retain their block-manager retry.
    if getattr(adder, "is_all_swa", False):
        counters = ("swa_available_size", "swa_evictable_size")
    elif getattr(adder, "is_hybrid_swa", False):
        counters = ("full_available_size", "full_evictable_size")
    elif getattr(adder, "is_hybrid_ssm_cache", False):
        counters = ("available_size", "full_evictable_size")
    else:
        counters = ("available_size", "evictable_size")
    budgets: list[tuple[str, Optional[str], float]] = [
        (*counters, remaining + getattr(adder, "rem_total_token_offset", 0))]
    if getattr(adder, "is_hybrid_swa", False):
        # Ring space cannot be recovered by evicting linear SWA cache.
        swa_cache = None if getattr(adder, "_swa_req_ring", False) else "swa_evictable_size"
        budgets.append(("swa_available_size", swa_cache,
                        adder.rem_swa_tokens + adder.rem_swa_token_offset))
    if getattr(adder, "rem_mamba_slots", None) is not None:
        mamba_cache = "mamba_evictable_size" if getattr(adder, "is_hybrid_ssm_cache", False) else None
        budgets.append(("mamba_allocator.schedulable_available_size", mamba_cache,
                        adder.rem_mamba_slots))
    return budgets


def _sglang_note_unfit(need_blocks: int, allocated_overlap: int = 0) -> None:
    """Record the blocks of the round's first request that does not fit."""
    if getattr(_SGLANG_DEMAND, "open", False) and _SGLANG_DEMAND.need is None:
        _SGLANG_DEMAND.need = max(0, int(need_blocks))
        _SGLANG_DEMAND.need_overlap = max(0, allocated_overlap)


def _sglang_request_state(scheduler: Any) -> Any:
    return getattr(getattr(scheduler, "req_to_token_pool", None),
                   "_kvcached_dsv4_request_state", None)


def _sglang_demand_manager(scheduler: Any) -> Any:
    """The token pool's manager, which posts demand on this rank's GPU.

    Ordinary composites use their full-attention manager. Native DSV4 uses
    a backing manager for reclamation and combines the backings' demand in
    bytes. A pipeline posts nothing.
    """
    if pipeline_stages() > 1:
        return None
    native = _sglang_dsv4_demand_allocator(scheduler)
    managers = _token_kv_managers(native) if native is not None else _sglang_budget_managers(scheduler)
    manager = managers[0] if managers else None
    return manager if getattr(manager, "post_demand", None) is not None else None


def _sglang_post_demand(scheduler: Any, unfit_blocks: int) -> None:
    """Post the round's need: what it allocated, including blocks freed by
    evicting the radix cache, plus what did not fit."""
    manager = _sglang_demand_manager(scheduler)
    if manager is None:
        return
    try:
        native = _sglang_dsv4_demand_allocator(scheduler)
        if native is not None:
            _sglang_post_dsv4_demand(scheduler, native, unfit_blocks)
            return
        allocated = manager.take_step_alloc_blocks()
        # A prefill miss includes inputs already admitted in the same pass.
        # Count their allocation once, keeping output reservations and slack.
        overlap = min(allocated, getattr(_SGLANG_DEMAND, "need_overlap", 0))
        need = allocated + max(0, unfit_blocks) - overlap
        miss = getattr(_SGLANG_DEMAND, "prefill_miss", None)
        if miss is not None:
            scheduler._kvcached_prefill_demand = miss - min(
                allocated, getattr(_SGLANG_DEMAND, "prefill_input_blocks", 0))
        backing = getattr(manager, "_block_backing", None)
        if backing is None:
            pages = manager.demand_pages(need)
            joint = getattr(_SGLANG_DEMAND, "hybrid_miss", None)
            if joint is None:
                manager.post_demand(pages)
            else:
                # A successful batch owns its slots. On a late miss, price the
                # requeued requests after unwind to exclude slots they still own.
                hybrid, req, requeued = joint
                slots = sum(hybrid.pending_slots(item) for item in requeued)
                if req is not None:
                    slots += hybrid.pending_slots(req) + getattr(req, "mamba_host_hit_length", 0)
                extra = hybrid.mamba.demand_pages(slots) * hybrid.mamba._memory_limit_page_bundle_bytes()
                manager.post_demand(pages, extra_bytes=extra)
        else:
            failed = native_prefill_allocation_miss()
            if failed is not None and (failed.pool is not manager or failed.unit not in ("pages", "tokens")):
                failed = None
            prefill_need = allocated + scheduler._kvcached_prefill_demand if miss is not None else 0
            backing.post_demand(need, allocated=allocated, failed=failed, prefill_need=prefill_need)
        post_levels = getattr(manager, "post_reclaimable_levels", None)
        if post_levels is not None:
            post_levels()
    except Exception as error:  # never fail a scheduling round
        logger.warning("Could not post KV demand: %s", error)


def _sglang_post_dsv4_demand(scheduler: Any, allocator: Any, unfit_blocks: int) -> None:
    # Admission uses native token pages; these managers allocate physical pages.
    # Read the waiting request too: coordinated admission owns its own native
    # gates and does not use PrefillAdderDemandPatch's resource reads.
    overlap = getattr(_SGLANG_DEMAND, "need_overlap", 0)
    need = max(0, unfit_blocks - overlap)
    queue = getattr(scheduler, "waiting_queue", ())
    waiting = queue[0] if queue else getattr(scheduler, "chunked_req", None)
    if waiting is not None:
        tokens = _sglang_request_need_tokens(waiting)
        need = max(need, -(-tokens // allocator.page_size))
    miss = getattr(_SGLANG_DEMAND, "prefill_miss", None)
    if miss is not None:
        scheduler._kvcached_prefill_demand = max(
            0, miss - getattr(_SGLANG_DEMAND, "prefill_input_blocks", 0))
    demands = allocator._kvcached_backing_demand(need)
    request_state = _sglang_request_state(scheduler)
    if request_state is not None:
        candidates = list(queue)
        chunked = getattr(scheduler, "chunked_req", None)
        if chunked is not None and all(chunked is not request for request in candidates):
            candidates.append(chunked)
        pending = getattr(getattr(scheduler, "beam_coordinator", None), "pending_member_rows", None)
        rows = pending(getattr(scheduler, "running_batch", None)) if callable(pending) else 0
        for request in candidates:
            if getattr(getattr(request, "kv", None), "req_pool_idx", None) is None:
                rows += max(1, getattr(getattr(request, "beam_group", None), "beam_width", 1))
        demands += request_state.backing_demand(rows)
    total_bytes = 0
    for manager, physical in demands:
        allocated = manager.take_step_alloc_blocks()
        total_bytes += (manager.demand_pages(allocated + physical)
                        * manager._memory_limit_page_bundle_bytes())
        manager.post_reclaimable_levels()
    # Every backing belongs to the rank-local instance. The native demand
    # field is instance-wide, so publishing each pool would overwrite peers.
    # Sum byte costs (including different layer counts) and publish once.
    if demands and total_bytes != getattr(allocator, "_kvcached_posted_demand_bytes", 0):
        from kvcached.vmm_ops import set_kv_demand

        set_kv_demand(total_bytes, demands[0][0].group_id)
        allocator._kvcached_posted_demand_bytes = total_bytes


def _sglang_prefill_input_blocks(adder: Any, page_size: int) -> int:
    """New input blocks already included in this adder's total-token offset."""
    return _sglang_extend_blocks(getattr(adder, "can_run_list", ()), page_size)


def _sglang_extend_blocks(requests: Sequence[Any], page_size: int) -> int:
    blocks = 0
    for req in requests:
        if getattr(req, "extend_end", None) is not None:  # 0.5.22+
            start, end = req.prefix_len, req.extend_end
        elif (extend_range := getattr(req, "extend_range", None)) is not None:
            start, end = extend_range.start, extend_range.end
        else:
            start = len(getattr(req, "prefix_indices", ()))
            end = start + int(getattr(req, "extend_input_len", 0))
        # A partial prefix page is already backed. Keep the native page
        # rounding/overhead budget that does not allocate another block.
        blocks += max(0, -(-end // page_size) - -(-start // page_size))
    return blocks


def _sglang_request_need_tokens(req: Any) -> int:
    """Tokens a waiting request asks the prefill budget for (input + output)."""
    fill = getattr(req, "full_untruncated_fill_ids", None)
    if fill is None:
        fill = getattr(req, "fill_ids", None) or getattr(req, "origin_input_ids", ()) or ()
    prefix_len = getattr(req, "prefix_len", None)
    if prefix_len is None:
        prefix = getattr(req, "prefix_indices", None)
        prefix_len = len(prefix) if prefix is not None else 0
    params = getattr(req, "sampling_params", None)
    max_new = max(0, int(getattr(params, "max_new_tokens", 0) or 0)
                  - len(getattr(req, "output_ids", ()) or ()))
    try:
        CLIP_MAX_NEW_TOKENS = admission_module().CLIP_MAX_NEW_TOKENS
    except Exception:
        CLIP_MAX_NEW_TOKENS = 4096
    return max(0, len(fill) - prefix_len) + min(
        max_new, int(CLIP_MAX_NEW_TOKENS))


def _sglang_prefill_token_charge(adder: Any, req: Any, page_size: int) -> int:
    if hasattr(adder, "_prefill_charge"):
        # 1.0 prices beam decode and request rows in tokens, state slots separately.
        tokens, _ = adder._prefill_charge(req)
        return tokens
    tokens = _sglang_request_need_tokens(req) + getattr(adder, "per_req_token_overhead", page_size)
    if hasattr(adder, "_request_slot_reserve_for_req"):
        # 0.5.22/23 include the state loaded with the host prefix.
        return (tokens + adder._request_slot_reserve_for_req(req)
                + adder._mamba_gap_budget_for_req(req, include_host_hit=True))
    gap = getattr(adder, "_mamba_gap_budget_for_req", None)
    return tokens + (max(0, int(gap(req))) if gap else 0)


def _sglang_capacity_miss(owner: Any, need_size: Any, unit: str,
                          pool: Any) -> None:
    """Report that the kvcached pool behind ``owner`` cannot back a request.

    Returns None outside the batch allocation window (the native allocator
    contract, #545) and raises ``KVCachePoolExhausted`` inside it. The
    manager returns None only for a capacity shortfall; its contract
    violations and native fatal errors raise on their own and never reach
    this call, which keeps the translation as narrow as the vLLM one (#453,
    #511). Preserve the native units for the consumer that owns this pool.
    """
    requests = getattr(_SGLANG_BATCH_ALLOCATION, "requests", ())
    if (requests and getattr(_SGLANG_DEMAND, "open", False)
            and native_prefill_allocation_miss() is None):
        _SGLANG_DEMAND.allocation_miss = _PrefillAllocationMiss(pool, need_size, unit, tuple(requests))
    if not getattr(_SGLANG_BATCH_ALLOCATION, "active", False):
        return None
    try:
        available: Any = pool.available_size()
    except Exception:
        available = "unknown"
    raise KVCachePoolExhausted(
        f"{type(owner).__name__} cannot back {need_size} {unit}; "
        f"available={available}")


def _sglang_reserve_decode_capacity(allocator: Any, tree_cache: Any,
                                    num_tokens: int, need_blocks: int,
                                    packed: bool = False, requests: Any = None) -> bool:
    """Decode capacity gate for the elastic allocators (SGLang 0.5.19+).

    ``ScheduleBatch.check_decode_mem`` asks the allocator whether the next
    decode step fits, and a False answer takes the native retract path. The
    native gate evicts and compares ``available_size()``. Under kvcached that
    count is a snapshot of device-wide free memory, so the allocation that
    follows can still run out of physical pages, and a miss there is fatal
    (``prepare_for_decode`` has already advanced the penalizer state, so it
    cannot simply run again). Reserve the step's blocks here instead:
    ``KVCacheManager.alloc`` serves reserved blocks first, so the following
    ``alloc_for_decode`` cannot run out of pages inside this process, and a
    shortfall surfaces where the scheduler retracts. Since that allocation
    takes the reserved blocks as they are, they are placed the way it would
    place them: ``packed`` for an allocator that decodes with
    ``alloc_packed``.

    Under TP every rank reserves from its own pool, so the verdict is agreed
    with the ranks sharing the queue: one short rank retracts everywhere. A
    rank that reserved keeps its blocks, and the retract loop's next gate
    re-reserves the same set.
    """
    if _sglang_priority_decode_miss(allocator.kvcached_allocator, requests):
        # A higher priority waits for pages only running requests hold.
        return not _sglang_group_capacity_miss(True)
    evict = getattr(allocator, "evict_to_free_tokens", None)
    if evict is not None:
        evict(tree_cache, num_tokens)
    manager = allocator.kvcached_allocator
    backing = getattr(manager, "_block_backing", None)
    reserve = backing.reserve_decode if backing is not None else manager.try_to_reserve
    local_miss = need_blocks > 0 and not bool(reserve(need_blocks, packed=packed))
    if local_miss:
        _sglang_note_unfit(need_blocks)
    return not _sglang_group_capacity_miss(local_miss)


class SGLangPrefillCapacityMiss(KVCachePoolExhausted):
    """A prefill batch could not be backed and its allocations are released.

    Raised by the ``alloc_for_extend`` wrapper after it returned the request
    rows, Mamba slots and ping-pong slots the call handed out. The scheduler
    wrapper catches it, releases the admission state and returns the requests
    to the waiting queue.
    """

    def __init__(self, batch: Any, cause: KVCachePoolExhausted) -> None:
        super().__init__(str(cause))
        self.batch = batch


def _prefill_entry_state(req: Any) -> Tuple[Any, bool, bool, bool, Tuple[Any, Any]]:
    """What a request holds when ``alloc_for_extend`` starts."""
    kv = req.kv
    return (req, kv.holds_kv, kv.holds_mamba,
            kv.mamba_ping_pong_track_buffer is not None,
            (getattr(kv, "kv_allocated_len", None),
             getattr(kv, "kv_committed_len", None)))


def _release_prefill_allocations(
    pool: Any, held: Sequence[Tuple[Any, bool, bool, bool, Tuple[Any, Any]]]
) -> None:
    """Return what ``alloc_for_extend`` handed out to the requests.

    ``HybridReqToTokenPool.alloc`` binds request rows to every fresh request
    first and then walks the requests for a Mamba slot and the ping-pong
    slots, so a miss leaves rows and some slots bound to requests that will
    not run. Only state absent at entry is released: a chunked continuation
    keeps the row and the slot it brought into the batch. A call that ran to
    the end, on a rank whose peer missed, also wrote the request's KV
    lengths; they go back to their entry values.
    """
    mamba_allocator = getattr(pool, "mamba_allocator", None)
    for req, had_row, had_mamba, had_ping_pong, kv_lens in held:
        kv = req.kv
        allocated_len, committed_len = kv_lens
        if allocated_len is not None:
            kv.kv_allocated_len = allocated_len
        if committed_len is not None:
            kv.kv_committed_len = committed_len
        buffer = kv.mamba_ping_pong_track_buffer
        if (not had_ping_pong and buffer is not None
                and mamba_allocator is not None):
            mamba_allocator.free(buffer[buffer != -1])
            kv.mamba_ping_pong_track_buffer = None
            if hasattr(kv, "mamba_ping_pong_empty"):
                kv.mamba_ping_pong_empty = None
            kv.mamba_next_track_idx = None
            kv.mamba_last_track_idx = None
        if not had_mamba and kv.holds_mamba and mamba_allocator is not None:
            mamba_allocator.free(kv.mamba_pool_idx.unsqueeze(0))
            kv.mamba_pool_idx = None
            kv.mamba_needs_clear = False
        if not had_row and kv.holds_kv:
            pool.free(req)


def _unwind_prefill_admission(scheduler: Any, batch: Any, chunked_before: Any,
                              running_batch: Any) -> List[Any]:
    """Release the admission state of a prefill batch that will not run.

    Mirrors what the scheduler does for a candidate it did not add (the
    Mamba revert at the end of its admission loop) plus the tree lock the
    adder took at commit. A chunked continuation is not a candidate: it stays
    the scheduler's chunked request, parked with nothing new to cache, and
    the next round re-admits it the way the hybrid SWA early return does.
    Returns the requests placed back at the head of the waiting queue.
    """
    tree_cache = scheduler.tree_cache
    mamba_allocator = getattr(scheduler.req_to_token_pool, "mamba_allocator", None)
    requeue: List[Any] = []
    for req in batch.reqs:
        if req is chunked_before:
            if hasattr(req, "extend_end"):
                req.extend_end = req.prefix_len
            else:
                prefix_len = len(req.prefix_indices)
                req.set_extend_range(prefix_len, prefix_len)
            continue
        if hasattr(req, "lock"):
            # 0.5.22+ binds the locked node and component receipts together.
            tree_cache.unlock(req.lock)
            req.lock = None
        else:
            receipt = getattr(req, "lock_receipt", None)
            if receipt is None:
                tree_cache.dec_lock_ref(req.last_node)
            else:
                tree_cache.dec_lock_ref(req.last_node, receipt)
                req.lock_receipt = type(receipt)()
        kv = req.kv
        kv.mamba_cow_src_index = None
        kv.mamba_needs_clear = False
        if (kv.holds_mamba and not getattr(req, "session", None)
                and mamba_allocator is not None):
            mamba_allocator.free(kv.mamba_pool_idx.unsqueeze(-1))
            kv.mamba_pool_idx = None
        requeue.append(req)
    if hasattr(scheduler, "chunked_reqs"):
        from sglang.srt.managers.scheduler_components.request_list import move

        # Since 1.0.0, each request has one owner (waiting, launched or
        # chunked). Move it through the same lists native admission used.
        move(requeue, scheduler.waiting_queue, at=0)
        if chunked_before is not None and chunked_before not in scheduler.chunked_reqs:
            move([chunked_before], scheduler.chunked_reqs)
    else:
        chunked_after = scheduler.chunked_req
        if chunked_after is not None:
            chunked_after.inflight_middle_chunks -= 1
        scheduler.chunked_req = chunked_before
        scheduler.waiting_queue[0:0] = requeue
    if running_batch is not None:
        running_batch.batch_is_full = False
    return requeue


@contextlib.contextmanager
def _sglang_prefill_request_cap(cap: Optional[int]):
    """Cap the requests the next ``PrefillAdder`` admits.

    ``prefill_max_requests`` is read from the schedule config bag when the
    adder is built, and the bag offers a scoped override for a window where
    one caller's value differs from the process's. A user-set value stays
    the ceiling.
    """
    override = None
    if cap is not None:
        try:
            from sglang.srt.runtime_context import get_schedule

            schedule = get_schedule()
            current = getattr(schedule, "prefill_max_requests", None)
            value = cap if current is None else min(int(current), cap)
            override = schedule.override(prefill_max_requests=value)
        except Exception as exc:
            logger.debug("prefill request cap unavailable: %r", exc)
            override = None
    if override is None:
        yield
        return
    with override:
        yield


def _reduce_sglang_world_min_bytes(torch: Any, local_bytes: int) -> int:
    """Return one capacity shared by every rank in the SGLang world group."""
    from sglang.srt.distributed.parallel_state import get_world_group

    world_group = get_world_group()
    if int(world_group.world_size) <= 1:
        return local_bytes

    capacity = torch.tensor(local_bytes, dtype=torch.int64)
    torch.distributed.all_reduce(
        capacity,
        op=torch.distributed.ReduceOp.MIN,
        group=world_group.cpu_group,
    )
    return int(capacity.item())


def _import_sglang_allocator_kernels() -> types.ModuleType:
    try:
        from sglang.kernels.ops.memory import allocator as allocator_kernels

        return allocator_kernels
    except ModuleNotFoundError as exc:
        if exc.name is None or not exc.name.startswith("sglang.kernels"):
            raise

    from sglang.srt.mem_cache.triton_ops import allocator as allocator_kernels

    return allocator_kernels


class _SGLangVirtualKVCapacityPatchBase(VersionAwarePatch, BasePatch):
    """Keep SGLang's logical KV capacity independent of peer processes."""

    library = "sglang"
    patch_name = "virtual_kv_capacity"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_profile_available_bytes(target_module)

    def _get_mem_fraction_static(self, owner: Any) -> float:
        raise NotImplementedError

    def _handle_max_mamba_cache(self, owner: Any, capacity_gib: float) -> float:
        raise NotImplementedError

    def _adjust_logical_budget(
        self, *, owner: Any, total_memory: int, logical_budget: int
    ) -> int:
        return logical_budget

    @version_range(SGLANG_ALL_RANGE)
    def patch_profile_available_bytes(self, target_module: types.ModuleType) -> bool:
        target_class = self._get_target_class(target_module)
        if target_class is None:
            return False

        original_profile = getattr(target_class, "_profile_available_bytes", None)
        if original_profile is None:
            self.logger.warning(
                "SGLang %s does not expose _profile_available_bytes",
                self.target_class,
            )
            return False
        if self._is_already_patched(original_profile, "virtual_kv_capacity"):
            return True

        @functools.wraps(original_profile)
        def _patched_profile_available_bytes(owner, pre_model_load_memory: int) -> int:
            if not enable_kvcached() or not _is_supported_gpu_device(owner.device):
                return original_profile(owner, pre_model_load_memory)
            # The resident DSA builder can delegate back to eager native
            # storage. Size that pool against the memory actually free.
            native_dsa = getattr(owner, "_kvcached_use_native_dsa", None)
            if native_dsa is not None and native_dsa():
                return original_profile(owner, pre_model_load_memory)

            if getattr(owner, "post_capture_kv_active", False):
                raise RuntimeError(
                    "SGLang post-capture KV sizing is not supported with "
                    "kvcached elastic pools"
                )

            import torch

            native_mamba = (
                owner.mambaish_config is not None and _sglang_pd_mamba_uses_native_storage()
            )
            query_error = None
            try:
                total_memory = int(
                    torch.cuda.get_device_properties(owner.gpu_id).total_memory
                )
                mem_fraction_static = self._get_mem_fraction_static(owner)
                logical_budget = math.ceil(total_memory * mem_fraction_static)
                logical_budget = self._adjust_logical_budget(
                    owner=owner,
                    total_memory=total_memory,
                    logical_budget=logical_budget,
                )
                process_local_reserved = int(
                    torch.cuda.memory_reserved(owner.gpu_id)
                )
                local_available_bytes = logical_budget - process_local_reserved
                local_mamba_bytes = local_available_bytes
                if native_mamba:
                    # PD creates a dense Mamba pool up front. Size it using
                    # driver-free memory and SGLang's startup reservations.
                    free_memory, _ = torch.cuda.mem_get_info(owner.gpu_id)
                    reserved_gib = pre_model_load_memory * (1 - mem_fraction_static)
                    mm_reservation = getattr(target_module, "mm_runtime_reservation_gb", None)
                    if mm_reservation is not None:
                        get_mm = getattr(target_module, "get_mm", None)
                        mm_config = get_mm() if get_mm is not None else owner.server_args
                        reserved_gib += mm_reservation(
                            is_multimodal=owner.model_config.is_multimodal,
                            mm_feature_transport=mm_config.mm_feature_transport,
                        )
                    local_mamba_bytes = int(free_memory) - math.ceil(reserved_gib * BYTES_PER_GB)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                query_error = exc
                total_memory = 0
                logical_budget = 0
                process_local_reserved = 0
                local_available_bytes = _CAPACITY_QUERY_FAILED
                local_mamba_bytes = _CAPACITY_QUERY_FAILED

            try:
                available_bytes = _reduce_sglang_world_min_bytes(
                    torch, local_available_bytes
                )
                mamba_budget_bytes = available_bytes
                if native_mamba and available_bytes != _CAPACITY_QUERY_FAILED:
                    mamba_budget_bytes = min(
                        available_bytes, _reduce_sglang_world_min_bytes(torch, local_mamba_bytes)
                    )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Unable to synchronize SGLang virtual KV capacity; "
                    "falling back to SGLang profiling: %s",
                    exc,
                )
                return original_profile(owner, pre_model_load_memory)

            if available_bytes == _CAPACITY_QUERY_FAILED:
                logger.warning(
                    "Unable to derive stable SGLang virtual KV capacity on "
                    "at least one rank; falling back to SGLang profiling: %s",
                    query_error or "peer rank query failed",
                )
                return original_profile(owner, pre_model_load_memory)

            if owner.mambaish_config is not None:
                remaining_bytes = int(
                    self._handle_max_mamba_cache(owner, mamba_budget_bytes / BYTES_PER_GB)
                    * BYTES_PER_GB
                )
                # Deduct the Mamba allocation from the logical attention KV budget.
                available_bytes -= mamba_budget_bytes - remaining_bytes

            logger.info(
                "Using kvcached process-local KV capacity for SGLang: "
                "budget=%d bytes, pytorch_reserved=%d bytes, "
                "world_min_available=%d bytes (device_total=%d, "
                "mem_fraction_static=%.4f)",
                logical_budget,
                process_local_reserved,
                available_bytes,
                total_memory,
                mem_fraction_static,
            )
            return available_bytes

        self._mark_as_patched(_patched_profile_available_bytes, "virtual_kv_capacity")
        target_class._profile_available_bytes = _patched_profile_available_bytes
        return True


def _reject_foreign_paged_allocator(platform: Any) -> None:
    """Refuse a platform's own paged allocator over kvcached pools.

    SGLang builds the paged allocator from ``get_paged_allocator_cls()`` when
    the platform returns a class, which bypasses the elastic allocator. The
    pool still maps pages on demand, so that allocator would hand out IDs
    with no physical page behind them. Only kvcached's native allocator may
    come from the hook. Before 1.0.0 the base hook raises NotImplementedError.
    """
    getter = getattr(platform, "get_paged_allocator_cls", None)
    if getter is None:
        return
    try:
        allocator_cls = getter()
    except NotImplementedError:
        return
    if allocator_cls is None:
        return
    from kvcached.integration.sglang.native.allocator import NativeBackedPagedAllocatorMixin

    if isinstance(allocator_cls, type) and issubclass(
            allocator_cls, NativeBackedPagedAllocatorMixin):
        return
    name = getattr(allocator_cls, "__qualname__", repr(allocator_cls))
    raise RuntimeError(
        f"SGLang platform {type(platform).__name__} supplies its own paged "
        f"allocator ({name}), which cannot allocate from kvcached pools; "
        "disable kvcached or use a platform that keeps SGLang's paged allocator"
    )


class SGLangVirtualKVCapacityPatch(_SGLangVirtualKVCapacityPatchBase):
    target_module = "sglang.srt.mem_cache.kv_cache_configurator"
    target_class = "KVCacheConfigurator"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not super().apply(target_module):
            return False
        return self.patch_configure(target_module)

    def patch_configure(self, target_module: types.ModuleType) -> bool:
        target_class = self._get_target_class(target_module)
        original = getattr(target_class, "configure", None)
        if original is None:
            self.logger.warning("SGLang KVCacheConfigurator does not expose configure")
            return False
        if self._is_already_patched(original, "elastic_pool_modes"):
            return True

        @functools.wraps(original)
        def configure(owner, *args, **kwargs):
            if enable_kvcached() and _is_supported_gpu_device(owner.device):
                # Draft workers can reuse a budget and skip the profiling hook.
                if getattr(owner, "post_capture_kv_active", False):
                    raise RuntimeError(
                        "SGLang post-capture KV sizing is not supported with "
                        "kvcached elastic pools"
                    )
                # Follow the native source of truth across the runtime-context move.
                get_memory = getattr(target_module, "get_memory", None)
                memory = get_memory() if get_memory is not None else owner.server_args
                if memory.enable_unified_memory:
                    raise RuntimeError(
                        "SGLang unified memory is not supported with kvcached "
                        "elastic pools; disable --enable-unified-memory"
                    )
                _reject_foreign_paged_allocator(
                    getattr(target_module, "current_platform", None))
            return original(owner, *args, **kwargs)

        self._mark_as_patched(configure, "elastic_pool_modes")
        target_class.configure = configure
        return True

    def _get_mem_fraction_static(self, configurator: Any) -> float:
        # SGLang 0.5.17 moved the resolved value into the runtime-context
        # schedule bag: KVCacheConfigurator's own sizing reads
        # get_schedule().mem_fraction_static from 0.5.17 on, while
        # configurator.server_args keeps the raw CLI value, which is None
        # whenever --mem-fraction-static is not passed (and the unscaled
        # number when it is). Reading server_args there made float(None)
        # raise and the hook silently fall back to native profiling on
        # every 0.5.17+ serve (#509 validation finding). Read the same
        # source the configurator reads, detected by presence rather than
        # version; 0.5.16 has no runtime_context and resolves the value
        # onto server_args.
        try:
            from sglang.srt.runtime_context import get_schedule
        except ImportError:
            return float(configurator.server_args.mem_fraction_static)
        return float(get_schedule().mem_fraction_static)

    def _handle_max_mamba_cache(
        self, configurator: Any, capacity_gib: float
    ) -> float:
        return configurator._handle_max_mamba_cache(capacity_gib)


class SGLangLegacyVirtualKVCapacityPatch(_SGLangVirtualKVCapacityPatchBase):
    target_module = "sglang.srt.model_executor.model_runner"
    target_class = "ModelRunner"

    def _get_mem_fraction_static(self, runner: Any) -> float:
        return float(runner.mem_fraction_static)

    def _handle_max_mamba_cache(self, runner: Any, capacity_gib: float) -> float:
        return runner.handle_max_mamba_cache(capacity_gib)


class _ElasticAllocatorCPUCopy:
    """Delegate decode retraction to the pool, as SGLang's concrete allocators do."""

    _kvcache: Any

    # Forward only the arguments supplied by this SGLang version. Older pools
    # take mamba_indices but do not accept req_pool_index.
    def get_cpu_copy(self, indices, *args, **kwargs):
        return self._kvcache.get_cpu_copy(indices, *args, **kwargs)

    def load_cpu_copy(self, kv_cache_cpu, indices, *args, **kwargs):
        return self._kvcache.load_cpu_copy(kv_cache_cpu, indices, *args, **kwargs)


class ElasticAllocatorPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticTokenToKVPoolAllocator into SGLang's allocator module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.allocator"
    patch_name = "elastic_allocator"

    def apply(self, alloc_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_allocator(alloc_mod)
        if success:
            success &= self.alias_allocator_to_elastic(alloc_mod)

        # Also inject and alias the paged variant for page_size > 1
        paged_success = self.inject_elastic_paged_allocator(alloc_mod)
        if paged_success:
            paged_success &= self.alias_paged_allocator_to_elastic(alloc_mod)
        success &= paged_success

        if success:
            logger.info(
                "Elastic allocators patched (TokenToKVPool + PagedTokenToKVPool)"
            )

        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_allocator(self, alloc_mod: types.ModuleType) -> bool:
        """Inject ElasticTokenToKVPoolAllocator"""
        if hasattr(alloc_mod, "ElasticTokenToKVPoolAllocator"):
            self.logger.debug("ElasticTokenToKVPoolAllocator already exists")
            return True

        try:
            import torch

            BaseTokenToKVPoolAllocator = getattr(alloc_mod, "BaseTokenToKVPoolAllocator")
            # Captured before alias_allocator_to_elastic() rebinds the name,
            # so it is the native class even on re-entry.
            native_token_allocator = getattr(alloc_mod, "TokenToKVPoolAllocator", None)
            sglang_version = self.version_manager.detect_version(self.library)
            needs_page_lists = (
                sglang_version is not None and VersionRange("<0.5.16").contains(sglang_version)
            )

            class ElasticTokenToKVPoolAllocator(
                _ElasticAllocatorCPUCopy,
                BaseTokenToKVPoolAllocator,  # type: ignore[misc, valid-type]
                metaclass=_ElasticAllocatorMeta,
            ):
                _native_allocator_cls = native_token_allocator

                def __new__(cls, size=None, dtype=None, device=None, kvcache=None,
                            *args, **kwargs):
                    if (cls._native_allocator_cls is not None
                            and _sglang_pool_has_zero_attention_layers(kvcache)):
                        # Zero-layer attention pool (e.g. pure Mamba2):
                        # no KV memory exists for kvcached to manage, so
                        # serve the exact native allocator over the
                        # phantom token slots. Python skips our __init__
                        # for the foreign instance.
                        logger.info(
                            "[kvcached] zero attention layers; using the "
                            "native TokenToKVPoolAllocator for this pool")
                        allocator = cls._native_allocator_cls(
                            size, dtype, device, kvcache, *args, **kwargs)
                        allocator._kvcached_zero_attention = True
                        return allocator
                    return super().__new__(cls)

                def __init__(self, size: int, dtype, device: str, kvcache, *args, **kwargs) -> None:
                    super().__init__(size, 1, dtype, device, kvcache, *args, **kwargs)
                    if not hasattr(kvcache, "kvcached_allocator"):
                        raise ValueError("ElasticTokenToKVPoolAllocator requires elastic MHA pool")
                    if not _is_supported_gpu_device(device):
                        raise ValueError(
                            "ElasticTokenToKVPoolAllocator only supports GPU "
                            "devices (cuda/hip)"
                        )
                    self.kvcached_allocator = kvcache.kvcached_allocator
                    # SGLang >=0.5.16 skips page-level diagnostics for None.
                    # Older checkers need empty lists, which can stay on CPU.
                    if needs_page_lists:
                        self.free_pages = torch.empty((0,), dtype=torch.int64, device="cpu")
                        self.release_pages = torch.empty((0,), dtype=torch.int64, device="cpu")
                    logger.info(
                        f"[kvcached] ElasticTokenToKVPoolAllocator in use: size={size} "
                        "(page_size=1 path)"
                    )

                def available_size(self):
                    # Cap at the pool's token capacity.  KVCacheManager
                    # internally manages size+1 blocks (the extra slot is
                    # the null/padding block) and considers physical GPU
                    # memory availability, so its reported available_size
                    # can slightly exceed the pool's declared size.
                    # SGLang's SWATokenToKVPoolAllocator asserts
                    # available <= size.
                    return min(_sglang_budget_available(self.kvcached_allocator),
                               self.size)

                def alloc(self, need_size: int):
                    indices = self.kvcached_allocator.alloc(need_size)
                    if indices is None:
                        return _sglang_capacity_miss(
                            self, need_size, "tokens", self.kvcached_allocator)
                    _sglang_journal_blocks(self.kvcached_allocator, indices)
                    return torch.tensor(indices, dtype=torch.int64, device=self.device)

                def check_decode_capacity(self, *, num_tokens: int,
                                          tree_cache: Any,
                                          requests: Any = None,
                                          spec_algorithm: Any = None) -> bool:
                    if pipeline_stages() > 1:
                        if requests is None and spec_algorithm is None:
                            # SGLang 0.5.19's native gate accepts only these arguments.
                            return super().check_decode_capacity(
                                num_tokens=num_tokens, tree_cache=tree_cache)
                        return super().check_decode_capacity(
                            num_tokens=num_tokens, tree_cache=tree_cache,
                            requests=requests, spec_algorithm=spec_algorithm)
                    return _sglang_reserve_decode_capacity(
                        self, tree_cache, num_tokens, need_blocks=num_tokens,
                        requests=requests)

                def free(self, free_index):
                    if _sglang_free_immediately(self):
                        try:
                            indices: list[int] = free_index.cpu().numpy().tolist()
                        except Exception:
                            indices = list(free_index)
                        return _sglang_free_blocks(self.kvcached_allocator, indices)
                    else:
                        self.free_group.append(
                            _sglang_free_group_copy(self, free_index)
                        )

                def free_page_ids(self, page_ids):
                    # SGLang 0.5.20's SWA composite frees sub-allocator pages
                    # through free_page_ids().  With page_size == 1 page ids
                    # are token ids, mirroring the native token allocator.
                    if page_ids.numel() == 0:
                        return
                    self.free(page_ids)

                def clear(self):
                    if hasattr(self, "kvcached_allocator"):
                        self.kvcached_allocator.clear()
                    _sglang_reset_free_group(self)

            setattr(alloc_mod, "ElasticTokenToKVPoolAllocator", ElasticTokenToKVPoolAllocator)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticTokenToKVPoolAllocator: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_allocator_to_elastic(self, alloc_mod: types.ModuleType) -> bool:
        """Alias TokenToKVPoolAllocator to ElasticTokenToKVPoolAllocator"""
        if self._is_already_patched(alloc_mod, "__kvcached_allocator_aliased__"):
            return True

        try:
            ElasticTokenToKVPoolAllocator = getattr(alloc_mod, "ElasticTokenToKVPoolAllocator")
            if ElasticTokenToKVPoolAllocator is None:
                return False
            alloc_mod.TokenToKVPoolAllocator = ElasticTokenToKVPoolAllocator  # type: ignore
            self._mark_as_patched(alloc_mod, "__kvcached_allocator_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias allocator to elastic one: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_paged_allocator(self, alloc_mod: types.ModuleType) -> bool:
        """Inject ElasticPagedTokenToKVPoolAllocator for page_size > 1"""
        if hasattr(alloc_mod, "ElasticPagedTokenToKVPoolAllocator"):
            self.logger.debug("ElasticPagedTokenToKVPoolAllocator already exists")
            return True

        try:
            import torch

            BaseTokenToKVPoolAllocator = getattr(alloc_mod, "BaseTokenToKVPoolAllocator")
            # Captured before alias_paged_allocator_to_elastic() rebinds the
            # name, so it is the native class even on re-entry.
            native_paged_allocator = getattr(
                alloc_mod, "PagedTokenToKVPoolAllocator", None)
            kernels = _import_sglang_allocator_kernels()
            alloc_extend_kernel = kernels.alloc_extend_kernel
            alloc_decode_kernel = kernels.alloc_decode_kernel
            # Fixed-width scans in newer SGLang kernels no longer take bs_upper.
            extend_needs_bs = "bs_upper" in getattr(alloc_extend_kernel, "arg_names", ("bs_upper",))
            decode_needs_bs = "bs_upper" in getattr(alloc_decode_kernel, "arg_names", ("bs_upper",))

            from sglang.srt.utils import next_power_of_2

            try:
                from sglang.srt.mem_cache.utils import get_num_new_pages
            except ImportError:
                from sglang.srt.utils import get_num_new_pages

            class ElasticPagedTokenToKVPoolAllocator(
                _ElasticAllocatorCPUCopy,
                BaseTokenToKVPoolAllocator,  # type: ignore[misc, valid-type]
                metaclass=_ElasticAllocatorMeta,
            ):
                _native_allocator_cls = native_paged_allocator

                def __new__(cls, size=None, page_size=None, dtype=None,
                            device=None, kvcache=None, *args, **kwargs):
                    if (cls._native_allocator_cls is not None
                            and (getattr(kvcache, "_kvcached_dsa_native_allocator", False) is True
                                 or getattr(kvcache, "needs_paged_swa_allocator", None) is False)):
                        return cls._native_allocator_cls(
                            size, page_size, dtype, device, kvcache, *args, **kwargs)
                    if (getattr(kvcache, "use_dsa", False) is True
                            and getattr(kvcache, "kvcached_allocator", None) is not None):
                        from kvcached.integration.sglang.native.dsa import native_dsa_allocator_cls

                        return native_dsa_allocator_cls()(
                            size, page_size, dtype, device, kvcache, *args, **kwargs)
                    backing = getattr(kvcache, "_kvcached_dsa_mla_backing", None)
                    if backing is not None:
                        from kvcached.integration.sglang.dsa_allocator import (
                            DSAPagedTokenToKVPoolAllocator,
                        )

                        return DSAPagedTokenToKVPoolAllocator(
                            size, page_size, dtype, device, kvcache, *args, backing=backing,
                            index_backing=getattr(kvcache, "_kvcached_dsa_index_backing", None), **kwargs)
                    if (cls._native_allocator_cls is not None
                            and _sglang_pool_has_zero_attention_layers(kvcache)):
                        # Zero-layer attention pool (e.g. pure Mamba2):
                        # no KV memory exists for kvcached to manage, so
                        # serve the exact native allocator over the
                        # phantom token slots. Python skips our __init__
                        # for the foreign instance.
                        logger.info(
                            "[kvcached] zero attention layers; using the "
                            "native PagedTokenToKVPoolAllocator for this "
                            "pool")
                        allocator = cls._native_allocator_cls(
                            size, page_size, dtype, device, kvcache,
                            *args, **kwargs)
                        allocator._kvcached_zero_attention = True
                        return allocator
                    return super().__new__(cls)

                def __init__(
                    self, size: int, page_size: int, dtype, device: str, kvcache, *args, **kwargs
                ) -> None:
                    super().__init__(size, page_size, dtype, device, kvcache, *args, **kwargs)
                    if not hasattr(kvcache, "kvcached_allocator"):
                        raise ValueError(
                            "ElasticPagedTokenToKVPoolAllocator requires elastic MHA pool"
                        )
                    if not _is_supported_gpu_device(device):
                        raise ValueError(
                            "ElasticPagedTokenToKVPoolAllocator only supports GPU "
                            "devices (cuda/hip)"
                        )
                    self.kvcached_allocator = kvcache.kvcached_allocator
                    self.num_pages = size // page_size
                    # Ordinary SWA children can be constructed before PP groups exist.
                    index = getattr(kvcache, "_kvcached_qsa_index", None)
                    self._pipeline_index = index if index is not None and pipeline_stages() > 1 else None
                    if self._pipeline_index is not None:
                        self._kvcached_release_decode_reservation = self._pipeline_index.release_pipeline_decode
                    # The native PagedTokenToKVPoolAllocator init sets this, and
                    # 0.5.20's SWA allocator reads it on every free at
                    # page_size > 1.
                    self.debug_mode = os.getenv(
                        "SGLANG_DEBUG_MEMORY_POOL", "false").lower() in ("true", "1")
                    logger.info(
                        f"[kvcached] ElasticPagedTokenToKVPoolAllocator in use: size={size}, "
                        f"page_size={page_size}"
                    )
                    # Base class expects these tensors for backup_state / free_group_end
                    self.free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
                    self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
                    # SGLang 0.5.20 defers page-id frees in a group separate
                    # from token-index frees; see free_page_ids().
                    self.free_page_ids_group: List[Any] = []

                def available_size(self):
                    # The manager may be rounded up to one physical kvcached
                    # page so a small logical pool can reserve its null block.
                    # Do not expose that backing-only capacity to SGLang.
                    return min(
                        _sglang_budget_available(self.kvcached_allocator)
                        * self.page_size,
                        self.size,
                    )

                def alloc(self, need_size: int):
                    num_pages = need_size // self.page_size
                    block_ids = self.kvcached_allocator.alloc(num_pages)
                    if block_ids is None:
                        return _sglang_capacity_miss(
                            self, num_pages, "pages", self.kvcached_allocator)
                    _sglang_journal_blocks(self.kvcached_allocator, block_ids)
                    page_ids = torch.tensor(block_ids, dtype=torch.int64, device=self.device)
                    out_indices = (
                        page_ids[:, None] * self.page_size
                        + torch.arange(self.page_size, device=self.device)
                    ).reshape(-1)
                    return out_indices

                def alloc_extend(
                    self,
                    prefix_lens: torch.Tensor,
                    prefix_lens_cpu: torch.Tensor,
                    seq_lens: torch.Tensor,
                    seq_lens_cpu: torch.Tensor,
                    last_loc: torch.Tensor,
                    extend_num_tokens: int,
                    num_new_pages: Optional[int] = None,
                ):
                    bs = len(prefix_lens)

                    if num_new_pages is None:
                        num_new_pages = get_num_new_pages(
                            seq_lens=seq_lens_cpu,
                            page_size=self.page_size,
                            prefix_lens=prefix_lens_cpu,
                        )

                    if num_new_pages > 0:
                        block_ids = self.kvcached_allocator.alloc(num_new_pages)
                        if block_ids is None:
                            return _sglang_capacity_miss(
                                self, num_new_pages, "pages",
                                self.kvcached_allocator)
                        _sglang_journal_blocks(self.kvcached_allocator, block_ids)
                        free_pages = torch.tensor(
                            block_ids, dtype=torch.int64, device=self.device
                        )
                    else:
                        free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

                    out_indices = torch.empty(
                        (extend_num_tokens,), dtype=torch.int64, device=self.device
                    )
                    alloc_extend_kernel[(bs,)](
                        pre_lens_ptr=prefix_lens,
                        seq_lens_ptr=seq_lens,
                        last_loc_ptr=last_loc,
                        free_page_ptr=free_pages,
                        out_indices=out_indices,
                        page_size=self.page_size,
                        **({"bs_upper": next_power_of_2(bs)} if extend_needs_bs else {}),
                    )
                    return out_indices

                def alloc_decode(
                    self,
                    seq_lens: torch.Tensor,
                    seq_lens_cpu: torch.Tensor,
                    last_loc: torch.Tensor,
                ):
                    bs = len(seq_lens)

                    num_new_pages = get_num_new_pages(
                        seq_lens=seq_lens_cpu,
                        page_size=self.page_size,
                        decode=True,
                    )

                    if num_new_pages > 0:
                        if self._pipeline_index is None:
                            block_ids = self.kvcached_allocator.alloc_packed(num_new_pages)
                        else:
                            block_ids = self._pipeline_index.take_pipeline_decode(num_new_pages)
                        if block_ids is None:
                            return _sglang_capacity_miss(
                                self, num_new_pages, "pages",
                                self.kvcached_allocator)
                        _sglang_journal_blocks(self.kvcached_allocator, block_ids)
                        free_pages = torch.tensor(
                            block_ids, dtype=torch.int64, device=self.device
                        )
                    else:
                        free_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

                    out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
                    alloc_decode_kernel[(bs,)](
                        seq_lens,
                        last_loc,
                        free_pages,
                        out_indices,
                        page_size=self.page_size,
                        **({"bs_upper": next_power_of_2(bs)} if decode_needs_bs else {}),
                    )
                    return out_indices

                def check_decode_capacity(self, *, num_tokens: int,
                                          tree_cache: Any,
                                          requests: Any = None,
                                          spec_algorithm: Any = None) -> bool:
                    if self._pipeline_index is not None:
                        from kvcached.integration.sglang.scheduler.rank_coordination import active
                        if active() is None:
                            raise KVCachedConfigError("Pipeline QSA decode requires coordinated scheduling")
                        self.evict_to_free_tokens(tree_cache, num_tokens)
                        return self._pipeline_index.reserve_pipeline_decode(-(-num_tokens // self.page_size))
                    if pipeline_stages() > 1:
                        if requests is None and spec_algorithm is None:
                            # SGLang 0.5.19's native gate accepts only these arguments.
                            return super().check_decode_capacity(
                                num_tokens=num_tokens, tree_cache=tree_cache)
                        return super().check_decode_capacity(
                            num_tokens=num_tokens, tree_cache=tree_cache,
                            requests=requests, spec_algorithm=spec_algorithm)
                    need_blocks = -(-num_tokens // self.page_size)
                    # This allocator's alloc_decode allocates with alloc_packed.
                    return _sglang_reserve_decode_capacity(
                        self, tree_cache, num_tokens, need_blocks=need_blocks,
                        packed=True, requests=requests)

                def free(self, free_index):
                    if free_index.numel() == 0:
                        return

                    if _sglang_free_immediately(self):
                        # Avoid a CUDA reduction for small frees. For large evictions,
                        # transfer only the unique page IDs to the host.
                        if free_index.numel() <= PAGED_FREE_CPU_UNIQUE_MAX_INDICES:
                            free_index = free_index.cpu()
                        indices = torch.unique(free_index // self.page_size).tolist()
                        return _sglang_free_blocks(self.kvcached_allocator, indices)
                    else:
                        self.free_group.append(
                            _sglang_free_group_copy(self, free_index)
                        )

                def free_page_ids(self, page_ids):
                    # SGLang 0.5.20's paged allocator and SWA composite free
                    # exact page ids through this method, with no dedup and
                    # no index-to-page reduction.  kvcached block ids equal
                    # SGLang page ids, so the ids release directly; inside a
                    # free group they wait in free_page_ids_group, mirroring
                    # the native deferral.
                    if page_ids.numel() == 0:
                        return
                    if _sglang_free_immediately(self):
                        try:
                            ids: list[int] = page_ids.cpu().numpy().tolist()
                        except Exception:
                            ids = list(page_ids)
                        return _sglang_free_blocks(self.kvcached_allocator, ids)
                    else:
                        self.free_page_ids_group.append(
                            _sglang_free_group_copy(self, page_ids)
                        )

                def free_group_begin(self):
                    super().free_group_begin()
                    self.free_page_ids_group = []

                def free_group_end(self):
                    super().free_group_end()
                    if self.free_page_ids_group:
                        page_ids_group = self.free_page_ids_group
                        self.free_page_ids_group = []
                        self.free_page_ids(torch.cat(page_ids_group))

                def clear(self):
                    if hasattr(self, "kvcached_allocator"):
                        self.kvcached_allocator.clear()
                    self.free_pages = torch.empty(
                        (0,), dtype=torch.int64, device=self.device
                    )
                    self.release_pages = torch.empty(
                        (0,), dtype=torch.int64, device=self.device
                    )
                    self.free_page_ids_group = []
                    _sglang_reset_free_group(self)

                def merge_and_sort_free(self):
                    pass  # No-op: kvcached manages the free list

            setattr(
                alloc_mod,
                "ElasticPagedTokenToKVPoolAllocator",
                ElasticPagedTokenToKVPoolAllocator,
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticPagedTokenToKVPoolAllocator: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_paged_allocator_to_elastic(self, alloc_mod: types.ModuleType) -> bool:
        """Alias PagedTokenToKVPoolAllocator to ElasticPagedTokenToKVPoolAllocator"""
        if self._is_already_patched(alloc_mod, "__kvcached_paged_allocator_aliased__"):
            return True

        try:
            ElasticPagedTokenToKVPoolAllocator = getattr(
                alloc_mod, "ElasticPagedTokenToKVPoolAllocator"
            )
            if ElasticPagedTokenToKVPoolAllocator is None:
                return False
            alloc_mod.PagedTokenToKVPoolAllocator = ElasticPagedTokenToKVPoolAllocator  # type: ignore
            self._mark_as_patched(alloc_mod, "__kvcached_paged_allocator_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias paged allocator to elastic one: {e}")
            return False


class ElasticSWAAllocatorPatch(VersionAwarePatch, BasePatch):
    """Make SGLang's composite SWA allocator use elastic sub-allocators.

    SGLang's ``allocator.swa`` module imports the token and paged allocator
    classes directly from their implementation modules.  Replacing only the
    re-exports on ``sglang.srt.mem_cache.allocator`` therefore does not affect
    the classes captured by ``SWATokenToKVPoolAllocator``.
    """

    library = "sglang"
    target_module = "sglang.srt.mem_cache.allocator.swa"
    patch_name = "elastic_swa_allocator"

    def apply(self, swa_alloc_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        success = self.alias_swa_sub_allocators(swa_alloc_mod)
        if success and self.patch_swa_composite_misses in self.applicable_methods:
            success &= self.patch_swa_composite_misses(swa_alloc_mod)
        return success

    @version_range(">=0.5.13")
    def patch_swa_composite_misses(self, swa_alloc_mod: types.ModuleType) -> bool:
        """Type the composite's own misses inside the batch allocation window.

        ``SWATokenToKVPoolAllocator.alloc`` and ``alloc_extend`` compare the
        request against each sub-allocator's ``available_size()`` and return
        None when either is short, before any sub-allocator runs, and
        ``alloc_decode`` returns None when a sub-allocator does. With elastic
        sub-allocators those counts track device-wide free memory, so such a
        None is the same capacity miss the sub-allocators raise for, and the
        native caller would otherwise turn it into a fatal error.

        A miss in the second sub-allocator after the first succeeded raises
        from inside the composite, before the full-to-SWA mapping is written;
        the batch window's journal returns the first sub-allocator's blocks.
        """
        composite = getattr(swa_alloc_mod, "SWATokenToKVPoolAllocator", None)
        if composite is None:
            return True
        marker = "__kvcached_swa_composite_misses__"
        if self._is_already_patched(composite, marker):
            return True

        def _has_elastic_sub_allocator(allocator: Any) -> bool:
            return any(
                hasattr(getattr(allocator, name, None), "kvcached_allocator")
                for name in ("full_attn_allocator", "swa_attn_allocator"))

        def _wrap(name: str) -> None:
            original = getattr(composite, name, None)
            if original is None:
                return

            @functools.wraps(original)
            def _patched(self, *args: Any, **kwargs: Any) -> Any:
                result = original(self, *args, **kwargs)
                if result is None and _has_elastic_sub_allocator(self):
                    return _sglang_capacity_miss(self, "the request", name, self)
                return result

            setattr(composite, name, _patched)

        for name in ("alloc", "alloc_extend", "alloc_decode"):
            _wrap(name)
        check_decode = getattr(composite, "check_decode_capacity", None)
        if check_decode is not None:
            @functools.wraps(check_decode)
            def _check_decode(self, *args, **kwargs):
                requests = kwargs.get("requests")
                # The composite inherits the native gate; it never calls its
                # elastic sub-allocators' check_decode_capacity methods.
                # Every rank joins the group reduce, so the ranks take the
                # same branch whichever of them holds a pending ask.
                local_priority = False
                for name in ("full_attn_allocator", "swa_attn_allocator"):
                    manager = getattr(getattr(self, name, None), "kvcached_allocator", None)
                    if manager is not None and _sglang_priority_decode_miss(manager, requests):
                        local_priority = True
                        break
                if _sglang_group_capacity_miss(local_priority):
                    return False
                return check_decode(self, *args, **kwargs)

            composite.check_decode_capacity = _check_decode
        self._mark_as_patched(composite, marker)
        return True

    @version_range(">=0.5.13")
    def alias_swa_sub_allocators(self, swa_alloc_mod: types.ModuleType) -> bool:
        marker = "__kvcached_swa_sub_allocators_aliased__"
        if self._is_already_patched(swa_alloc_mod, marker):
            return True

        try:
            from sglang.srt.mem_cache import allocator as alloc_mod

            elastic_token_allocator = getattr(
                alloc_mod, "ElasticTokenToKVPoolAllocator"
            )
            elastic_paged_allocator = getattr(
                alloc_mod, "ElasticPagedTokenToKVPoolAllocator"
            )
        except (ImportError, AttributeError) as exc:
            self.logger.warning(
                "Failed to resolve elastic allocators for SGLang SWA: %s", exc
            )
            return False

        setattr(swa_alloc_mod, "TokenToKVPoolAllocator", elastic_token_allocator)
        setattr(swa_alloc_mod, "PagedTokenToKVPoolAllocator", elastic_paged_allocator)
        self._mark_as_patched(swa_alloc_mod, marker)
        return True


class ElasticMemoryPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticMHATokenToKVPool into SGLang's memory pool module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_memory_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_mem_pool(mem_pool_mod)
        if success:
            success &= self.alias_mem_pool_to_elastic(mem_pool_mod)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_mem_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticMHATokenToKVPool"""
        if hasattr(mem_pool_mod, "ElasticMHATokenToKVPool"):
            self.logger.debug("ElasticMHATokenToKVPool already exists")
            return True

        try:
            MHATokenToKVPool = getattr(mem_pool_mod, "MHATokenToKVPool")

            # SGLang 0.5.16 split _create_buffers() into
            # _create_buffers_normal() (the plain allocation stage) plus a
            # tail that builds _kv_buffer_descs, which PD transfer
            # (prefill-decode disaggregation) registers buffers from, and
            # the data_ptrs/data_strides tensors the speculative-decode kv
            # copy reads. Replacing _create_buffers() wholesale skips that
            # tail, so on the split layout we override the inner stage and
            # let the native tail run over the elastic buffers. Detect the
            # split by presence rather than version so source builds
            # without version metadata route the same way.
            has_buffer_seam = hasattr(MHATokenToKVPool, "_create_buffers_normal")

            class ElasticMHATokenToKVPool(MHATokenToKVPool):  # type: ignore
                # Auto-incrementing group_id so that each pool instance
                # (e.g., full-attention pool and SWA pool in SWAKVPool)
                # gets independent FTensors and page spaces in the C++
                # FTensorAllocator.
                _next_group_id = 0

                def __init__(
                    self,
                    size: int,
                    page_size: int,
                    dtype,
                    head_num: int,
                    head_dim: int,
                    layer_num: int,
                    device: str,
                    enable_memory_saver: bool,
                    start_layer: Union[int, None] = None,
                    end_layer: Union[int, None] = None,
                    *args,
                    **kwargs,
                ) -> None:
                    if kwargs.get("post_capture_active"):
                        # SGLang 0.5.16+ post-capture sizing reserves VA-only
                        # buffers and later finalizes backing through its own
                        # VMM owner, which the elastic buffer override never
                        # creates.  Refuse instead of half-running.
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool does not support SGLang "
                            "post-capture KV sizing. Unset "
                            "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING or disable "
                            "kvcached (ENABLE_KVCACHED=false)."
                        )
                    # Assign group_id BEFORE super().__init__() because it
                    # calls _create_buffers() which needs self._group_id.
                    self._group_id = ElasticMHATokenToKVPool._next_group_id
                    ElasticMHATokenToKVPool._next_group_id += 1
                    # Older SGLang pools do not expose a separate physical
                    # storage dtype. The parent may call our _create_buffers()
                    # before returning, so install the logical fallback first.
                    self.store_dtype = dtype
                    self._packed_kv_width: Optional[int] = None
                    self._requires_dense_kv = False
                    if hasattr(MHATokenToKVPool, "_kv_tokens_per_row"):
                        try:
                            from sglang.srt.runtime_context import get_memory
                            self._requires_dense_kv = get_memory().enable_hierarchical_cache
                        except (ImportError, AttributeError, RuntimeError, ValueError):
                            pass

                    if self._requires_dense_kv and getattr(self, "_kvcached_qsa_full_pool", False):
                        raise KVCachedConfigError(
                            "HiCache cannot restore the QSA compressed index; disable hierarchical caching")

                    super().__init__(
                        size=size,
                        page_size=page_size,
                        dtype=dtype,
                        head_num=head_num,
                        head_dim=head_dim,
                        layer_num=layer_num,
                        device=device,
                        enable_memory_saver=enable_memory_saver,
                        start_layer=start_layer,
                        end_layer=end_layer,
                        *args,
                        **kwargs,
                    )
                    import kvcached.integration.sglang.interfaces as kvi

                    self.cell_size = (
                        self.head_num * (self._packed_kv_width or self.head_dim) * self.store_dtype.itemsize
                    )

                    if layer_num == 0:
                        # Zero-layer pool: SGLang builds one as the
                        # full-attention sub-pool of models without
                        # full-attention layers (e.g. pure Mamba2 under
                        # HybridLinearKVPool, all-SWA under SWAKVPool). It
                        # owns no KV memory, so there is nothing for
                        # kvcached to manage; _create_buffers_elastic()
                        # left the buffers empty, mirroring native. The
                        # None allocator tells the elastic token allocators
                        # to stay native for this pool.
                        self.kvcached_allocator = None
                        self.mem_usage = 0.0
                        logger.info(
                            "ElasticMHATokenToKVPool: zero attention "
                            "layers, no elastic KV pool created "
                            f"(group_id={self._group_id})")
                        return

                    # Back the token rows and null block with whole physical pages.
                    # Only complete logical blocks fit the native writer and SWA
                    # mapping, even when the physical allocation includes padding.
                    max_block_id = size // page_size + 1
                    block_bytes = page_size * self.cell_size
                    physical_page_size = get_page_size_for_block(block_bytes, PAGE_SIZE)
                    geometry_error = check_page_geometry(block_bytes, physical_page_size, page_size)
                    if geometry_error is not None:
                        raise KVCachedConfigError(geometry_error)
                    num_pages = backing_blocks_for_capacity(
                        math.ceil(size / page_size) + 1, block_bytes, physical_page_size)
                    qsa = getattr(self, "_kvcached_qsa_full_pool", False)
                    self.kvcached_allocator = kvi.get_kv_cache_manager(
                        num_pages, page_size, self.cell_size, layer_num,
                        group_id=self._group_id,
                        pool_name="mha",
                        per_layer=self._requires_dense_kv,
                        max_block_id=max_block_id,
                        defer_prealloc_until_bound=qsa,
                    )

                    k_size, v_size = self.get_kv_size_bytes()
                    k_size_phy, v_size_phy = self.get_kv_size_bytes_phy()

                    logger.info(
                        f"VirtualKV Cache is allocated (group_id={self._group_id}). "
                        f"#tokens: {size}, #layers: {layer_num}, K size: "
                        f"{k_size / BYTES_PER_GB:.2f} GB, V size: {v_size / BYTES_PER_GB:.2f} GB"
                    )
                    logger.info(
                        f"Physical KV Cache limits by --mem-fraction-static: "
                        f"#tokens: {size}, K size: "
                        f"{k_size_phy / BYTES_PER_GB:.2f} GB, V size: {v_size_phy / BYTES_PER_GB:.2f} GB"
                    )

                    self.mem_usage = (k_size + v_size) / BYTES_PER_GB

                def _create_buffers_elastic(self):
                    import kvcached.integration.sglang.interfaces as kvi

                    if self.layer_num == 0:
                        # Native SGLang allocates no buffers for a
                        # zero-layer pool (its per-layer loops run zero
                        # times); alloc_kv_cache() would divide the GPU
                        # budget by zero layers. Leave the same empty
                        # buffers native would.
                        self.k_buffer: List[Any] = []
                        self.v_buffer: List[Any] = []
                        return

                    if getattr(self, "v_head_dim", None) not in (None, self.head_dim):
                        raise KVCachedConfigError(
                            "Elastic MHA storage requires equal K and V head dimensions "
                            f"(got {self.head_dim} and {self.v_head_dim})"
                        )
                    use_hnd = bool(getattr(self, "use_hnd", False))
                    raw_layout = str(getattr(self, "kv_cache_layout", "nhd") or "nhd")
                    layout_key = raw_layout.lower()
                    if use_hnd:
                        if layout_key not in ("hnd", "nhd"):
                            raise KVCachedConfigError(
                                "Conflicting SGLang KV cache layout flags: "
                                f"use_hnd=True with kv_cache_layout={raw_layout!r}"
                            )
                        resolved_layout = "HND"
                    elif layout_key == "nhd":
                        resolved_layout = "NHD"
                    elif layout_key == "hnd":
                        resolved_layout = "HND"
                    elif layout_key == "vectorized_5d":
                        resolved_layout = "VECTORIZED_5D"
                    else:
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool only supports the NHD, HND, "
                            f"and vectorized_5d KV cache layouts, got {raw_layout!r}."
                        )

                    total_slots = self.size + self.page_size
                    if resolved_layout != "NHD":
                        if not has_buffer_seam:
                            raise NotImplementedError(
                                "ElasticMHATokenToKVPool only supports the NHD "
                                "KV cache layout before SGLang 0.5.16, got "
                                f"{raw_layout!r}."
                            )
                        if self._packed_kv_width is not None:
                            raise KVCachedConfigError(
                                "Packed quantized KV storage only supports the NHD "
                                f"layout, got {raw_layout!r}"
                            )
                        if self.page_size <= 0 or total_slots % self.page_size != 0:
                            raise KVCachedConfigError(
                                f"{raw_layout} KV cache requires (size + page_size) "
                                f"divisible by page_size, got size={self.size}, "
                                f"page_size={self.page_size}"
                            )
                        if resolved_layout == "VECTORIZED_5D":
                            vector_x = getattr(self, "_kv_vector_x", None)
                            if vector_x is None:
                                if (
                                    self.store_dtype.itemsize <= 0
                                    or 16 % self.store_dtype.itemsize != 0
                                ):
                                    raise KVCachedConfigError(
                                        "vectorized_5d KV cache does not support "
                                        f"dtype {self.store_dtype}"
                                    )
                                vector_x = 16 // self.store_dtype.itemsize
                                self._kv_vector_x = vector_x
                            if (
                                self.page_size % vector_x != 0
                                or self.head_dim % vector_x != 0
                            ):
                                raise KVCachedConfigError(
                                    "vectorized_5d KV cache requires page_size "
                                    f"({self.page_size}) and head_dim ({self.head_dim}) "
                                    f"divisible by {vector_x}"
                                )
                        # Block-outermost paged kernels (HND and ROCm AITER
                        # vectorized_5d) address each layer's K/V plane as a
                        # dense per-layer contiguous tensor.
                        self._requires_dense_kv = True

                    # Resolve TP rank and size for IPC socket registration.
                    # SGLang workers each call this independently,
                    # so we query the distributed state at this point (which is
                    # guaranteed to be initialised by the time buffers are created).
                    tp_rank, tp_size, pp_rank = _resolve_sglang_parallel_context()
                    kvi.init_kvcached(tp_rank=tp_rank, world_size=tp_size, pp_rank=pp_rank,
                                      async_sched=True, defer_physical_release=_qsa_defers_release())

                    if not _is_supported_gpu_device(self.device):
                        raise ValueError(
                            "ElasticMHATokenToKVPool only supports GPU devices "
                            "(cuda/hip)")
                    _kv_mha: Tuple[List[Any], List[Any]] = cast(
                        Tuple[List[Any], List[Any]],
                        kvi.alloc_kv_cache(
                            kvcache_shape=(
                                total_slots,
                                self.head_num,
                                (self._packed_kv_width or self.head_dim),
                            ),
                            dtype=self.store_dtype,
                            device=self.device,
                            num_layers=self.layer_num,
                            page_size=self.page_size,
                            attention_type="MHA",
                            kv_layout=resolved_layout,
                            per_layer=self._requires_dense_kv,
                            group_id=self._group_id,
                        ),
                    )
                    self.k_buffer, self.v_buffer = _kv_mha
                    if (
                        resolved_layout != "NHD"
                        or getattr(self, "_kvcached_qsa_full_pool", False)
                        or hasattr(MHATokenToKVPool, "_kv_tokens_per_row")
                    ):
                        # Native descriptors address the configured rows and
                        # page zero. The underlying VA may span the entire GPU.
                        rows = (
                            total_slots
                            if resolved_layout == "NHD"
                            else total_slots // self.page_size
                        )
                        self.k_buffer = [buf[:rows] for buf in self.k_buffer]
                        self.v_buffer = [buf[:rows] for buf in self.v_buffer]

                def _kv_buffers_independently_contiguous(self):
                    # The per-layer FTensor layout
                    # (KVCACHED_CONTIGUOUS_LAYOUT=false) hands out dense
                    # per-layer views, while the default contiguous layout
                    # interleaves all layers and K/V in one
                    # (tokens, layers, 2, heads, dim) buffer, so each
                    # view's token stride spans every layer.
                    return all(
                        t.is_contiguous()
                        for t in (*self.k_buffer, *self.v_buffer))

                def get_contiguous_buf_infos(self):
                    # PD transfer registers [ptr, ptr + len) per layer and
                    # walks pages at ptr + page * item_len, which has no
                    # valid answer when the layers interleave within every
                    # token row. Defined for every SGLang version: the
                    # native method computes the same addresses on both
                    # sides of the 0.5.16 buffer seam.
                    if self._kv_buffers_independently_contiguous():
                        return super().get_contiguous_buf_infos()
                    raise NotImplementedError(
                        _INTERLEAVED_PD_LAYOUT_ERROR)

                def _init_data_ptrs_and_strides(self):
                    # The Triton copy kernel uses one scalar per buffer as
                    # both the token pitch and the bytes to copy. In the
                    # contiguous layout a token's K/V for every layer is one
                    # dense (layers, 2, heads, dim) row, so the whole pool is
                    # a single buffer under that contract and one launch
                    # moves all layers. k/v_data_ptrs stay unset there:
                    # HiCache reads them as per-layer regions. 0.5.16+ calls
                    # this from _create_buffers(); before that the tables
                    # were built inline, so _init_kv_copy_and_warmup calls it.
                    if self._kv_buffers_independently_contiguous():
                        if has_buffer_seam:
                            super()._init_data_ptrs_and_strides()
                            return
                        self.k_data_ptrs = torch.tensor(
                            [buf.data_ptr() for buf in self.k_buffer],
                            dtype=torch.uint64, device=self.device,
                        )
                        self.v_data_ptrs = torch.tensor(
                            [buf.data_ptr() for buf in self.v_buffer],
                            dtype=torch.uint64, device=self.device,
                        )
                        self.data_ptrs = torch.cat((self.k_data_ptrs, self.v_data_ptrs))
                        self.data_strides = torch.tensor(
                            [math.prod(buf.shape[1:]) * buf.element_size()
                             for buf in (*self.k_buffer, *self.v_buffer)],
                            dtype=torch.int64, device=self.device,
                        )
                        return
                    views = [buf for pair in zip(self.k_buffer, self.v_buffer)
                             for buf in pair]
                    base = views[0].data_ptr()
                    item_bytes = views[0].element_size()
                    slot_elems = views[0][0].numel()
                    row_elems = len(views) * slot_elems
                    if all(view.stride(0) == row_elems
                           and view[0].is_contiguous()
                           and view.data_ptr() == base + i * slot_elems * item_bytes
                           for i, view in enumerate(views)):
                        self.data_ptrs = torch.tensor(
                            [base], dtype=torch.uint64, device=self.device)
                        self.data_strides = torch.tensor(
                            [row_elems * item_bytes], dtype=torch.int64,
                            device=self.device)

                def _init_kv_copy_and_warmup(self):
                    raw_layout = str(getattr(self, "kv_cache_layout", "nhd") or "nhd").lower()
                    if getattr(self, "use_hnd", False) or raw_layout in ("hnd", "vectorized_5d"):
                        # Block-outermost layouts move token slots by (page, offset)
                        # indexing in move_kv_cache rather than flat row strides.
                        self._kv_copy_config = None
                        return
                    legacy_copy = not has_buffer_seam and self.layer_num > 0
                    if legacy_copy:
                        self._init_data_ptrs_and_strides()
                    if self.layer_num > 0 and not hasattr(self, "data_ptrs"):
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool cannot copy KV for "
                            "speculative decoding: the K/V views are neither "
                            "per-layer dense nor one dense row per token.")
                    if self._kv_buffers_independently_contiguous():
                        super()._init_kv_copy_and_warmup()
                    else:
                        # The native warmup would launch the 512-byte x
                        # 128-location tile, which spills registers for this
                        # wide row (one 64-bit pointer per tile byte per
                        # location); 0.5.22+ also asserts per-layer dense
                        # views. Use the native tiling with the location tile
                        # capped, and warm it up through the runtime move.
                        stride_bytes = int(self.data_strides[0].item())
                        tile = (512 if stride_bytes >= 8192 else
                                256 if stride_bytes >= 4096 else 128)
                        self._kv_copy_config = {
                            "bytes_per_tile": tile,
                            "byte_tiles": -(-stride_bytes // tile),
                            "num_warps": 8 if tile == 512 else 4,
                            "num_locs_upper": _INTERLEAVED_KV_COPY_MAX_LOCS,
                        }
                        dummy_loc = torch.zeros(
                            _INTERLEAVED_KV_COPY_MAX_LOCS,
                            dtype=torch.int64, device=self.device)
                        self.move_kv_cache(dummy_loc, dummy_loc)
                    if self.layer_num > 0:
                        # The warmup copies slot zero, which the manager's
                        # background initializer can remap as soon as it
                        # starts.
                        torch.cuda.current_stream(self.k_buffer[0].device).synchronize()

                def move_kv_cache(self, tgt_loc, src_loc):
                    raw_layout = str(getattr(self, "kv_cache_layout", "nhd") or "nhd").lower()
                    if getattr(self, "use_hnd", False) or raw_layout in ("hnd", "vectorized_5d"):
                        if self.layer_num == 0 or tgt_loc.numel() == 0:
                            return
                        oob = getattr(mem_pool_mod, "maybe_detect_oob", None)
                        if callable(oob):
                            size_limit = self.size + self.page_size
                            oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
                            oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
                        pages_t, offs_t = tgt_loc // self.page_size, tgt_loc % self.page_size
                        pages_s, offs_s = src_loc // self.page_size, src_loc % self.page_size
                        if getattr(self, "use_hnd", False) or raw_layout == "hnd":
                            for kb, vb in zip(self.k_buffer, self.v_buffer):
                                kb[pages_t, :, offs_t, :] = kb[pages_s, :, offs_s, :]
                                vb[pages_t, :, offs_t, :] = vb[pages_s, :, offs_s, :]
                        else:
                            x = getattr(self, "_kv_vector_x", 16 // self.store_dtype.itemsize)
                            v_outer_t, v_inner_t = offs_t // x, offs_t % x
                            v_outer_s, v_inner_s = offs_s // x, offs_s % x
                            for kb, vb in zip(self.k_buffer, self.v_buffer):
                                kb[pages_t, :, :, offs_t, :] = kb[pages_s, :, :, offs_s, :]
                                vb[pages_t, :, v_outer_t, :, v_inner_t] = vb[
                                    pages_s, :, v_outer_s, :, v_inner_s
                                ]
                        move_scales = getattr(self, "_move_native_fp4_scales", None)
                        if callable(move_scales):
                            move_scales(tgt_loc, src_loc)
                        return
                    return super().move_kv_cache(tgt_loc, src_loc)

                if has_buffer_seam:
                    # 0.5.16+: native _create_buffers() keeps running. Its
                    # non-quantized branch pins k/v_scale_buffer and
                    # dq_k/dq_v_buffer to None before dispatching here, and
                    # its tail builds _kv_buffer_descs and the pointer
                    # tables (see _init_data_ptrs_and_strides above) from
                    # the elastic buffers.
                    def _create_buffers_normal(self):
                        self._create_buffers_elastic()

                    def _create_quantized_buffers(self):
                        if (self.layer_num == 0 and getattr(self, "_kvcached_qsa_full_pool", False)
                                and getattr(self.quant_method, "name", None) == "fp4_e4m3_block16"):
                            # Native FP4 creates its code and scale tensors per layer.
                            # At zero layers this initializes only the empty buffer lists.
                            return super()._create_quantized_buffers()
                        # The native dispatch routes here when a quantized
                        # KV cache recipe (quant_method) is configured. The
                        # recipe would allocate native torch buffers outside
                        # kvcached while the elastic allocator keeps
                        # tracking the pool, so refuse instead of
                        # half-running.
                        raise NotImplementedError(
                            "ElasticMHATokenToKVPool does not support "
                            "quantized KV cache recipes (quant_method). "
                            "Disable kvcached (ENABLE_KVCACHED=false) to "
                            "use a quantized KV cache.")
                else:
                    # Before 0.5.16 _create_buffers() is a single stage.
                    def _create_buffers(self):
                        self._create_buffers_elastic()

                def get_kv_size_bytes_phy(self):
                    """Return the physical memory limits of the K/V buffers.

                    This limit is enforced by `--mem-fraction-static` option.
                    """
                    total_tokens = self.size + self.page_size
                    elems_per_token = self.head_num * self.head_dim
                    bytes_per_elem = self.store_dtype.itemsize

                    k_size_bytes = self.layer_num * total_tokens * elems_per_token * bytes_per_elem
                    v_size_bytes = k_size_bytes

                    return k_size_bytes, v_size_bytes

            setattr(mem_pool_mod, "ElasticMHATokenToKVPool", ElasticMHATokenToKVPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticMHATokenToKVPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_mem_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        """Alias MHATokenToKVPool to ElasticMHATokenToKVPool"""
        if self._is_already_patched(mem_pool_mod, "__kvcached_mempool_aliased__"):
            return True

        try:
            ElasticMHATokenToKVPool = getattr(mem_pool_mod, "ElasticMHATokenToKVPool")
            if ElasticMHATokenToKVPool is None:
                return False
            # Alias defaults so core code will use elastic variants
            mem_pool_mod.MHATokenToKVPool = ElasticMHATokenToKVPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_mempool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias memory_pool to elastic one: {e}")
            return False


class ElasticMLAMemoryPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticMLATokenToKVPool into SGLang's memory pool module"""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_mla_memory_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        success = self.inject_elastic_mla_mem_pool(mem_pool_mod)
        if success:
            success &= self.alias_mla_mem_pool_to_elastic(mem_pool_mod)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_mla_mem_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticMLATokenToKVPool"""
        if hasattr(mem_pool_mod, "ElasticMLATokenToKVPool"):
            self.logger.debug("ElasticMLATokenToKVPool already exists")
            return True

        try:
            import torch

            MLATokenToKVPool = getattr(mem_pool_mod, "MLATokenToKVPool")
            KVCache = getattr(mem_pool_mod, "KVCache")

            class ElasticMLATokenToKVPool(MLATokenToKVPool):  # type: ignore
                def __init__(
                    self,
                    size: int,
                    page_size: int,
                    dtype,
                    kv_lora_rank: int,
                    qk_rope_head_dim: int,
                    layer_num: int,
                    device: str,
                    enable_memory_saver: bool,
                    start_layer: Union[int, None] = None,
                    end_layer: Union[int, None] = None,
                    use_dsa: bool = False,
                    override_kv_cache_dim: Optional[int] = None,
                    dcp_replicated: bool = False,
                    *args,
                    **kwargs,
                ) -> None:
                    # Skip MLATokenToKVPool.__init__ which inlines torch.zeros
                    # buffer allocation. Call KVCache.__init__ directly and set
                    # MLA-specific attributes ourselves.
                    KVCache.__init__(
                        self,
                        size,
                        page_size,
                        dtype,
                        layer_num,
                        device,
                        enable_memory_saver,
                        start_layer,
                        end_layer,
                    )
                    self.store_dtype = getattr(
                        self, "store_dtype", getattr(self, "dtype", dtype)
                    )

                    # MLA-specific attributes (mirroring MLATokenToKVPool).
                    # HiCache exports local MLA buffers with global model layer IDs.
                    first_layer = start_layer or 0
                    self.model_layer_ids = tuple(range(first_layer, first_layer + layer_num))
                    self.kv_scale_buffer = None
                    self.kv_lora_rank = kv_lora_rank
                    self.qk_rope_head_dim = qk_rope_head_dim
                    self.use_dsa = use_dsa
                    self.dcp_replicated = dcp_replicated
                    self.dsa_kv_cache_store_fp8 = (
                        use_dsa
                        and dtype == torch.float8_e4m3fn
                        and override_kv_cache_dim is not None
                    )
                    self.kv_cache_dim = (
                        cast(int, override_kv_cache_dim)
                        if self.dsa_kv_cache_store_fp8
                        else (kv_lora_rank + qk_rope_head_dim)
                    )
                    # Attributes from parent that we skip but inherited methods may need
                    self.custom_mem_pool = None

                    import kvcached.integration.sglang.interfaces as kvi

                    # Initialize kvcached and create virtual memory buffers.
                    # Resolve TP rank and size so IPC sockets are registered correctly
                    # across all TP workers in this SGLang instance.
                    tp_rank, tp_size, pp_rank = _resolve_sglang_parallel_context()
                    kvi.init_kvcached(tp_rank=tp_rank, world_size=tp_size, pp_rank=pp_rank, async_sched=True)

                    if not _is_supported_gpu_device(device):
                        raise ValueError(
                            "ElasticMLATokenToKVPool only supports GPU devices "
                            "(cuda/hip)")
                    self.kv_buffer = cast(
                        List[torch.Tensor],
                        kvi.alloc_kv_cache(
                            kvcache_shape=(
                                size + page_size,
                                1,
                                self.kv_cache_dim,
                            ),
                            dtype=self.store_dtype,
                            device=device,
                            num_layers=layer_num,
                            page_size=page_size,
                            attention_type="MLA",
                        ),
                    )

                    self.data_ptrs = torch.tensor(
                        [x.data_ptr() for x in self.kv_buffer],
                        dtype=torch.uint64,
                        device=self.device,
                    )

                    self.cell_size = (
                        self.kv_cache_dim * self.store_dtype.itemsize
                    )
                    # KVCacheManager counts allocation blocks, and one MLA
                    # block represents one SGLang page of token rows.  Its
                    # Backing must cover physical-page rounding and blocks
                    # excluded at page boundaries, including the null block.
                    logical_num_blocks = math.ceil(size / page_size) + 1
                    block_mem_size = page_size * self.cell_size
                    physical_page_size = get_page_size_for_block(block_mem_size, PAGE_SIZE)
                    num_blocks = backing_blocks_for_capacity(
                        logical_num_blocks, block_mem_size, physical_page_size)
                    self.kvcached_allocator = kvi.get_kv_cache_manager(
                        num_blocks, page_size, self.cell_size, layer_num,
                        num_kv_buffers=1,
                        pool_name="mla",
                        logical_num_blocks=logical_num_blocks,
                        max_block_id=logical_num_blocks,
                    )

                    kv_size = self.get_kv_size_bytes()
                    kv_size_phy = self.get_kv_size_bytes_phy()

                    logger.info(
                        f"VirtualKV Cache is allocated. #tokens: {size}, "
                        f"KV size: {kv_size / BYTES_PER_GB:.2f} GB"
                    )
                    logger.info(
                        f"Physical KV Cache limits by --mem-fraction-static: "
                        f"#tokens: {size}, KV size: {kv_size_phy / BYTES_PER_GB:.2f} GB"
                    )

                    self.mem_usage = kv_size / BYTES_PER_GB

                def get_contiguous_buf_infos(self):
                    # Same guard as the MHA pool: the default contiguous
                    # layout makes each layer a view of one
                    # (tokens, layers, 1, dim) buffer, so PD transfer's
                    # ptr + page * item_len lands on other layers' rows.
                    if all(t.is_contiguous() for t in self.kv_buffer):
                        return super().get_contiguous_buf_infos()
                    raise NotImplementedError(_INTERLEAVED_PD_LAYOUT_ERROR)

                def get_kv_size_bytes_phy(self):
                    """Return the physical memory limits of the KV buffer."""
                    total_tokens = self.size + self.page_size
                    elems_per_token = self.kv_cache_dim
                    bytes_per_elem = self.store_dtype.itemsize

                    return self.layer_num * total_tokens * elems_per_token * bytes_per_elem

            setattr(mem_pool_mod, "ElasticMLATokenToKVPool", ElasticMLATokenToKVPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticMLATokenToKVPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_mla_mem_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        """Alias MLATokenToKVPool to ElasticMLATokenToKVPool"""
        if self._is_already_patched(mem_pool_mod, "__kvcached_mla_mempool_aliased__"):
            return True

        try:
            ElasticMLATokenToKVPool = getattr(mem_pool_mod, "ElasticMLATokenToKVPool")
            if ElasticMLATokenToKVPool is None:
                return False
            # Alias defaults so core code will use elastic variants
            mem_pool_mod.MLATokenToKVPool = ElasticMLATokenToKVPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_mla_mempool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(f"Failed to alias MLA memory_pool to elastic one: {e}")
            return False


def _sglang_pd_mamba_uses_native_storage() -> bool:
    # SGLang publishes the serving mode before constructing the worker pools.
    runtime_context = sys.modules.get("sglang.srt.runtime_context")
    get_config = getattr(runtime_context, "get_disagg", None)
    if get_config is None:
        server_args = sys.modules.get("sglang.srt.server_args")
        get_config = getattr(server_args, "get_global_server_args", None)
    if get_config is None:
        return False
    try:
        config = get_config()
    except ValueError:
        # Standalone pool construction can run before serving config is set.
        return False
    return config.disaggregation_mode in ("prefill", "decode")


class ElasticMambaPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticMambaPool with kvcached-backed conv+temporal state.

    Packs each slot's conv[i] and temporal state into a single super-cell and
    uses one kvcached group (contiguous layout) so one ``map_to_kv_tensors``
    call backs every state kind for that slot across all mamba layers.  Slot
    0 is reserved as the padded dummy slot via kvcached's null-block
    mechanism.

    Speculative-decoding intermediate buffers (``intermediate_ssm`` /
    ``intermediate_conv_window``) have a different slot count and remain
    eager torch allocations in this first cut.
    """

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_mamba_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False

        success = self.inject_elastic_mamba_pool(mem_pool_mod)
        if success:
            success &= self.alias_mamba_pool_to_elastic(mem_pool_mod)
        if success and self.rebind_hybrid_mamba_pool_cls in self.applicable_methods:
            success &= self.rebind_hybrid_mamba_pool_cls(mem_pool_mod)
        if success and self.patch_mamba_slot_allocator in self.applicable_methods:
            success &= self.patch_mamba_slot_allocator(mem_pool_mod)
        if success and self.hook_legacy_lightning in self.applicable_methods:
            self.hook_legacy_lightning()
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_mamba_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        if hasattr(mem_pool_mod, "ElasticMambaPool"):
            self.logger.debug("ElasticMambaPool already exists")
            return True

        MambaPool = getattr(mem_pool_mod, "MambaPool", None)
        if MambaPool is None:
            # Older SGLang versions don't ship MambaPool.
            self.logger.debug(
                "MambaPool not found in memory_pool module; "
                "skipping ElasticMambaPool injection")
            return True

        native_mamba_pool = cast(Callable[..., Any], MambaPool)
        try:
            import torch

            State = getattr(MambaPool, "State")

            class _PerLayerMambaState:
                """Mamba state holder with one VMM reservation per layer."""

                def __init__(
                    self,
                    conv_per_layer: List[List["torch.Tensor"]],
                    temporal_per_layer: List["torch.Tensor"],
                ) -> None:
                    from kvcached.integration.sglang.hicache import MambaLayerStack

                    # conv_per_layer[shape_idx][layer_idx] -> (slots, *shape)
                    self.conv_per_layer = conv_per_layer
                    # temporal_per_layer[layer_idx] -> (slots, *temporal_shape)
                    self.temporal_per_layer = temporal_per_layer
                    self.conv = [MambaLayerStack(layers) for layers in conv_per_layer]
                    self.temporal = MambaLayerStack(temporal_per_layer)

                def at_layer_idx(self, layer: int) -> Any:
                    return State(
                        conv=[c[layer] for c in self.conv_per_layer],
                        temporal=self.temporal_per_layer[layer],
                    )

                def mem_usage_bytes(self) -> int:
                    total = 0
                    for shape_list in self.conv_per_layer:
                        for t in shape_list:
                            total += t.numel() * t.element_size()
                    for t in self.temporal_per_layer:
                        total += t.numel() * t.element_size()
                    return total

            class ElasticMambaPool(MambaPool):  # type: ignore[misc, valid-type]
                """MambaPool variant whose conv + temporal state tensors are
                backed by kvcached virtual memory.

                One group_id per instance (independent VM reservation).  Each
                allocated block corresponds to one mamba slot; block_size=1,
                num_kv_buffers=1, cell_size = sum of per-slot bytes across
                all state kinds.

                Two layouts are supported:

                * Contiguous: a single VM reservation backs all layers, so
                  ``mamba_cache.conv[i]`` and ``mamba_cache.temporal`` are
                  ``(num_mamba_layers, slots, *)`` tensors — identical in
                  shape to the native MambaPool buffers.
                * Non-contiguous: each layer has its own VM reservation,
                  so ``mamba_cache`` is a ``_PerLayerMambaState`` that
                  satisfies the ``at_layer_idx`` contract used by the
                  hybrid linear attention backend.  Speculative decoding
                  is not supported in this layout.
                """

                # Kept separate from attention-pool group IDs to make logs
                # easier to read; the C++ allocator lazily constructs a
                # fresh FTensorAllocator per group_id on first access.
                _next_group_id = 1000

                def __new__(cls, **kwargs: Any) -> Any:
                    # PD uses the payload size as the slot stride. Elastic
                    # rows share padded cells, so keep native dense state
                    # and let SGLang manage its slots in both PD workers.
                    if _sglang_pd_mamba_uses_native_storage():
                        logger.info("Using native Mamba state storage for SGLang PD transfer")
                        return native_mamba_pool(**kwargs)
                    return super().__new__(cls)

                def __init__(
                    self,
                    *,
                    size: int,
                    spec_state_size: int,
                    cache_params: Any,
                    device: str,
                    mamba_layer_ids: Optional[List[int]] = None,
                    enable_memory_saver: bool = False,
                    speculative_num_draft_tokens: Optional[int] = None,
                    speculative_eagle_topk: Optional[int] = None,
                    enable_linear_replayssm: bool = False,
                    linear_replayssm_cache_len: int = 16,
                    envelope_layout: bool = False,
                    enable_gdn_replayssm_spec: bool = False,
                    enable_linear_replayssm_spec: bool = False,
                    enable_linear_lossless_verify: bool = False,
                    replayssm_request_ring: bool = False,
                    allocate_intermediate_ssm: bool = True,
                ) -> None:
                    import kvcached.integration.sglang.interfaces as kvi

                    if enable_linear_replayssm:
                        raise NotImplementedError(
                            "ElasticMambaPool does not support SGLang "
                            "linear ReplaySSM buffers yet."
                        )
                    if envelope_layout:
                        raise NotImplementedError(
                            "ElasticMambaPool uses the kvcached mamba state "
                            "layout and does not support SGLang envelope_layout."
                        )
                    if enable_linear_lossless_verify:
                        raise NotImplementedError(
                            "ElasticMambaPool does not support SGLang lossless GDN verification buffers."
                        )
                    # SGLang 0.5.16 passes enable_gdn_replayssm_spec and
                    # 0.5.17 renamed it to enable_linear_replayssm_spec.  The
                    # spec-verify replay ring is allocated by the native init
                    # this class skips, so accept the kwargs but refuse the
                    # feature.
                    if enable_gdn_replayssm_spec or enable_linear_replayssm_spec:
                        raise NotImplementedError(
                            "ElasticMambaPool does not support SGLang "
                            "ReplaySSM speculative verification buffers yet."
                        )

                    # Resolve TP/PP rank the same way ElasticMHATokenToKVPool
                    # does so the IPC socket naming matches.
                    tp_rank, tp_size, pp_rank = _resolve_sglang_parallel_context()
                    kvi.init_kvcached(
                        tp_rank=tp_rank, world_size=tp_size,
                        pp_rank=pp_rank, async_sched=True, defer_physical_release=_qsa_defers_release(),
                    )

                    if not _is_supported_gpu_device(device):
                        raise ValueError(
                            "ElasticMambaPool only supports GPU devices (cuda/hip)")

                    self._group_id = ElasticMambaPool._next_group_id
                    ElasticMambaPool._next_group_id += 1

                    self.size = size
                    self.device = device
                    self.enable_linear_replayssm = False
                    # The native pool enables the request ring only with ReplaySSM.
                    self.replayssm_request_ring = False
                    self.linear_replayssm_cache_len = linear_replayssm_cache_len
                    self.replayssm_is_kda = False
                    self.replayssm_write_pos = None
                    self.replayssm_spec_write_pos = None
                    # The native init leaves the spec-verify ring as None when
                    # the feature is off, and HybridReqToTokenPool.alloc on
                    # 0.5.16-0.5.19 reads it for every new request.
                    self.replayssm_cache_base = None
                    self.replayssm_is_flush = None
                    # SGLang passes the layer list as either a mamba_layer_ids
                    # kwarg or cache_params.layers, depending on version.
                    if mamba_layer_ids is not None:
                        layer_ids = list(mamba_layer_ids)
                    else:
                        layer_ids = list(getattr(cache_params, "layers", []))
                    num_mamba_layers = len(layer_ids)
                    if num_mamba_layers == 0:
                        raise ValueError(
                            "ElasticMambaPool could not determine mamba layer "
                            "count: pass mamba_layer_ids or ensure "
                            "cache_params.layers is set.")
                    self.num_mamba_layers = num_mamba_layers
                    # Attributes the native init sets and inherited methods
                    # read on 0.5.16+: the transfer iterator walks
                    # mamba_layer_ids with conv_slice_axis /
                    # conv_shard_groups, copy_from checks debug_memory_pool,
                    # and the replayssm-spec flags mirror the refusals above.
                    self.mamba_layer_ids = layer_ids
                    self.debug_memory_pool = False
                    self.enable_linear_replayssm_spec = False
                    self.replayssm_spec_fold = False
                    shape_params = getattr(cache_params, "shape", None)
                    self.conv_shard_groups = getattr(
                        shape_params, "conv_shard_groups", None
                    )
                    self.conv_slice_axis = getattr(
                        shape_params, "conv_slice_axis", 0
                    )

                    # Slot 0 is the padded dummy slot; kvcached reserves it
                    # via reserve_null_block.
                    num_slots = size + 1

                    conv_state, temporal_state, layout = kvi.alloc_mamba_states(
                        num_slots=num_slots,
                        num_mamba_layers=num_mamba_layers,
                        cache_params=cache_params,
                        device=device,
                        group_id=self._group_id,
                    )
                    self._kvcached_layout = layout
                    self._is_contiguous = bool(layout.get("is_contiguous", True))

                    if not self._is_contiguous and speculative_num_draft_tokens is not None:
                        # Spec-decode's `update_mamba_state_after_mtp_verify`
                        # uses fused_mamba_state_scatter_with_mask, which
                        # needs a single contiguous (num_layers, slots, *)
                        # tensor.  Per-layer tensors can't satisfy that.
                        raise NotImplementedError(
                            "ElasticMambaPool does not support speculative "
                            "decoding with per-layer layout (set "
                            "KVCACHED_CONTIGUOUS_LAYOUT=true and keep "
                            "--max-mamba-cache-size within the uint32 "
                            "conv-state stride limit)."
                        )

                    if self._is_contiguous:
                        if speculative_num_draft_tokens is not None:
                            conv_state_shape = cache_params.shape.conv
                            temporal_state_shape = cache_params.shape.temporal
                            intermediate_ssm_state_cache = None
                            if allocate_intermediate_ssm:
                                intermediate_ssm_state_cache = torch.zeros(
                                    (num_mamba_layers, spec_state_size + 1,
                                     speculative_num_draft_tokens, *temporal_state_shape),
                                    dtype=cache_params.dtype.temporal,
                                    device=device,
                                )
                            intermediate_conv_window_cache = [
                                torch.zeros(
                                    size=(
                                        num_mamba_layers,
                                        spec_state_size + 1,
                                        speculative_num_draft_tokens,
                                        conv_shape[0],
                                        conv_shape[1],
                                    ),
                                    dtype=cache_params.dtype.conv,
                                    device=device,
                                )
                                for conv_shape in conv_state_shape
                            ]
                            self.mamba_cache = self.SpeculativeState(
                                conv=conv_state,
                                temporal=temporal_state,
                                intermediate_ssm=intermediate_ssm_state_cache,
                                intermediate_conv_window=intermediate_conv_window_cache,
                            )
                        else:
                            self.mamba_cache = self.State(
                                conv=conv_state, temporal=temporal_state,
                            )
                    else:
                        # Non-contiguous: conv_state is List[List[Tensor]]
                        # (outer=conv shape, inner=layer); temporal_state is
                        # List[Tensor] (one per layer).
                        self.mamba_cache = _PerLayerMambaState(
                            conv_per_layer=conv_state,
                            temporal_per_layer=temporal_state,
                        )

                    # block_size=1 → one block == one mamba slot.
                    # num_kv_buffers=1 → single super-cell per slot per layer.
                    logical_num_blocks = num_slots
                    block_mem_size = layout["cell_size"]
                    physical_page_size = get_page_size_for_block(
                        block_mem_size, PAGE_SIZE)
                    num_blocks = backing_blocks_for_capacity(
                        logical_num_blocks, block_mem_size, physical_page_size)
                    self.kvcached_allocator = kvi.get_kv_cache_manager(
                        num_blocks=num_blocks,
                        block_size=1,
                        cell_size=layout["cell_size"],
                        num_layers=num_mamba_layers,
                        reserve_null_block=True,
                        num_kv_buffers=1,
                        group_id=self._group_id,
                        pool_name="mamba",
                        per_layer=not self._is_contiguous,
                        logical_num_blocks=logical_num_blocks,
                        max_block_id=logical_num_blocks,
                    )

                    # Placeholder so code that touches self.free_slots in
                    # error paths (e.g. suppressed leak checks) doesn't
                    # AttributeError.  Never used for allocation.
                    self.free_slots = torch.empty(
                        0, dtype=torch.int64, device=self.device)

                    self.mem_usage = (
                        self.mamba_cache.mem_usage_bytes() / BYTES_PER_GB
                    )
                    logger.info(
                        f"Elastic MambaPool (group_id={self._group_id}) "
                        f"#slots={num_slots}, "
                        f"#mamba_layers={num_mamba_layers}, "
                        f"super_cell_bytes={layout['cell_size']}, "
                        f"layout={'contig' if self._is_contiguous else 'non-contig'}, "
                        f"virtual_mem={self.mem_usage:.2f} GB"
                    )

                def available_size(self) -> int:
                    return _sglang_budget_available(self.kvcached_allocator)

                def alloc(
                    self, need_size: int,
                ):
                    block_ids = self.kvcached_allocator.alloc(need_size)
                    if block_ids is None:
                        return _sglang_capacity_miss(
                            self, need_size, "mamba slots",
                            self.kvcached_allocator)
                    # The scheduler reserves IDs. The forward stream clears
                    # or copies the slots after their last reader.
                    try:
                        select_index = torch.tensor(
                            block_ids, dtype=torch.int64, device=self.device,
                        )
                    except Exception:
                        self.kvcached_allocator.free(block_ids)
                        raise
                    return select_index

                def free(self, free_index: Any) -> None:
                    if free_index.numel() == 0:
                        return
                    self.kvcached_allocator.free(free_index.tolist())

                def clear(self) -> None:
                    self.kvcached_allocator.clear()

                def clear_slots(self, indices: "torch.Tensor") -> None:
                    if self._is_contiguous:
                        return super().clear_slots(indices)
                    else:
                        for sibling in getattr(self, "_slot_siblings", ()):
                            sibling.reset_slots(indices)
                        for group in self.mamba_cache.conv_per_layer:
                            for conv in group:
                                conv[indices] = 0
                        for temporal in self.mamba_cache.temporal_per_layer:
                            temporal[indices] = 0

                def copy_from(
                    self, src_index: "torch.Tensor", dst_index: "torch.Tensor"
                ) -> None:
                    if self._is_contiguous:
                        if hasattr(MambaPool, "copy_from"):
                            super().copy_from(src_index, dst_index)
                    else:
                        for shape_list in self.mamba_cache.conv_per_layer:
                            for t in shape_list:
                                t[dst_index] = t[src_index]
                        for t in self.mamba_cache.temporal_per_layer:
                            t[dst_index] = t[src_index]
                        for sibling in getattr(self, "_slot_siblings", ()):
                            sibling.copy_slots(src_index, dst_index)

                # 0.5.20 adds sibling state to host checkpoints. Keep the
                # native format when the layers use separate VMM allocations.
                if hasattr(MambaPool, "register_slot_state"):
                    def get_cpu_copy(self, indices):
                        if self._is_contiguous:
                            return super().get_cpu_copy(indices)
                        mem_pool_mod.current_platform.synchronize()
                        state = self.mamba_cache
                        groups = [*state.conv_per_layer, state.temporal_per_layer]
                        slot = indices.item() if indices.ndim == 0 else indices
                        host = []
                        for group in groups:
                            # Under memory pressure only gather one layer on
                            # the device at a time. Stack directly on the host.
                            first = group[0][slot]
                            rows = first.new_empty((len(group), *first.shape), device="cpu")
                            rows[0].copy_(first, non_blocking=True)
                            for dst, layer in zip(rows[1:], group[1:]):
                                dst.copy_(layer[slot], non_blocking=True)
                            host.append(rows)
                        siblings = [s.get_cpu_slots(indices) for s in self._slot_siblings]
                        mem_pool_mod.current_platform.synchronize()
                        payload = (host[:-1], host[-1])
                        return (*payload, siblings) if siblings else payload

                    def load_cpu_copy(self, mamba_cache_cpu, indices):
                        if self._is_contiguous:
                            return super().load_cpu_copy(mamba_cache_cpu, indices)
                        conv, temporal = mamba_cache_cpu[:2]
                        state = self.mamba_cache
                        groups = [*state.conv_per_layer, state.temporal_per_layer]
                        mem_pool_mod.current_platform.synchronize()
                        slot = indices.item() if indices.ndim == 0 else indices
                        for group, host in zip(groups, [*conv, temporal]):
                            for layer, rows in zip(group, host):
                                layer[slot] = rows.to(layer.device, non_blocking=True)
                        if self._slot_siblings:
                            for sibling, data in zip(self._slot_siblings, mamba_cache_cpu[-1]):
                                sibling.load_cpu_slots(data, indices)
                        mem_pool_mod.current_platform.synchronize()

                def _iter_transfer_state_entries(self):
                    # The 0.5.20 PD-transfer readers (get_state_layer_ids,
                    # get_state_slice_outer_counts,
                    # get_state_conv_shard_groups) all walk this iterator,
                    # whose native body expects (layers, slots, *) tensors
                    # in vars(mamba_cache) and chokes on the nested
                    # conv_per_layer list.
                    if self._is_contiguous:
                        if hasattr(MambaPool, "_iter_transfer_state_entries"):
                            yield from super()._iter_transfer_state_entries()
                    else:
                        # Same flattening as the contiguous iterator: conv
                        # shape groups outer, layer inner, temporal last.
                        for shape_list in self.mamba_cache.conv_per_layer:
                            if shape_list[0].numel() == 0:
                                continue
                            for layer_index, layer_id in enumerate(
                                    self.mamba_layer_ids):
                                yield (
                                    "conv",
                                    shape_list[layer_index],
                                    self.conv_slice_axis,
                                    layer_id,
                                )
                        temporal_list = self.mamba_cache.temporal_per_layer
                        if temporal_list[0].numel() > 0:
                            for layer_index, layer_id in enumerate(
                                    self.mamba_layer_ids):
                                yield (
                                    "temporal",
                                    temporal_list[layer_index],
                                    0,
                                    layer_id,
                                )
                        for sibling in getattr(self, "_slot_siblings", ()):
                            yield from sibling.iter_transfer_state_entries()

                def get_contiguous_buf_infos(self):
                    if getattr(self, "_slot_siblings", ()):
                        # PD addresses slot i as base + i * row_bytes.
                        for _, state, _, _ in self._iter_transfer_state_entries():
                            if not state.is_contiguous():
                                raise KVCachedConfigError(
                                    "PLE disaggregation requires dense Mamba slot rows; "
                                    "use colocated serving with this elastic layout")
                    if self._is_contiguous:
                        if hasattr(MambaPool, "get_contiguous_buf_infos"):
                            return super().get_contiguous_buf_infos()
                    else:
                        # Non-contiguous: per-layer pointer/length triples,
                        # aligned with the transfer iterator by sharing it.
                        data_ptrs: List[int] = []
                        data_lens: List[int] = []
                        item_lens: List[int] = []
                        entries = self._iter_transfer_state_entries()
                        for _, layer_t, _, _ in entries:
                            data_ptrs.append(layer_t.data_ptr())
                            data_lens.append(layer_t.nbytes)
                            item_lens.append(layer_t[0].nbytes)
                        return data_ptrs, data_lens, item_lens

                def get_state_dim_per_tensor(self):
                    if self._is_contiguous:
                        if hasattr(MambaPool, "get_state_dim_per_tensor"):
                            return super().get_state_dim_per_tensor()
                    else:
                        # Per-layer state shape is (slots, ...); the native
                        # reader takes shape[1 + slice_axis] (Kimi conv state
                        # slices its second per-slot axis) and 0 marks a
                        # replicated tensor that PD copies whole.
                        dim_per_tensor: List[int] = []
                        entries = self._iter_transfer_state_entries()
                        for _, layer_t, slice_axis, _ in entries:
                            if slice_axis is None:
                                dim_per_tensor.append(0)
                                continue
                            dim_per_tensor.append(
                                layer_t.shape[1 + slice_axis]
                            )
                        return dim_per_tensor

            setattr(mem_pool_mod, "ElasticMambaPool", ElasticMambaPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticMambaPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_mamba_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        if self._is_already_patched(mem_pool_mod, "__kvcached_mamba_pool_aliased__"):
            return True

        ElasticMambaPool = getattr(mem_pool_mod, "ElasticMambaPool", None)
        if ElasticMambaPool is None:
            return True

        try:
            mem_pool_mod.MambaPool = ElasticMambaPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_mamba_pool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(
                f"Failed to alias MambaPool to elastic one: {e}")
            return False

    @version_range(">=0.5.16")
    def rebind_hybrid_mamba_pool_cls(self, mem_pool_mod: types.ModuleType) -> bool:
        """Route ``HybridReqToTokenPool``'s Mamba pool construction to the
        elastic class.

        SGLang 0.5.16 made the pool class a ``mamba_pool_cls`` class
        attribute, which captured the native ``MambaPool`` when the module
        executed, before any aliasing ran.  The module-attribute alias no
        longer routes construction there: without the rebind, mamba state
        silently reverts to static native allocation and the slot-allocator
        wrap below no-ops because the pool lacks ``kvcached_allocator``.
        """
        HybridReqToTokenPool = getattr(mem_pool_mod, "HybridReqToTokenPool", None)
        if HybridReqToTokenPool is None:
            self.logger.debug(
                "HybridReqToTokenPool not found; skipping mamba_pool_cls rebind"
            )
            return True
        if not hasattr(HybridReqToTokenPool, "mamba_pool_cls"):
            self.logger.debug(
                "HybridReqToTokenPool has no mamba_pool_cls; skipping rebind"
            )
            return True

        ElasticMambaPool = getattr(mem_pool_mod, "ElasticMambaPool", None)
        if ElasticMambaPool is None:
            # Injection was skipped (no native MambaPool to subclass).
            return True

        HybridReqToTokenPool.mamba_pool_cls = ElasticMambaPool
        return True

    @version_range(">=0.5.13,<0.5.15.dev0")
    def hook_legacy_lightning(self) -> None:
        from wrapt.importer import when_imported

        # Lightning overrides the base metadata method without running its
        # deferred clear/COW. In 0.5.15 this moved to the common ModelRunner.
        @when_imported("sglang.srt.layers.attention.linear.lightning_backend")
        def patch_lightning(module):
            backend = module.LightningAttentionBackend
            original = backend.init_forward_metadata
            marker = "__kvcached_lightning_slot_ops__"
            if self._is_already_patched(original, marker):
                return

            @functools.wraps(original)
            def init_forward_metadata(self, forward_batch):
                if hasattr(self.req_to_token_pool.mamba_pool, "kvcached_allocator"):
                    self._execute_deferred_mamba_cow_and_clear(forward_batch)
                return original(self, forward_batch)

            self._mark_as_patched(init_forward_metadata, marker)
            backend.init_forward_metadata = init_forward_metadata

    @version_range(">=0.5.13")
    def patch_mamba_slot_allocator(self, mem_pool_mod: types.ModuleType) -> bool:
        """Route SGLang's request-level Mamba slots through kvcached.

        SGLang 0.5.13 split slot ownership out of ``MambaPool`` into a
        separate ``MambaSlotAllocator``.  Merely aliasing ``MambaPool`` then
        leaves ``ElasticMambaPool.alloc/free`` dead and never maps the VMM
        pages for request slots.  Wrap ``HybridReqToTokenPool._init_mamba_pool``
        so the allocator installed after pool construction owns the same IDs
        through the pool's ``KVCacheManager``.
        """
        HybridReqToTokenPool = getattr(mem_pool_mod, "HybridReqToTokenPool", None)
        if HybridReqToTokenPool is None:
            self.logger.debug(
                "HybridReqToTokenPool not found; skipping Mamba slot allocator patch"
            )
            return True

        original_init = getattr(HybridReqToTokenPool, "_init_mamba_pool", None)
        if original_init is None:
            self.logger.debug(
                "HybridReqToTokenPool._init_mamba_pool not found; skipping"
            )
            return True
        marker = "__kvcached_mamba_slot_allocator_patched__"
        if self._is_already_patched(original_init, marker):
            return True

        import torch

        class ElasticMambaSlotAllocator:
            """SGLang Mamba-slot interface backed by ``ElasticMambaPool``."""

            def __init__(self, size: int, device: str, mamba_pool: Any) -> None:
                self.size = size
                self.device = device
                self.mamba_pool = mamba_pool
                self._alloc_iter = None
                self._free_ids = set(range(1, size + 1))
                # The budget round's tally follows the slots handed to
                # requests, not the pool's group pre-allocation, whose
                # success differs between ranks.
                self._budget_manager = getattr(mamba_pool, "kvcached_allocator", None)

            @property
            def free_slots(self):
                # Compatibility for SGLang's debug invariant checker. Normal
                # scheduling uses available_size() and does not materialize it.
                return torch.tensor(
                    sorted(self._free_ids), dtype=torch.int64, device=self.device
                )

            def available_size(self) -> int:
                if self._budget_manager is not None:
                    return _sglang_budget_available(self._budget_manager)
                return self.mamba_pool.available_size()

            def schedulable_available_size(self) -> int:
                return self.available_size()

            def slots_fit(self, count: int) -> bool:
                return self.schedulable_available_size() >= count

            def translate(self, slot_ids):
                # The elastic pool maps backing at these logical slot IDs.
                return slot_ids

            def _do_alloc(self, need_size: int):
                slots = self.mamba_pool.alloc(need_size)
                if slots is None:
                    return _sglang_capacity_miss(
                        self, need_size, "mamba slots", self.mamba_pool)
                self._free_ids.difference_update(slots.tolist())
                return slots

            def alloc(self, need_size: int):
                if self._alloc_iter is not None and need_size == 1:
                    slot = next(self._alloc_iter, None)
                    if slot is not None:
                        _sglang_budget_move(self._budget_manager, -1)
                        return slot
                slots = self._do_alloc(need_size)
                if slots is not None:
                    _sglang_budget_move(self._budget_manager, -need_size)
                return slots

            def free(self, free_index, *, owned: bool = False) -> None:
                # ``owned`` only spares a deferred free a copy; this one frees at once.
                if free_index.numel() == 0:
                    return
                block_ids = free_index.tolist()
                self.mamba_pool.free(free_index)
                self._free_ids.update(block_ids)
                _sglang_budget_move(self._budget_manager, len(block_ids))

            def alloc_group_begin(self, num_reqs: int) -> None:
                from kvcached.integration.sglang.scheduler.rank_coordination import active

                self._alloc_iter = None
                runtime = active()
                if runtime is not None and getattr(
                    runtime.scheduler.token_to_kv_pool_allocator, "_pipeline_index", None
                ) is not None:
                    # QSA binds state with the admitted batch. Reserving the
                    # waiting queue here can starve that batch's index tiles.
                    return
                if num_reqs > 0:
                    result = self._do_alloc(num_reqs)
                    if result is not None:
                        self._alloc_iter = iter(result.split(1))

            def alloc_group_end(self) -> None:
                if self._alloc_iter is not None:
                    remaining = list(self._alloc_iter)
                    if remaining:
                        # Back to the pool only: the pre-allocation never
                        # entered the budget tally.
                        unused = torch.cat(remaining)
                        self.mamba_pool.free(unused)
                        self._free_ids.update(unused.tolist())
                self._alloc_iter = None

            def clear(self) -> None:
                self.mamba_pool.clear()
                self._alloc_iter = None
                self._free_ids = set(range(1, self.size + 1))

        def _patched_init_mamba_pool(self, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            mamba_pool = getattr(self, "mamba_pool", None)
            if mamba_pool is None or not hasattr(mamba_pool, "kvcached_allocator"):
                return
            self.mamba_allocator = ElasticMambaSlotAllocator(
                size=mamba_pool.size,
                device=mamba_pool.device,
                mamba_pool=mamba_pool,
            )
            logger.info(
                "[kvcached] ElasticMambaSlotAllocator in use: size=%d",
                mamba_pool.size,
            )

        self._mark_as_patched(_patched_init_mamba_pool, marker)
        HybridReqToTokenPool._init_mamba_pool = _patched_init_mamba_pool
        setattr(mem_pool_mod, "ElasticMambaSlotAllocator", ElasticMambaSlotAllocator)
        return True


class ElasticHybridLinearKVPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticHybridLinearKVPool into SGLang's memory pool module.

    Hybrid linear-attention models (e.g. Qwen3-Next, Nemotron-H, Bamba, LFM2,
    Jamba) wrap a full-attention ``MHATokenToKVPool`` / ``MLATokenToKVPool``
    and a separate ``MambaPool`` inside ``HybridLinearKVPool``.  SGLang keeps
    the two pools in distinct memory — unlike vLLM, there is no shared
    buffer — so kvcached needs to manage the full-attention pool and mamba
    pool separately.

    The outer ``PagedTokenToKVPoolAllocator`` (already aliased to
    ``ElasticPagedTokenToKVPoolAllocator``) requires the kvcache object to
    expose ``kvcached_allocator``.  The inner ``full_kv_pool`` has it (since
    ``MHATokenToKVPool``/``MLATokenToKVPool`` are aliased to their elastic
    variants), so we expose a delegating property on the hybrid pool.
    """

    library = "sglang"
    target_module = "sglang.srt.mem_cache.memory_pool"
    patch_name = "elastic_hybrid_linear_memory_pool"

    def apply(self, mem_pool_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False

        success = self.inject_elastic_hybrid_linear_pool(mem_pool_mod)
        if success:
            success &= self.alias_hybrid_linear_pool_to_elastic(mem_pool_mod)
        return success

    @version_range(SGLANG_ALL_RANGE)
    def inject_elastic_hybrid_linear_pool(self, mem_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticHybridLinearKVPool."""
        if hasattr(mem_pool_mod, "ElasticHybridLinearKVPool"):
            self.logger.debug("ElasticHybridLinearKVPool already exists")
            return True

        HybridLinearKVPool = getattr(mem_pool_mod, "HybridLinearKVPool", None)
        if HybridLinearKVPool is None:
            # Older SGLang versions don't ship hybrid linear-attention support.
            self.logger.debug(
                "HybridLinearKVPool not found in memory_pool module; "
                "skipping ElasticHybridLinearKVPool injection"
            )
            return True

        try:
            class ElasticHybridLinearKVPool(HybridLinearKVPool):  # type: ignore[misc, valid-type]
                """Hybrid linear-attention KV pool backed by kvcached for
                the full-attention layers.

                The attention pool is kvcached-backed via class aliasing:
                ``MHATokenToKVPool`` /
                ``MLATokenToKVPool`` are aliased to their elastic variants, so
                the inner ``full_kv_pool`` constructed by
                ``HybridLinearKVPool.__init__`` is an elastic attention pool;
                ``MambaPool`` is aliased to ``ElasticMambaPool`` (see
                ``ElasticMambaPoolPatch``), which uses native state storage
                for PD transfer and elastic storage for colocated serving.
                """

                @property
                def kvcached_allocator(self):
                    # Delegate to the attention pool's kvcached allocator so
                    # the outer ElasticPagedTokenToKVPoolAllocator can reach it
                    # through kvcache.kvcached_allocator.
                    return self.full_kv_pool.kvcached_allocator

            setattr(mem_pool_mod, "ElasticHybridLinearKVPool", ElasticHybridLinearKVPool)
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject ElasticHybridLinearKVPool: {e}")
            return False

    @version_range(SGLANG_ALL_RANGE)
    def alias_hybrid_linear_pool_to_elastic(self, mem_pool_mod: types.ModuleType) -> bool:
        """Alias HybridLinearKVPool to ElasticHybridLinearKVPool."""
        if self._is_already_patched(mem_pool_mod, "__kvcached_hybrid_linear_mempool_aliased__"):
            return True

        ElasticHybridLinearKVPool = getattr(mem_pool_mod, "ElasticHybridLinearKVPool", None)
        if ElasticHybridLinearKVPool is None:
            # Injection skipped (older SGLang without HybridLinearKVPool).
            return True

        try:
            mem_pool_mod.HybridLinearKVPool = ElasticHybridLinearKVPool  # type: ignore
            self._mark_as_patched(mem_pool_mod, "__kvcached_hybrid_linear_mempool_aliased__")
            return True
        except Exception as e:
            self.logger.warning(
                f"Failed to alias HybridLinearKVPool to elastic one: {e}")
            return False


class QSAIndexPatch(BasePatch):
    library = "sglang"
    target_module = "sglang.srt.mem_cache.qsa_kv_pool"
    target_class = "QSATokenToKVPool"
    patch_name = "qsa_compressed_index"

    def apply(self, module: types.ModuleType) -> bool:
        if not enable_kvcached():
            return True
        from kvcached.integration.sglang.qsa import qsa_initializer

        cls = module.QSATokenToKVPool
        if not self._is_already_patched(cls.__init__):
            initialize = qsa_initializer(cls)
            self._mark_as_patched(initialize)
            cls.__init__ = initialize
        return True


class DeepSeekV4RuntimeReservationPatch(VersionAwarePatch, BasePatch):
    """Account for DeepSeek-V4 pools that remain owned by SGLang."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
    patch_name = "deepseek_v4_runtime_reservation"

    def apply(self, dsv4_pool_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_dsv4_pool_init(dsv4_pool_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_dsv4_pool_init(self, dsv4_pool_mod: types.ModuleType) -> bool:
        pool_class = getattr(dsv4_pool_mod, "DeepSeekV4TokenToKVPool", None)
        if pool_class is None:
            self.logger.debug(
                "DeepSeekV4TokenToKVPool not found; skipping reservation patch"
            )
            return True

        original_init = getattr(pool_class, "__init__", None)
        if original_init is None:
            self.logger.warning("DeepSeekV4TokenToKVPool.__init__ not found")
            return False
        if self._is_already_patched(original_init):
            return True

        @functools.wraps(original_init)
        def _wrapped_init(pool_self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(pool_self, *args, **kwargs)
            breakdown = _collect_dsv4_runtime_reservations(pool_self)
            _register_dsv4_runtime_reservations(pool_self, breakdown)

        self._mark_as_patched(_wrapped_init)
        pool_class.__init__ = _wrapped_init
        self.logger.info("Enabled DeepSeek-V4 runtime reservation accounting")
        return True


def _is_kvcached_managed_pool(pool: Any) -> bool:
    return pool is not None and bool(getattr(pool, "_kvcached_managed", False))


def _pool_buffer_nbytes(pool: Any, buffer_name: str) -> int:
    if pool is None or _is_kvcached_managed_pool(pool):
        return 0
    return _sum_buffer_nbytes(getattr(pool, buffer_name, None))


def _collect_dsv4_runtime_reservations(kvcache: Any) -> dict[str, int]:
    from kvcached.integration.sglang.dsv4_pools import compressed_pools

    breakdown = {
        "dsv4.unified_kv_pool": sum(_pool_buffer_nbytes(
            getattr(kvcache, "unified_kv_pool", None), buffer_name
        ) for buffer_name in ("kv_buffer", "kv_buffer_rope")),
        "dsv4.swa_kv_pool": _pool_buffer_nbytes(
            getattr(kvcache, "swa_kv_pool", None), "kv_buffer"
        ),
    }
    for spec, pool in compressed_pools(kvcache):
        breakdown[f"dsv4.{spec.name}_pool"] = sum(
            _pool_buffer_nbytes(pool, name) for name in spec.buffers
        )
    for name in ("compress_state_pools", "indexer_compress_state_pools"):
        breakdown[f"dsv4.{name}"] = _sum_dsv4_state_pool_nbytes(getattr(kvcache, name, None))
    window = getattr(kvcache, "request_window_memory", None)
    if window is not None:
        breakdown["dsv4.request_window_memory"] = int(window.nbytes)
    elif (request_window := getattr(kvcache, "request_window", None)) is not None:
        breakdown["dsv4.request_window_memory"] = (
            _pool_buffer_nbytes(request_window.state, "kv_buffer")
            + _sum_buffer_nbytes(request_window.tags)
            + _pool_buffer_nbytes(request_window.workspace, "kv_buffer")
        )
    return breakdown


def _register_dsv4_runtime_reservations(
    kvcache: Any,
    breakdown: dict[str, int],
) -> None:
    import kvcached.integration.sglang.interfaces as kvi

    device = getattr(kvcache, "device", None)
    if device is None:
        raise ValueError("DeepSeek-V4 pool does not expose device")
    device = str(device)
    if device.lower() in ("cuda", "hip"):
        from kvcached.tp_ipc_util import resolve_gpu_device_index
        device = f"{device}:{resolve_gpu_device_index(device)}"

    for pool_name, num_bytes in breakdown.items():
        kvi.register_runtime_owned_reservation(
            device,
            pool_name,
            num_bytes,
            owner=kvcache,
        )

    setattr(kvcache, "_kvcached_runtime_reservation_breakdown", dict(breakdown))
    logger.info(
        "Registered DeepSeek-V4 runtime-owned reservations on %s: "
        "total=%.2f GB, breakdown=%s",
        device,
        sum(breakdown.values()) / BYTES_PER_GB,
        {
            key: round(value / BYTES_PER_GB, 3)
            for key, value in breakdown.items()
            if value > 0
        },
    )


def _sum_buffer_nbytes(buffers: Any) -> int:
    if buffers is None:
        return 0
    if hasattr(buffers, "nbytes"):
        return int(buffers.nbytes)
    return sum(
        int(getattr(buffer, "nbytes", 0))
        for buffer in buffers
        if buffer is not None
    )


def _sum_dsv4_state_pool_nbytes(pools: Any) -> int:
    if pools is None:
        return 0

    total = 0
    for pool in pools:
        if pool is None or _is_kvcached_managed_pool(pool):
            continue
        kv_score_buffer = getattr(pool, "kv_score_buffer", None)
        kv_score = getattr(kv_score_buffer, "kv_score", None)
        total += int(getattr(kv_score, "nbytes", 0))
    return total


def _resolve_sglang_parallel_context() -> tuple[int, int, int]:
    try:
        from sglang.srt.distributed import (
            get_pipeline_model_parallel_rank,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return (
            int(get_tensor_model_parallel_rank()),
            int(get_tensor_model_parallel_world_size()),
            int(get_pipeline_model_parallel_rank()),
        )
    except (ImportError, AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
        # Recent SGLang publishes the local TP and PP identities on its
        # runtime context. WORLD rank alone loses the stage boundary.
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            return int(parallel.tp_rank), int(parallel.tp_size), int(parallel.pp_rank)
        except (ImportError, AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
            pass
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                return int(dist.get_rank()), int(dist.get_world_size()), 0
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            pass
    return 0, 1, 0


def _sglang_parallel_sizes() -> tuple[int, int]:
    """Return the TP and PP group sizes, or raise if neither source is ready."""
    try:
        from sglang.srt.distributed import (
            get_pipeline_model_parallel_world_size,
            get_tensor_model_parallel_world_size,
        )

        return int(get_tensor_model_parallel_world_size()), int(get_pipeline_model_parallel_world_size())
    except (ImportError, AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
        # Since 0.5.21 the package no longer exports these deprecated getters.
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return int(parallel.tp_size), int(parallel.pp_size)


def _dsv4_native_backing_reason() -> Optional[str]:
    if not enable_kvcached():
        return "KVCached is disabled"
    if CONTIGUOUS_LAYOUT:
        return "KVCACHED_CONTIGUOUS_LAYOUT is enabled"

    try:
        tp_size, pp_size = _sglang_parallel_sizes()
    except (ImportError, AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
        return "TP/PP groups are unavailable"
    if tp_size == 1 and pp_size == 1:
        return None
    if min(tp_size, pp_size) < 1:
        return "TP/PP groups have invalid sizes"
    from kvcached.integration.sglang.scheduler.config import rank_coordination_fallback_reason
    from kvcached.integration.sglang.scheduler.rank_coordination import installed

    if not installed():
        return "rank coordination hooks are unavailable"
    return rank_coordination_fallback_reason()


def _new_tp_scoped_kvcached_allocator(
    kvi: Any,
    *,
    tp_rank: int,
    tp_size: int,
    num_blocks: int,
    block_size: int,
    cell_size: int,
    num_layers: int,
    reserve_null_block: bool,
    num_kv_buffers: int,
    group_id: int,
    pool_name: str,
) -> Any:
    # init_kvcached retains the TP context for IPC; each physical pool is
    # driven locally by its worker, matching get_kv_cache_manager(world_size=1).
    return kvi.get_kv_cache_manager(
        num_blocks=num_blocks,
        block_size=block_size,
        cell_size=cell_size,
        num_layers=num_layers,
        reserve_null_block=reserve_null_block,
        num_kv_buffers=num_kv_buffers,
        group_id=group_id,
        pool_name=pool_name,
    )


class DeepSeekV4RequestStatePatch(VersionAwarePatch, BasePatch):
    """Bind supported C128 state before constructing the native token allocator."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.kv_cache_configurator"
    patch_name = "deepseek_v4_request_state"

    def apply(self, module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        from kvcached.integration.sglang.dsv4_request_state import install_request_state_context

        return install_request_state_context(module)


class DeepSeekV4RequestAdmissionPatch(VersionAwarePatch, BasePatch):
    """Reserve C128 state for native request and pending beam-row admission."""

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    patch_name = "deepseek_v4_request_admission"

    def apply(self, module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        from kvcached.integration.sglang.dsv4_request_state import install_request_admission

        return install_request_admission(getattr(module, "Scheduler", None))


class DeepSeekV4RunnerOwnershipPatch(VersionAwarePatch, BasePatch):
    """Carry the runner's allocation ownership into DeepSeek-V4 construction."""

    library = "sglang"
    target_module = "sglang.srt.model_executor.model_runner"
    target_class = "ModelRunner"
    patch_name = "deepseek_v4_runner_ownership"

    def apply(self, runner_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_pool_initialization(runner_mod)

    @version_range(">=0.5.13")
    def patch_pool_initialization(self, runner_mod: types.ModuleType) -> bool:
        runner_class = getattr(runner_mod, "ModelRunner", None)
        # 0.5.20 moved pool construction into KVCacheConfigurator, called by
        # this runner entry point. Older native-only paths retain _init_pools.
        entry = "alloc_memory_pool" if hasattr(runner_class, "alloc_memory_pool") else "_init_pools"
        original_init_pools = getattr(runner_class, entry, None)
        if runner_class is None or original_init_pools is None:
            self.logger.warning("ModelRunner pool construction entry point is unavailable")
            return False
        if self._is_already_patched(original_init_pools):
            return True

        @functools.wraps(original_init_pools)
        def _wrapped_init_pools(runner: Any, *args: Any, **kwargs: Any) -> Any:
            token = _dsv4_pool_context.set((
                bool(runner.is_draft_worker), runner.token_to_kv_pool_allocator
            ))
            owner = pool_runner.set(runner)
            try:
                result = original_init_pools(runner, *args, **kwargs)
                from kvcached.integration.sglang.dsv4_backing import bind_native_decode_wrapper

                bind_native_decode_wrapper(runner.token_to_kv_pool_allocator)
                return result
            finally:
                _dsv4_pool_context.reset(token)
                pool_runner.reset(owner)

        self._mark_as_patched(_wrapped_init_pools)
        setattr(runner_class, entry, _wrapped_init_pools)
        return True


def _validate_dsv4_shared_draft_swa(allocator: Any, size: int, page_size: int) -> None:
    # HiSparse exposes the same SWA allocator through logical_attn_allocator,
    # matching SGLang's draft mapping registration during pool construction.
    allocator = getattr(allocator, "logical_attn_allocator", allocator)
    get_kvcache = getattr(allocator, "get_kvcache", None)
    target = get_kvcache() if callable(get_kvcache) else None
    target_swa = getattr(target, "swa_kv_pool", None)
    if target_swa is None:
        if getattr(target, "request_window", None) is not None:
            return  # The native draft shares the target's logical mapping, not its window storage.
        raise KVCachedConfigError("Shared DeepSeek-V4 draft allocator has no target SWA pool")
    if (page_size != target_swa.page_size or size < target_swa.size):
        raise KVCachedConfigError(
            "DeepSeek-V4 draft SWA must cover the shared target's capacity "
            "with the same token page size"
        )


class DeepSeekV4KVPoolPatch(VersionAwarePatch, BasePatch):
    """Back DeepSeek-V4's SWA pool with kvcached during construction."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
    patch_name = "deepseek_v4_kv_pool"

    def apply(self, dsv4_pool_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.inject_dsv4_swa_pool(dsv4_pool_mod)

    def inject_dsv4_swa_pool(self, dsv4_pool_mod: types.ModuleType) -> bool:
        from kvcached.integration.sglang import dsv4_pools

        marker = "__kvcached_dsv4_swa_pool_aliased__"
        if self._is_already_patched(dsv4_pool_mod, marker):
            return True

        original_single = getattr(dsv4_pool_mod, "DeepSeekV4SingleKVPool", None)
        original_top = getattr(dsv4_pool_mod, "DeepSeekV4TokenToKVPool", None)
        if (original_top is None
                or not callable(getattr(original_single, "get_bytes_per_token", None))
                or not callable(getattr(original_single, "_create_buffers", None))):
            self.logger.warning("DeepSeek-V4 CUDA KV pool hooks are unavailable")
            return False

        original_make_pool = getattr(original_top, "_make_kv_pool", None)
        if original_make_pool is None:
            self.logger.warning("DeepSeekV4TokenToKVPool._make_kv_pool is unavailable")
            return False
        original_make_pool_fn = cast(Callable[..., Any], original_make_pool)
        make_pool_signature = inspect.signature(original_make_pool)
        required_parameters = {
            "size",
            "page_size",
            "layer_num",
            "device",
            "global_page_size",
            "cls",
        }
        if not required_parameters.issubset(make_pool_signature.parameters):
            self.logger.warning(
                "Unsupported DeepSeekV4TokenToKVPool._make_kv_pool signature"
            )
            return False

        native_page_count = getattr(dsv4_pool_mod, "_num_dsv4_physical_kv_pages", None)
        v4_layout = getattr(getattr(dsv4_pool_mod, "KVLayout", None), "V4", None)
        layout_aware = "kv_layout" in make_pool_signature.parameters
        native_page_bytes = getattr(v4_layout, "page_bytes", None) if layout_aware else None
        # Layout-aware pools also changed which logical IDs the padding
        # covers, so take both dimensions from the native geometry helpers.
        if layout_aware and (not callable(native_page_count)
                             or not callable(native_page_bytes)):
            self.logger.info("Leaving DSV4 native: V4 page geometry is unavailable")
            return False

        def native_num_pages(size: int, page_size: int, global_page_size: int) -> int:
            if callable(native_page_count):
                return int(native_page_count(size, page_size, global_page_size))
            return (size + page_size + 1) // page_size

        def bytes_for_page(page_size: int, bytes_per_token: int) -> int:
            if native_page_bytes is not None:
                return int(native_page_bytes(page_size))
            return math.ceil(page_size * bytes_per_token / 576) * 576

        def pool_num_pages(pool: Any) -> int:
            return native_num_pages(
                pool.size, pool.page_size, getattr(pool, "global_page_size", pool.page_size)
            )

        def allocate_byte_buffers(self: Any, page_bytes: int, rows_per_page: int = 1) -> Any:
            import kvcached.integration.sglang.interfaces as kvi

            num_pages = pool_num_pages(self)
            tp_rank, tp_size, pp_rank = _resolve_sglang_parallel_context()
            release_policy = (
                {"defer_physical_release": True}
                if _sglang_parallel_sizes()[1] > 1 else {}
            )
            kvi.init_kvcached(
                tp_rank=tp_rank,
                world_size=tp_size,
                pp_rank=pp_rank,
                device=self.device,
                async_sched=True,
                **release_policy,
            )
            buffers, self._kvcached_raw_tensors = (
                kvi.alloc_dsv4_swa_cache(
                    num_pages=num_pages,
                    bytes_per_page=page_bytes,
                    num_layers=self.layer_num,
                    device=self.device,
                    group_id=self._group_id,
                )
            )
            from kvcached.integration.sglang.dsv4_backing import SWABacking

            physical_page_bytes = kvi.get_page_size_for_block(
                page_bytes, kvi.PAGE_SIZE
            )
            physical_pages = (
                num_pages * page_bytes + physical_page_bytes - 1
            ) // physical_page_bytes
            self.kvcached_allocator = _new_tp_scoped_kvcached_allocator(
                kvi,
                tp_rank=tp_rank,
                tp_size=tp_size,
                num_blocks=physical_pages,
                block_size=1,
                cell_size=physical_page_bytes,
                num_layers=self.layer_num,
                reserve_null_block=True,
                num_kv_buffers=1,
                group_id=self._group_id,
                pool_name=self._pool_name,
            )
            self._kvcached_dsv4_backing = SWABacking(
                self.kvcached_allocator,
                # Keep the engine's row shape, but lease each full ID as one
                # contiguous byte range (possibly several packed index rows).
                native_pages=num_pages // rows_per_page,
                native_page_bytes=page_bytes * rows_per_page,
                physical_page_bytes=physical_page_bytes,
            )
            self._kvcached_managed = True
            return buffers

        class ElasticDeepSeekV4SWAKVPool(original_single):  # type: ignore[misc, valid-type]
            _next_group_id = 20_000
            _pool_name = "dsv4_swa_kv"

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._group_id = ElasticDeepSeekV4SWAKVPool._next_group_id
                ElasticDeepSeekV4SWAKVPool._next_group_id += 1
                super().__init__(*args, **kwargs)

            def _create_buffers(self) -> None:
                bytes_per_token = int(self.get_bytes_per_token())
                self.kv_cache_total_dim = bytes_per_token
                self.bytes_per_page_padded = bytes_for_page(self.page_size, bytes_per_token)
                self.kv_buffer = allocate_byte_buffers(self, self.bytes_per_page_padded)

        def compressed_class(spec: dsv4_pools.CompressedPool) -> type:
            class ElasticCompressedKVPool(ElasticDeepSeekV4SWAKVPool):
                _kvcached_compressed_pool = spec
                _pool_name = f"dsv4_{spec.name}"

            return ElasticCompressedKVPool

        original_indexer = getattr(dsv4_pool_mod, "DeepSeekV4IndexerPool", None)
        original_make_indexer = getattr(original_top, "_make_indexer_pool", None)
        elastic_indexer_class: Any = None
        if original_indexer is not None and callable(original_make_indexer):
            indexer_ctor_signature = inspect.signature(original_indexer)
            class ElasticDeepSeekV4IndexerPool(original_indexer):  # type: ignore[misc, valid-type]
                def __init__(self, spec: dsv4_pools.CompressedPool, **kwargs: Any) -> None:
                    self._kvcached_compressed_pool = spec
                    self._pool_name = f"dsv4_{spec.name}"
                    self._group_id = ElasticDeepSeekV4SWAKVPool._next_group_id
                    ElasticDeepSeekV4SWAKVPool._next_group_id += 1
                    super().__init__(**kwargs)

                def _create_buffer(self) -> None:
                    import kvcached.integration.sglang.interfaces as kvi

                    page_bytes = self.page_size * int(self.get_bytes_per_token())
                    num_pages = pool_num_pages(self)
                    # CUDA keeps payload and scales together. AITER's split
                    # FP4 buffers have an independent layout and remain native.
                    rows = self._kvcached_compressed_pool.rows_per_page
                    physical_bytes = kvi.get_page_size_for_block(page_bytes, kvi.PAGE_SIZE)
                    if (self.uses_aiter_fp4_layout or self.index_head_dim != 128
                            or rows * page_bytes > physical_bytes
                            or num_pages * page_bytes < physical_bytes):
                        return super()._create_buffer()
                    self.index_k_with_scale_buffer = allocate_byte_buffers(self, page_bytes, rows)

            elastic_indexer_class = ElasticDeepSeekV4IndexerPool

        class ElasticDeepSeekV4TokenToKVPool(original_top):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._kvcached_dsv4_native_reason = _dsv4_native_backing_reason()
                super().__init__(*args, **kwargs)

            def _make_kv_pool(self, *args: Any, **kwargs: Any) -> Any:
                if not enable_kvcached():
                    return original_make_pool_fn(self, *args, **kwargs)
                bound = make_pool_signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                original_v4_layout = (
                    not layout_aware or bound.arguments["kv_layout"] is v4_layout
                )
                needs_paged_swa = getattr(self, "needs_paged_swa_allocator", True)
                if (not original_v4_layout or not needs_paged_swa
                        or (layout_aware and hasattr(self, "swa_kv_pool") and self.swa_kv_pool is None)
                        or getattr(self, "swa_req_ring_size", None)
                        or not dsv4_pools.has_pool_metadata(self)):
                    return original_make_pool_fn(*bound.args, **bound.kwargs)
                pool_class = bound.arguments["cls"]
                native_page_size = int(bound.arguments["page_size"])
                global_page_size = int(bound.arguments["global_page_size"])
                size, layers = int(bound.arguments["size"]), int(bound.arguments["layer_num"])
                if pool_class is not original_single or size <= 0 or layers <= 0:
                    return original_make_pool_fn(*bound.args, **bound.kwargs)
                # SGLang creates SWA before the compressed registry. A source
                # pool can have the same width as SWA and still use full IDs.
                is_swa_pool = native_page_size == global_page_size and not hasattr(self, "kv_pools")
                if self._kvcached_dsv4_native_reason is not None:
                    if is_swa_pool:
                        logger.info("Leaving DeepSeek-V4 SWA native: %s", self._kvcached_dsv4_native_reason)
                    return original_make_pool_fn(*bound.args, **bound.kwargs)

                spec = None
                if not is_swa_pool:
                    # Direct SWA can itself have narrower rows than a full page.
                    if ((layout_aware and getattr(self, "swa_kv_pool", None) is None)
                            or self.qk_nope_head_dim != 448 or self.qk_rope_head_dim != 64):
                        return original_make_pool_fn(*bound.args, **bound.kwargs)
                    spec = dsv4_pools.kv_spec(self, global_page_size, native_page_size, size, layers)
                    if spec is None:
                        return original_make_pool_fn(*bound.args, **bound.kwargs)

                context = _dsv4_pool_context.get()
                if context is None:
                    raise KVCachedConfigError(
                        "DeepSeek-V4 KV construction requires the patched "
                        "runner pool-construction ownership context"
                    )
                is_draft, shared_allocator = context
                if is_draft and shared_allocator is not None:
                    # The target drives these IDs. Keep draft buffers native.
                    if spec is None:
                        _validate_dsv4_shared_draft_swa(shared_allocator, size, native_page_size)
                    else:
                        logical = getattr(shared_allocator, "logical_attn_allocator", shared_allocator)
                        if global_page_size != logical.page_size or size * spec.ratio < logical.size_full:
                            raise KVCachedConfigError(
                                "Draft compressed storage must cover the shared target full IDs")
                elif spec is None:
                    bound.arguments["cls"] = ElasticDeepSeekV4SWAKVPool
                elif hasattr(getattr(self, "swa_kv_pool", None), "_kvcached_dsv4_backing"):
                    import kvcached.integration.sglang.interfaces as kvi

                    # Leave subpage pools native. Their payload would fit in the null page.
                    page_bytes = bytes_for_page(native_page_size, 584)
                    num_pages = native_num_pages(size, native_page_size, global_page_size)
                    if num_pages * page_bytes >= kvi.get_page_size_for_block(page_bytes, kvi.PAGE_SIZE):
                        bound.arguments["cls"] = compressed_class(spec)
                return original_make_pool_fn(*bound.args, **bound.kwargs)

        if elastic_indexer_class is not None and callable(original_make_indexer):
            original_make_indexer_fn = cast(Callable[..., Any], original_make_indexer)
            indexer_signature = inspect.signature(original_make_indexer_fn)

            def make_indexer(self: Any, *args: Any, **kwargs: Any) -> Any:
                bound = indexer_signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                context = _dsv4_pool_context.get()
                if (not CONTIGUOUS_LAYOUT and context is not None
                        and not (context[0] and context[1] is not None)
                        and int(bound.arguments["size"]) > 0
                        and int(bound.arguments["layer_num"]) > 0
                        and not bound.arguments.get("index_k_page8", False)):
                    spec = dsv4_pools.index_spec(self, bound.arguments)
                    if spec is None:
                        return original_make_indexer_fn(*bound.args, **bound.kwargs)
                    arguments = dict(bound.arguments)
                    arguments.pop("self")
                    arguments.pop("index_k_page8", None)
                    force_fp4 = arguments.pop("force_fp4", False)
                    if force_fp4:
                        arguments["use_fp4_indexer"] = True
                    try:
                        indexer_ctor_signature.bind(**arguments)
                    except TypeError:
                        pass
                    else:
                        pool = elastic_indexer_class(spec, **arguments)
                        if force_fp4:
                            pool.index_k_rne = True
                        return pool
                return original_make_indexer_fn(*bound.args, **bound.kwargs)

            ElasticDeepSeekV4TokenToKVPool._make_indexer_pool = make_indexer

        setattr(
            dsv4_pool_mod,
            "ElasticDeepSeekV4SWAKVPool",
            ElasticDeepSeekV4SWAKVPool,
        )
        setattr(
            dsv4_pool_mod,
            "ElasticDeepSeekV4TokenToKVPool",
            ElasticDeepSeekV4TokenToKVPool,
        )
        setattr(
            dsv4_pool_mod,
            "DeepSeekV4TokenToKVPool",
            ElasticDeepSeekV4TokenToKVPool,
        )
        from kvcached.integration.sglang.dsv4_state import install_c4_state_backing

        def next_state_group_id() -> int:
            group_id = ElasticDeepSeekV4SWAKVPool._next_group_id
            ElasticDeepSeekV4SWAKVPool._next_group_id += 1
            return group_id

        install_c4_state_backing(dsv4_pool_mod, ElasticDeepSeekV4TokenToKVPool,
                                 next_state_group_id)
        self._mark_as_patched(dsv4_pool_mod, marker)
        self.logger.debug("Installed the DeepSeek-V4 SWA KV pool adapter")
        return True


class DeepSeekV4SWAAllocatorPatch(VersionAwarePatch, BasePatch):
    """Keep native DSV4 IDs and attach backing before mapping publication."""

    library = "sglang"
    target_module = "sglang.srt.mem_cache.allocator.swa"
    patch_name = "deepseek_v4_swa_allocator"

    def apply(self, swa_allocator_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_swa_allocator(swa_allocator_mod)

    @version_range(">=0.5.13")
    def patch_swa_allocator(self, swa_allocator_mod: types.ModuleType) -> bool:
        marker = "__kvcached_dsv4_swa_allocator_patched__"
        if self._is_already_patched(swa_allocator_mod, marker):
            return True

        allocator_class = getattr(swa_allocator_mod, "SWATokenToKVPoolAllocator", None)
        native_token_allocator = getattr(
            swa_allocator_mod, "TokenToKVPoolAllocator", None
        )
        native_paged_allocator = getattr(
            swa_allocator_mod, "PagedTokenToKVPoolAllocator", None
        )
        # ElasticSWAAllocatorPatch runs first and aliases these module names.
        # Elastic allocators retain the actual native classes for fallbacks.
        native_token_allocator = getattr(
            native_token_allocator, "_native_allocator_cls", native_token_allocator
        )
        native_paged_allocator = getattr(
            native_paged_allocator, "_native_allocator_cls", native_paged_allocator
        )
        if (
            allocator_class is None
            or native_token_allocator is None
            or native_paged_allocator is None
        ):
            self.logger.warning("SGLang SWA allocator classes are unavailable")
            return False

        from sglang.srt.mem_cache import allocator as allocator_mod

        elastic_token_allocator = getattr(
            allocator_mod, "ElasticTokenToKVPoolAllocator", None
        )
        elastic_paged_allocator = getattr(
            allocator_mod, "ElasticPagedTokenToKVPoolAllocator", None
        )
        if elastic_token_allocator is None or elastic_paged_allocator is None:
            self.logger.warning("Elastic SGLang allocators are unavailable")
            return False
        native_token_allocator_fn = cast(Callable[..., Any], native_token_allocator)
        native_paged_allocator_fn = cast(Callable[..., Any], native_paged_allocator)
        elastic_token_allocator_fn = cast(Callable[..., Any], elastic_token_allocator)
        elastic_paged_allocator_fn = cast(Callable[..., Any], elastic_paged_allocator)

        # Existing MHA pools keep their elastic allocation path. DeepSeek-V4
        # uses native IDs; its separate backing lease is bound after construction.
        class TokenAllocatorDispatch:
            def __new__(
                cls,
                size: int,
                dtype: Any,
                device: str,
                kvcache: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                target = (
                    elastic_token_allocator_fn
                    if (getattr(kvcache, "kvcached_allocator", None) is not None
                        and not hasattr(kvcache, "_kvcached_dsv4_backing"))
                    else native_token_allocator_fn
                )
                return target(size, dtype, device, kvcache, *args, **kwargs)

        class PagedAllocatorDispatch:
            def __new__(
                cls,
                size: int,
                page_size: int,
                dtype: Any,
                device: str,
                kvcache: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                target = (
                    elastic_paged_allocator_fn
                    if (getattr(kvcache, "kvcached_allocator", None) is not None
                        and not hasattr(kvcache, "_kvcached_dsv4_backing"))
                    else native_paged_allocator_fn
                )
                return target(
                    size,
                    page_size,
                    dtype,
                    device,
                    kvcache,
                    *args,
                    **kwargs,
                )

        original_init = getattr(allocator_class, "__init__", None)
        if original_init is None:
            self.logger.warning("SWATokenToKVPoolAllocator.__init__ is unavailable")
            return False

        @functools.wraps(original_init)
        def _wrapped_init(
            allocator_self: Any,
            size: int,
            size_swa: int,
            page_size: int,
            dtype: Any,
            device: str,
            kvcache: Any,
            need_sort: bool,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            swa_pool = getattr(kvcache, "swa_kv_pool", None)
            backing = getattr(swa_pool, "_kvcached_dsv4_backing", None)
            original_init(
                allocator_self, size, size_swa, page_size, dtype, device,
                kvcache, need_sort, *args, **kwargs,
            )
            if backing is not None:
                from kvcached.integration.sglang.dsv4_backing import bind_native_swa
                from kvcached.integration.sglang.dsv4_pools import full_page_backings

                full_backings = full_page_backings(kvcache, page_size)
                state_groups = getattr(kvcache, "_kvcached_c4_state_groups", {})
                state_backings = tuple(group["backing"] for group in state_groups.values())
                request_state = getattr(kvcache, "_kvcached_dsv4_request_state", None)
                if request_state is not None:
                    allocator_self._kvcached_dsv4_request_state = request_state
                def priority_miss(requests):
                    return _sglang_priority_decode_miss(backing.manager, requests)

                bind_native_swa(
                    allocator_self, backing, full_backings=full_backings,
                    swa_backings=state_backings,
                    on_capacity_miss=_sglang_capacity_miss, on_priority_miss=priority_miss,
                    paged_v0520=getattr(sys.modules.get("sglang.srt.mem_cache.allocator.paged"),
                                        "PagedTokenToKVPoolAllocator", None)
                    if getattr(self, "detected_version", None) == "0.5.20" else None,
                )

        self._mark_as_patched(_wrapped_init)
        allocator_class.__init__ = _wrapped_init
        setattr(swa_allocator_mod, "TokenToKVPoolAllocator", TokenAllocatorDispatch)
        setattr(swa_allocator_mod, "PagedTokenToKVPoolAllocator", PagedAllocatorDispatch)
        # SGLang 1.0.0 builds paged sub-allocators from the platform hook
        # before this name. kvcached's platform swaps in a hook that serves
        # the sub-pools it covers and leaves every other one to this name.
        native_platform = sys.modules.get("kvcached.integration.sglang.native.platform")
        if native_platform is not None:
            native_platform.hide_paged_allocator_hook(swa_allocator_mod)
        self._mark_as_patched(swa_allocator_mod, marker)
        self.logger.info("Enabled DeepSeek-V4-aware SGLang SWA allocators")
        return True


class ScheduleBatchDecodeContextPatch(VersionAwarePatch, BasePatch):
    """Supply selected requests to decode gates without request-level context."""

    library = "sglang"
    target_module = "sglang.srt.managers.schedule_batch"
    target_class = "ScheduleBatch"
    patch_name = "schedule_batch_decode_context"

    def apply(self, batch_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_check_decode_mem(batch_mod)

    @version_range(">=0.5.19,<=0.5.20")
    def patch_check_decode_mem(self, batch_mod: types.ModuleType) -> bool:
        batch = self._get_target_class(batch_mod)
        original = getattr(batch, "check_decode_mem", None)
        if original is None:
            return False
        marker = "__kvcached_decode_context__"
        if self._is_already_patched(original, marker):
            return True

        @functools.wraps(original)
        def _check_decode_mem(self, selected_indices=None):
            previous = getattr(_SGLANG_DEMAND, "decode_requests", None)
            _SGLANG_DEMAND.decode_requests = (self.reqs if selected_indices is None
                                              else [self.reqs[i] for i in selected_indices])
            try:
                return original(self, selected_indices=selected_indices)
            finally:
                _SGLANG_DEMAND.decode_requests = previous

        self._mark_as_patched(_check_decode_mem, marker)
        batch.check_decode_mem = _check_decode_mem
        return True


class ScheduleBatchCapacityMissPatch(VersionAwarePatch, BasePatch):
    """Turn a prefill allocation miss into a typed, rolled-back signal.

    ``ScheduleBatch.prepare_for_extend`` allocates through the module-level
    ``alloc_for_extend``: request rows and Mamba slots first, then token
    slots. Every miss inside it is fatal by native design, because native
    pools are static and the admission budget cannot be wrong. Under kvcached
    the budget is a snapshot of device-wide physical memory that a second
    pool in the same process or another process can consume first (#547,
    #467). This wrapper runs the call inside the batch allocation window,
    releases what the call handed out when a kvcached pool misses, and raises
    ``SGLangPrefillCapacityMiss`` for the scheduler wrapper. Any other
    exception propagates untouched.

    Under TP every rank of the scheduler's queue group runs the same call on
    its own pool, and a rank whose pool missed must not retry alone while a
    peer carries the batch into the forward. After the local attempt the
    ranks agree on one verdict (``_sglang_group_capacity_miss``); on a miss
    anywhere every rank returns the blocks, rows and slots its own call
    handed out and raises the same signal, so the scheduler wrapper's unwind,
    requeue and cap run identically everywhere.
    """

    library = "sglang"
    target_module = "sglang.srt.managers.schedule_batch"
    patch_name = "schedule_batch_capacity_miss"

    def apply(self, batch_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        if self.patch_alloc_for_extend not in self.applicable_methods:
            return True
        if self.defer_session_handoff in self.applicable_methods:
            from wrapt.importer import when_imported

            when_imported("sglang.srt.session.streaming_session")(self.defer_session_handoff)
        return self.patch_alloc_for_extend(batch_mod)

    @version_range(">=0.5.22")
    def defer_session_handoff(self, session_mod: types.ModuleType) -> None:
        session = session_mod.StreamingSession
        original = session.take
        marker = "__kvcached_defer_session_take__"
        if self._is_already_patched(original, marker):
            return

        @functools.wraps(original)
        def take(owner, req):
            pending = getattr(_SGLANG_BATCH_ALLOCATION, "session_handoffs", None)
            if pending is None or not getattr(getattr(req, "session", None), "streaming", False):
                return original(owner, req)
            # A successful peer can still have its row rolled back. Keep the
            # lock with this request until all ranks can publish the batch.
            # On 1.0.0 a later turn unparks the session row here instead,
            # which must wait for the same verdict.
            pending.append(functools.partial(original, owner, req))

        self._mark_as_patched(take, marker)
        session.take = take

    @version_range(">=0.5.20")
    def patch_alloc_for_extend(self, batch_mod: types.ModuleType) -> bool:
        original = getattr(batch_mod, "alloc_for_extend", None)
        if original is None:
            self.logger.warning(
                "schedule_batch.alloc_for_extend was not found; a prefill "
                "allocation miss will exit the scheduler")
            return False
        marker = "__kvcached_alloc_for_extend_patched__"
        if self._is_already_patched(original, marker):
            return True

        @functools.wraps(original)
        def _patched_alloc_for_extend(batch: Any) -> Any:
            from kvcached.integration.sglang.scheduler.rank_coordination import active

            if active() is not None:
                # Coordinated TP owns its transaction and peer verdict. The
                # local allocator still observes the actual selected batch.
                with _sglang_prefill_requests(getattr(batch, "reqs", ())):
                    return original(batch)
            if not enable_kvcached() or pipeline_stages() > 1:
                return original(batch)
            pool = batch.req_to_token_pool
            held = [_prefill_entry_state(req) for req in batch.reqs]
            local_miss: Optional[KVCachePoolExhausted] = None
            result = None
            handoffs: List[Callable[[], None]] = []
            with _sglang_batch_allocation_zone(
                requests=batch.reqs, session_handoffs=handoffs,
            ) as journal:
                try:
                    result = original(batch)
                except KVCachePoolExhausted as miss:
                    local_miss = miss
                if _sglang_group_capacity_miss(local_miss is not None):
                    # No forward will wait for this batch's HiCache loads.
                    # Fence them before returning any rows or slots for reuse.
                    consumer = getattr(batch, "hicache_consumer_index", -1)
                    if consumer >= 0:
                        counter = batch.tree_cache.cache_controller.layer_done_counter
                        counter.events[consumer].finish_event.synchronize()
                    _sglang_return_journaled_blocks(journal)
                    _release_prefill_allocations(pool, held)
                    if local_miss is None:
                        local_miss = KVCachePoolExhausted(
                            "a peer rank sharing this waiting queue could "
                            "not back the batch")
                    raise SGLangPrefillCapacityMiss(batch, local_miss) from local_miss
            for handoff in handoffs:
                handoff()
            return result

        self._mark_as_patched(_patched_alloc_for_extend, marker)
        setattr(batch_mod, "alloc_for_extend", _patched_alloc_for_extend)
        return True


class SchedulerCapacityMissPatch(VersionAwarePatch, BasePatch):
    """Retry a prefill batch that the kvcached pools could not back.

    vLLM has a scheduling-miss channel that #453 reuses. SGLang's channel is
    retraction: requests leave the batch with their allocations released and
    re-enter the waiting queue. ``Scheduler._get_new_batch_prefill_raw`` has
    no such path for a batch whose allocation fails, so this wrapper adds one
    for ``SGLangPrefillCapacityMiss``. The admission state of the batch is
    released the way the scheduler releases a candidate it did not admit, the
    requests return to the head of the waiting queue in order, and the next
    prefill round admits at most one request fewer than the batch that
    missed, so the retry shrinks instead of repeating the same batch. A round
    that does not miss lifts the cap. Any other exception keeps exiting the
    scheduler.
    """

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_capacity_miss"
    log_interval_s = 10.0

    def apply(self, sched_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        if self.patch_prefill_batch_builder not in self.applicable_methods:
            return True
        return self.patch_prefill_batch_builder(sched_mod)

    @version_range(">=0.5.20")
    def patch_prefill_batch_builder(self, sched_mod: types.ModuleType) -> bool:
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False
        original = getattr(Scheduler, "_get_new_batch_prefill_raw", None)
        if original is None:
            self.logger.warning(
                "Scheduler._get_new_batch_prefill_raw was not found; a "
                "prefill allocation miss will exit the scheduler")
            return False
        marker = "__kvcached_prefill_capacity_miss_patched__"
        if self._is_already_patched(original, marker):
            return True

        logger = self.logger
        log_interval = self.log_interval_s

        def _log_miss(scheduler: Any, miss: Exception, batch_size: int,
                      cap: int) -> None:
            count = getattr(scheduler, "_kvcached_prefill_miss_count", 0) + 1
            scheduler._kvcached_prefill_miss_count = count
            now = time.monotonic()
            last = getattr(scheduler, "_kvcached_prefill_miss_log_at", None)
            if last is not None and now - last < log_interval:
                return
            scheduler._kvcached_prefill_miss_log_at = now
            logger.warning(
                "kvcached could not back a prefill batch of %d requests; "
                "returned them to the waiting queue and capped the next "
                "batch at %d requests (%d misses so far): %s",
                batch_size, cap, count, miss)

        @functools.wraps(original)
        def _patched_get_new_batch_prefill_raw(self, *args: Any,
                                               **kwargs: Any) -> Any:
            if not enable_kvcached() or pipeline_stages() > 1:
                return original(self, *args, **kwargs)
            running_batch = kwargs.get("running_batch")
            if running_batch is None and args:
                running_batch = args[-1]
            chunked_before = self.chunked_req
            cap = getattr(self, "_kvcached_prefill_request_cap", None)
            with _sglang_prefill_request_cap(cap):
                try:
                    result = original(self, *args, **kwargs)
                except SGLangPrefillCapacityMiss as miss:
                    # The admitted inputs were rolled back, so they cannot
                    # replace any of this round's later allocation forecast.
                    _SGLANG_DEMAND.prefill_input_blocks = 0
                    _SGLANG_DEMAND.need_overlap = 0
                    batch = miss.batch
                    requeued = _unwind_prefill_admission(
                        self, batch, chunked_before, running_batch)
                    joint = getattr(_SGLANG_DEMAND, "hybrid_miss", None)
                    if joint is not None:
                        _SGLANG_DEMAND.hybrid_miss = (joint[0], joint[1], requeued)
                    elif requeued and getattr(_SGLANG_DEMAND, "open", False):
                        # A TP head can reach allocation without a rejected
                        # waiter. Report its inputs and newly unbound slots.
                        budget = _sglang_open_budget_round()
                        if budget is not None and budget.hybrid is not None:
                            _SGLANG_DEMAND.hybrid_miss = (budget.hybrid, None, requeued)
                            width = getattr(self.token_to_kv_pool_allocator, "page_size", 1)
                            inputs = _sglang_extend_blocks(requeued, width)
                            _sglang_note_unfit(inputs)
                    next_cap = max(1, len(batch.reqs) - 1)
                    self._kvcached_prefill_request_cap = next_cap
                    _log_miss(self, miss, len(batch.reqs), next_cap)
                    return None, running_batch
            self._kvcached_prefill_request_cap = None
            return result

        self._mark_as_patched(_patched_get_new_batch_prefill_raw, marker)
        Scheduler._get_new_batch_prefill_raw = _patched_get_new_batch_prefill_raw
        return True


def _release_cuda_cache_for_parked_dsv4(adder: Any) -> None:
    allocator = _sglang_dsv4_demand_allocator(adder)
    if allocator is None:
        return
    # PP peers may still need a later admission round to receive an output.
    # The next safe round retries the probe on this rank's persistent allocator.
    if pipeline_stages() > 1:
        allocator._kvcached_parked_cuda_probe = True
        return
    _probe_parked_dsv4_cuda_cache(allocator)


def _probe_parked_dsv4_cuda_cache(allocator: Any) -> None:
    # TP admission previews clone the request on every scheduler round.
    # The logical allocator outlives those previews on this rank.
    now = time.monotonic()
    if now < getattr(allocator, "_kvcached_next_cuda_cache_probe", 0.0):
        return
    allocator._kvcached_next_cuda_cache_probe = now + 1.0
    costs = allocator._kvcached_parked_prefill_growth_costs()
    if not costs:
        return

    import torch

    from kvcached.utils import GPU_UTILIZATION

    free, total = torch.cuda.mem_get_info()
    headroom = int(total * (1.0 - GPU_UTILIZATION))
    next_cost = min((cost for cost in costs if free < headroom + cost), default=None)
    if next_cost is None:
        return
    stats = torch.cuda.memory_stats()
    reserved = stats.get("reserved_bytes.all.current", 0)
    releasable = (reserved - stats.get("active_bytes.all.current", reserved)
                  - stats.get("inactive_split_bytes.all.current", reserved))
    if releasable > 0 and free + releasable >= headroom + next_cost:
        # Even a partial release can cover the actual placement. Admission
        # rechecks the driver's free memory and the agreed rank budget.
        torch.cuda.empty_cache()


class PrefillAdderDemandPatch(VersionAwarePatch, BasePatch):
    """Record a waiting request that the prefill budget cannot admit.

    ``PrefillAdder.add_one_req`` answers ``NO_TOKEN`` when the request's
    input and output tokens exceed the remaining budget, and the scheduler
    stops admitting for the round. The first such request is the instance's
    demand for the round (``_sglang_demand_round``).
    """

    library = "sglang"
    target_class = "PrefillAdder"
    patch_name = "prefill_adder_demand"

    def __init__(self) -> None:
        super().__init__()
        self.target_module = admission_module_name()

    def apply(self, policy_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        if self.patch_add_one_req not in self.applicable_methods:
            return True
        return self.patch_add_one_req(policy_mod)

    @version_range(">=0.5.13")
    def patch_add_one_req(self, policy_mod: types.ModuleType) -> bool:
        PrefillAdder = self._get_target_class(policy_mod)
        if PrefillAdder is None:
            return False
        original = getattr(PrefillAdder, "add_one_req", None)
        if original is None:
            self.logger.warning(
                "PrefillAdder.add_one_req was not found; a waiting request "
                "posts no KV demand")
            return False
        marker = "__kvcached_prefill_demand_patched__"
        if self._is_already_patched(original, marker):
            return True

        @functools.wraps(original)
        def note_demand(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            from kvcached.integration.sglang.scheduler.rank_coordination import active

            memory = getattr(self, "memory_budget", None)
            # SGLang's unified-memory allocator prices a joint demand and
            # deliberately raises on scalar capacity reads. It is native-owned.
            if active() is not None or getattr(memory, "prices_by_demand", False):
                return original(self, req, *args, **kwargs)
            enabled = enable_kvcached()
            if enabled:
                # With sharded CP, one page on each rank backs a logical group.
                width = getattr(self, "logical_page_size", None) or getattr(self, "page_size", 1)
                page_size = max(1, int(width or 1))
                # Capture before admission can load a prefix, bind a Mamba slot,
                # or debit the running/accepted requests' output reservation.
                raw_offset = (memory.total_offset if memory is not None
                              else getattr(self, "rem_total_token_offset", 0)) or 0
                offset = max(0, int(raw_offset))
                ignore_eos = (getattr(getattr(req, "sampling_params", None), "ignore_eos", False)
                              and getattr(getattr(self, "tree_cache", None), "disable", True))
                retry_budgets = None if ignore_eos else _sglang_prefill_retry_budgets(self)
                if ignore_eos:
                    tokens = _sglang_request_need_tokens(req) + offset
                else:
                    # An equal remaining budget can still fail the strict admission gate.
                    tokens = _sglang_prefill_token_charge(self, req, page_size) + offset + 1
                blocks = -(-tokens // page_size)
                budget = _sglang_open_budget_round()
                if budget is not None and budget.hybrid is not None and hasattr(req, "kv"):
                    if not budget.hybrid.fits(self, req, blocks, page_size, budget):
                        _SGLANG_DEMAND.prefill_tried = True
                        if getattr(_SGLANG_DEMAND, "open", False) and _SGLANG_DEMAND.need is None:
                            _SGLANG_DEMAND.hybrid_miss = (budget.hybrid, req, ())
                            _sglang_note_unfit(blocks, _sglang_prefill_input_blocks(self, page_size))
                        # NO_TOKEN latches batch_is_full until token capacity
                        # changes, even when it is Mamba capacity that returns.
                        return policy_mod.AddReqResult.OTHER
            result = original(self, req, *args, **kwargs)
            if enabled:
                _SGLANG_DEMAND.prefill_tried = True
                if getattr(result, "name", None) == "NO_TOKEN":
                    can_run_list = getattr(self, "can_run_list", ())
                    if can_run_list and can_run_list[-1] is req:
                        _SGLANG_DEMAND.prefill_retry = True
                    else:
                        input_blocks = min(blocks, _sglang_prefill_input_blocks(self, page_size))
                        _sglang_note_unfit(blocks, input_blocks)
                        if getattr(_SGLANG_DEMAND, "prefill_miss", None) is None:
                            _SGLANG_DEMAND.prefill_miss = blocks
                            _SGLANG_DEMAND.prefill_input_blocks = input_blocks
                            if ignore_eos:
                                # Cache-disabled ignore_eos has its own lifetime
                                # occupancy test and unclipped output lengths.
                                # Preserve its legacy block retry rather than
                                # applying normal radix gate/growth thresholds.
                                return result
                            _SGLANG_DEMAND.prefill_retry_budget = retry_budgets
                            estimate = getattr(type(self), "_get_running_request_total_token_offset", None)
                            if callable(estimate):
                                _SGLANG_DEMAND.prefill_retry_reservation = (
                                    estimate, raw_offset, self.new_token_ratio)
            return result

        @functools.wraps(original)
        def _patched_add_one_req(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            from kvcached.integration.sglang.dsv4_request_state import (
                admit_candidate,
                request_admission_context,
            )

            if request_admission_context.get() is None:
                return note_demand(self, req, *args, **kwargs)
            return admit_candidate(self, req, lambda: note_demand(self, req, *args, **kwargs),
                                   policy_mod.AddReqResult.NO_TOKEN)

        self._mark_as_patched(_patched_add_one_req, marker)
        PrefillAdder.add_one_req = _patched_add_one_req
        add_chunked = getattr(PrefillAdder, "add_chunked_req", None)
        if add_chunked is not None:
            @functools.wraps(add_chunked)
            def add_chunked_req(self, req: Any, *args: Any, **kwargs: Any) -> Any:
                count = len(self.can_run_list)
                from kvcached.integration.sglang.dsv4_request_state import admit_candidate

                result = admit_candidate(self, req, lambda: add_chunked(self, req, *args, **kwargs), req)
                if result is req and len(self.can_run_list) == count:
                    _release_cuda_cache_for_parked_dsv4(self)
                return result

            PrefillAdder.add_chunked_req = add_chunked_req
        return True


class SchedulerSharedBudgetPatch(VersionAwarePatch, BasePatch):
    """Make the ranks sharing a waiting queue admit against one budget.

    Each SGLang TP rank drives a kvcached pool of its own, whose free count
    is that GPU's physical headroom, while the scheduler expects every rank
    of a queue group to build the same batch and evict the same amount from
    the same counts. ``ScheduleBatchCapacityMissPatch`` agrees on a miss
    after the allocation; this patch agrees on the counts before it. Each
    scheduling round, ``get_next_batch_to_run`` in the normal and overlap
    loops, runs inside ``_sglang_budget_round``: one MIN all-reduce of the
    managers' counts over the queue groups at the start, and the agreed
    counts, plus the round's own moves, served by every elastic allocator
    until the round ends. ``get_new_batch_prefill`` and
    ``update_running_batch`` open a round of their own only when the loop
    calls them directly (PD prefill and decode, multiplexing) and none is
    open; inside a round they add no collective. The decision to reduce
    never reads allocator state, so every rank issues the same collectives
    in the same order, the counts first, then the miss flags of the
    attempts the round makes. A pipeline opens no round, as the miss
    patches keep SGLang's own behaviour there. The round registers from
    0.5.13, where the elastic SWA and Mamba slot allocators it reads first
    exist, while the miss patches register from 0.5.20: below that the
    ranks admit the same batch and a physical miss is fatal, as native.
    """

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_shared_budget"
    round_methods = ("get_next_batch_to_run", "get_new_batch_prefill",
                     "update_running_batch", "pause_generation")

    def apply(self, sched_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        if self.patch_budget_rounds not in self.applicable_methods:
            return True
        return self.patch_budget_rounds(sched_mod)

    @version_range(">=0.5.13")
    def patch_budget_rounds(self, sched_mod: types.ModuleType) -> bool:
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False
        marker = "__kvcached_budget_round_patched__"
        wrapped = 0
        for name in self.round_methods:
            original = getattr(Scheduler, name, None)
            if original is None:
                self.logger.warning(
                    "Scheduler.%s was not found; admission there reads this "
                    "rank's own budget", name)
                continue
            if self._is_already_patched(original, marker):
                wrapped += 1
                continue
            patched = (self._wrap_pause_generation(original) if name == "pause_generation"
                       else self._wrap_in_budget_round(original))
            self._mark_as_patched(patched, marker)
            setattr(Scheduler, name, patched)
            wrapped += 1
        return wrapped > 0

    @staticmethod
    def _wrap_pause_generation(original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def _patched(self, recv_req):
            if not enable_kvcached() or getattr(recv_req, "mode", None) != "retract":
                return original(self, recv_req)
            # release_req evicts against available_size() outside the scheduling
            # loop. Agree on that count without posting a new admission demand.
            with _sglang_budget_round(self):
                return original(self, recv_req)

        return _patched

    @staticmethod
    def _wrap_in_budget_round(original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def _patched(self, *args: Any, **kwargs: Any) -> Any:
            if not enable_kvcached():
                return original(self, *args, **kwargs)
            with _sglang_demand_round(self), _sglang_budget_round(self):
                return original(self, *args, **kwargs)

        return _patched


class SchedulerMemoryLeakPatch(VersionAwarePatch, BasePatch):
    """Patch SGLang scheduler to suppress memory leak check when kvcached is enabled"""

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_memory_leak"

    def apply(self, sched_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        return self.patch_scheduler_memory_leak(sched_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_scheduler_memory_leak(self, sched_mod: types.ModuleType) -> bool:
        """Patch scheduler to suppress memory leak check when kvcached is enabled.

        kvcached maps physical KV pages lazily, so SGLang's static-pool
        invariant (total == available + in-use) does not hold and its leak
        detector would raise spuriously.  We neutralize the leak *raisers*.

        Older SGLang keeps the whole check in a single Scheduler method whose
        source mentions ``token_to_kv_pool_allocator``.  Newer SGLang
        moved it into helpers such as ``SchedulerRuntimeCheckerMixin`` or
        ``SchedulerInvariantChecker`` (e.g. ``_check_req_pool`` raises directly,
        ``_report_leak`` is the generic choke point for *token/KV* pool leaks).

        We suppress only the leak checks for pools kvcached actually manages
        (the KV / token pools).  A check that is specific to
        ``req_to_token_pool`` is deliberately left intact -- kvcached does not
        manage the request pool, its invariant still holds, and silencing it
        would hide a genuine request-pool leak.  The old single-method layout
        (which names ``token_to_kv_pool_allocator``) and the new generic
        reporter (which names no pool, and is only ever called for the token
        pools) are both kept; only the req-pool-specific check is skipped.
        """
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False

        target_classes: List[Tuple[str, Any]] = [("Scheduler", Scheduler)]
        InvariantChecker = getattr(sched_mod, "SchedulerInvariantChecker", None)
        if InvariantChecker is not None:
            target_classes.append(("SchedulerInvariantChecker", InvariantChecker))

        target_methods: List[Tuple[str, Any, str]] = []
        for class_name, cls in target_classes:
            for name, fn in inspect.getmembers(cls, predicate=inspect.isfunction):
                try:
                    src = inspect.getsource(fn)
                except Exception:
                    continue
                if "memory leak detected" not in src:
                    continue
                # Skip a check that is specific to the request pool, which kvcached
                # does not manage.  The generic reporter names no pool (so it is not
                # excluded) and the legacy combined check names the KV allocator.
                if "req_to_token_pool" in src and "token_to_kv_pool" not in src:
                    continue
                target_methods.append((class_name, cls, name))

        if not target_methods:
            self.logger.debug(
                "No memory leak detection method found in SGLang scheduler"
            )
            return False

        def _make_wrapped(original: Callable[..., Any]) -> Callable[..., Any]:
            import functools

            @functools.wraps(original)
            def _wrapped(sched_self, *args: Any, **kwargs: Any):
                # Disable memory leak detection when ENABLE_KVCACHED is set
                if enable_kvcached():
                    return
                return original(sched_self, *args, **kwargs)

            return _wrapped

        patched_any = False
        for class_name, cls, target_method_name in target_methods:
            original = getattr(cls, target_method_name)
            if self._is_already_patched(original):
                self.logger.debug(
                    f"{class_name}.{target_method_name} leak check already patched"
                )
                patched_any = True
                continue

            wrapped = _make_wrapped(original)
            self._mark_as_patched(wrapped)
            setattr(cls, target_method_name, wrapped)
            patched_any = True

        return patched_any


def _sglang_evict_params_cls() -> Callable[..., Any]:
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    return EvictParams


def _frees_are_deferred(allocator: Any) -> bool:
    if allocator is None or not (hasattr(allocator, "is_not_in_free_group")
                                 or hasattr(allocator, "free_group")):
        return False
    return not _sglang_free_immediately(allocator)


def _evict_shrink_tokens(cache: Any, tokens: int, *, swa: bool) -> None:
    params = _sglang_evict_params_cls()
    if swa and hasattr(cache, "window_evictable_size"):
        from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of

        window = window_sub_pool_of(cache.token_to_kv_pool_allocator)
        evict_prefix_cache(cache, params(window_num_tokens={window: tokens}))
    elif swa:
        evict_prefix_cache(cache, params(num_tokens=0, swa_num_tokens=tokens))
    else:
        evict_prefix_cache(cache, params(num_tokens=tokens))


def _can_own_free_group(allocator: Any) -> bool:
    """Whether a reclaimer may batch its frees in a group of its own.

    Groups cannot nest, so inside a scheduler group the frees wait for the
    scheduler to end it.
    """
    full_allocator = getattr(allocator, "full_attn_allocator", allocator)
    can_group = all(
        callable(getattr(pool, method, None))
        for pool in (allocator, full_allocator)
        for method in ("free_group_begin", "free_group_end"))
    return can_group and not _frees_are_deferred(allocator)


class _PrefixCacheShrinkReclaimer:
    """Evicts a scheduler's prefix cache while one kvcached pool shrinks.

    A lower memory limit only takes effect once enough pages are empty, but
    the radix cache keeps finished requests' pages; allocations reuse their
    slots without ever emptying a page.
    """

    def __init__(self, scheduler: Any, manager: Any) -> None:
        self._scheduler = weakref.ref(scheduler)
        self.manager = manager
        allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
        swa = _token_kv_managers(allocator, component="swa")
        full = _token_kv_managers(allocator, component="full")
        self.swa = any(manager is item for item in swa) and not any(manager is item for item in full)
        native = getattr(allocator, "logical_attn_allocator", allocator)
        self.dsa = getattr(native, "_kvcached_native_dsa", False) is True
        backings = [getattr(native, "_kvcached_dsv4_backing", None),
                    getattr(native, "_kvcached_dsa_mla_backing", None),
                    getattr(native, "_kvcached_dsa_index_backing", None)]
        for name in ("_kvcached_dsv4_full_backings", "_kvcached_dsv4_swa_backings"):
            backings.extend(getattr(native, name, ()))
        self.native_backing = next((item for item in backings
                                    if getattr(item, "manager", None) is manager
                                    and getattr(item, "native_page_bytes", None)), None)
        self.native_token_page_size = max(1, int(getattr(native, "page_size", 1) or 1))
        self.seen_limits: Optional[Tuple[int, int]] = None
        self.last_attempt = 0.0
        # Pages a higher priority asked of the cache, left for the ranks'
        # lockstep eviction; see defer_evict_pages().
        self.priority_ask_pages = 0

    def _cache(self) -> Tuple[Any, Any, int]:
        cache = getattr(self._scheduler(), "tree_cache", None)
        evictable: Optional[Callable[[], int]]
        if self.dsa:
            evictable = getattr(cache, "evictable_size", None)
        elif self.swa and cache is not None and hasattr(cache, "window_evictable_size"):
            from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of

            window = window_sub_pool_of(cache.token_to_kv_pool_allocator)
            evictable = functools.partial(cache.window_evictable_size, window)
        elif self.swa:
            evictable = getattr(cache, "swa_evictable_size", None)
        else:
            evictable = getattr(cache, "full_evictable_size", None) or getattr(cache, "evictable_size", None)
        manager = self.manager
        tokens_per_page = (manager.page_size // manager.block_mem_size
                           * max(1, int(getattr(cache, "page_size", 1) or 1)))
        if self.native_backing is not None:
            tokens_per_page = (math.ceil(manager.page_size / self.native_backing.native_page_bytes)
                               * self.native_token_page_size)
        return cache, evictable if callable(evictable) else None, tokens_per_page

    def count_pages(self) -> int:
        """Whole pages the evictable prefix cache would fill if packed (#585).

        Evictable tokens can share pages with running requests, so this can
        overstate what eviction frees; the next plan corrects it. A partial
        page is not counted: a requester's plan subtracts its own cache from
        its demand, and a few cached tokens counted as a page would cover a
        page of demand, so lower priorities would never be asked.
        """
        _, evictable, tokens_per_page = self._cache()
        return int(evictable()) // tokens_per_page if evictable is not None else 0

    def evict_pages(self, pages: int) -> int:
        """Evict about ``pages`` pages of prefix cache for a higher priority."""
        cache, evictable, tokens_per_page = self._cache()
        if pages <= 0 or evictable is None:
            return 0
        before = int(evictable())
        if before <= 0:
            return 0
        _evict_shrink_tokens(cache, pages * tokens_per_page, swa=self.swa)
        return max(0, before - int(evictable())) // tokens_per_page

    def _offers_cache(self) -> bool:
        """Whether higher priorities may take this cache in lockstep (TP or PP).

        The ranks evict only from the idle hook, so a busy scheduler offers
        nothing and the ledger asks its running requests instead, as before.
        Nor do a report-only reclaim group, which never asks its owners to
        evict, or HiCache, whose lockstep trim keeps its first target while a
        priority's ask changes every round.
        """
        scheduler = self._scheduler()
        group = getattr(self.manager, "_priority_reclaim_group", None)
        if (scheduler is None or getattr(group, "report_only", False)
                or getattr(scheduler, "_kvcached_shrink_hicache", None) is not None):
            return False
        is_fully_idle = getattr(scheduler, "is_fully_idle", None)
        return callable(is_fully_idle) and bool(is_fully_idle())

    def offered_pages(self) -> int:
        """count_pages() for a cache evicted in lockstep, if it is offered."""
        return self.count_pages() if self._offers_cache() else 0

    def defer_evict_pages(self, pages: int) -> int:
        """Record a higher priority's cache ask for the lockstep eviction.

        Under TP or PP one rank must not evict its replicated tree alone, so
        this evicts nothing; _shrink_in_lockstep evicts on every rank at once.
        A cache that is not offered records nothing: the decode gate asks it
        for a running request's pages while the scheduler is busy.
        """
        if self._offers_cache():
            self.priority_ask_pages = max(0, int(pages))
        return 0

    def take_priority_tokens(self) -> int:
        """Prefix-cache tokens the recorded priority ask wants evicted; clears it."""
        pages, self.priority_ask_pages = self.priority_ask_pages, 0
        if pages <= 0 or not self._offers_cache():
            return 0
        _, evictable, tokens_per_page = self._cache()
        if evictable is None:
            return 0
        return min(int(evictable()), pages * tokens_per_page)

    def shrink_tokens(self) -> int:
        """Prefix-cache tokens this rank would evict now for a pending shrink."""
        _, evictable, tokens_per_page = self._cache()
        excess = self.manager.shrink_excess_pages()
        if evictable is None or excess <= 0:
            return 0
        return min(int(evictable()), excess * tokens_per_page)

    def reclaim(self) -> None:
        cache, evictable, tokens_per_page = self._cache()
        if evictable is None:
            return
        manager = self.manager
        allocator: Any = getattr(cache, "token_to_kv_pool_allocator", None)
        excess = manager.shrink_excess_pages()
        while excess > 0:
            before = evictable()
            tokens = self._reclaim_tokens(excess, tokens_per_page)
            if before <= 0 or tokens <= 0:
                return
            owns_group = _can_own_free_group(allocator)
            if owns_group:
                # Free each pool's victims once, then recheck the quota.
                allocator.free_group_begin()
            try:
                _evict_shrink_tokens(cache, tokens, swa=self.swa)
            finally:
                if owns_group:
                    allocator.free_group_end()
            if evictable() >= before or _frees_are_deferred(allocator):
                # Nothing evicted, or the frees wait for the free group to
                # end: the next allocation or idle pass continues.
                return
            excess = manager.shrink_excess_pages()

    def _reclaim_tokens(self, excess: int, tokens_per_page: int) -> int:
        return excess * tokens_per_page


class _CompanionShrinkReclaimer(_PrefixCacheShrinkReclaimer):
    """Vote for prefix eviction while a companion backing's pool shrinks.

    A companion has no radix IDs of its own; freeing primary page IDs
    retires its references.
    """

    def __init__(self, scheduler: Any, companion: "CompanionHooks") -> None:
        super().__init__(scheduler, companion.manager)
        self.companion = companion
        self._previous_refs: dict[int, int] = {}
        self._previous_excess = 0
        self._previous_step = 0

    def shrink_tokens(self) -> int:
        excess = self.manager.shrink_excess_pages()
        refs, max_pages_per_run, packed = self.companion.shrink_geometry() if excess else ({}, 1, 1)
        if not refs:
            self._previous_refs.clear()
            return 0
        _, evictable, tokens_per_page = self._cache()
        available = int(evictable()) if evictable is not None else 0
        if not available:
            self._previous_refs.clear()
            return 0
        # The first victim could empty the sparsest tile. If a vote only
        # removed references, grow the next step toward the tiles actually
        # touched. A free, new placement, or changed excess starts a new probe.
        min_owners = min(refs.values())
        step = min_owners
        previous = self._previous_refs
        if self._previous_excess == excess and previous.keys() == refs.keys():
            touched = [count for tile, count in refs.items() if count < previous[tile]]
            if touched and all(count <= previous[tile] for tile, count in refs.items()):
                # Victim order can switch to an unrelated sparse tile at any
                # point. Bound speculative growth even for very dense tiles.
                step = max(step, min(min(touched), 2 * self._previous_step, math.isqrt(packed)))
        self._previous_refs = dict(refs)
        self._previous_excess = excess
        self._previous_step = step
        # Emptying excess pages removes at least excess * min_owners references.
        # One full ID removes at most one reference per physical page it spans.
        min_ids = -(-excess * min_owners // max_pages_per_run)
        # The adaptive probe only observed the previous victims' density.
        return min(available, max(min_ids, min(packed, step)) * tokens_per_page)

    def _reclaim_tokens(self, excess: int, tokens_per_page: int) -> int:
        # An excess companion page holds many IDs; size the step by them.
        return self.shrink_tokens()


class _QsaMambaShrinkReclaimer(_PrefixCacheShrinkReclaimer):
    """Vote only for inactive radix-owned state slots backed by this manager."""

    def shrink_tokens(self) -> int:
        scheduler = self._scheduler()
        if scheduler is None:
            return 0
        cache = scheduler.tree_cache
        slots_per_page = max(1, self.manager.page_size // self.manager.block_mem_size)
        return min(int(cache.mamba_evictable_size()), self.manager.shrink_excess_pages() * slots_per_page)


def _qsa_tree_state_manager(cache: Any) -> Any:
    # With INT8 checkpoints the tree evicts a different pool from live state.
    components = getattr(cache, "components", {})
    if not isinstance(components, dict):
        return None
    mamba = next((component for key, component in components.items()
                  if getattr(key, "name", None) == "MAMBA"), None)
    if mamba is None or not callable(getattr(cache, "mamba_evictable_size", None)):
        return None
    allocator = getattr(cache.kv_storage(), "_allocator", None)
    slots = getattr(allocator, "state_slots", None)
    manager = getattr(slots, "_budget_manager", None)
    pool = getattr(getattr(allocator, "state", None), "pool", None)
    if manager is None or getattr(pool, "kvcached_allocator", None) is not manager:
        return None
    return None if mamba.quantizes_checkpoints else manager


def _sglang_parallel_size(scheduler: Any) -> int:
    ps = scheduler_parallel(scheduler)
    return (int(getattr(ps, "tp_size", 1) or 1)
            * int(getattr(ps, "pp_size", 1) or 1))


def _token_kv_managers(allocator: Any, *, component: Optional[str] = None) -> List[Any]:
    """kvcached managers behind the scheduler's token KV allocator.

    Only token KV pools: SGLang allocates those while preparing a batch,
    outside any radix tree update, so evicting during their allocation is as
    safe as SGLang's own evict-before-alloc. Mamba slots are allocated in the
    middle of tree operations.
    """
    # DSV4 HiSparse keeps SWA IDs/backing on its logical allocator; its
    # separate device-cache allocator remains owned by native SGLang.
    allocator = getattr(allocator, "logical_attn_allocator", allocator)
    managers: List[Any] = []
    for alloc, owner in (
            (allocator, "full"),
            (getattr(allocator, "full_attn_allocator", None), "full"),
            (getattr(allocator, "swa_attn_allocator", None), "swa")):
        if component is not None and component != owner:
            continue
        manager = getattr(alloc, "kvcached_allocator", None)
        if manager is not None and all(manager is not m for m in managers):
            managers.append(manager)
    backings = [
        (getattr(allocator, "_kvcached_dsv4_backing", None), "swa"),
        (getattr(allocator, "_kvcached_dsv4_full_backing", None), "full"),
        (getattr(allocator, "_kvcached_dsa_mla_backing", None), "full"),
        (getattr(allocator, "_kvcached_dsa_index_backing", None), "full"),
    ]
    backings.extend((backing, "full") for backing in
                    getattr(allocator, "_kvcached_dsv4_full_backings", ()))
    backings.extend((backing, "swa") for backing in
                    getattr(allocator, "_kvcached_dsv4_swa_backings", ()))
    for backing, owner in backings:
        if component is not None and component != owner:
            continue
        manager = getattr(backing, "manager", None)
        if manager is not None and all(manager is not m for m in managers):
            managers.append(manager)
    return managers


def _token_companion(allocator: Any) -> Optional["CompanionHooks"]:
    """The companion bound to the main token pool's manager, if any."""
    index = getattr(allocator, "_pipeline_index", None)
    if index is not None:
        return index
    managers = _token_kv_managers(allocator)
    backing = getattr(managers[0], "_block_backing", None) if managers else None
    return backing if callable(getattr(backing, "shrink_geometry", None)) else None


def _register_shrink_reclaimers(scheduler: Any) -> List[_PrefixCacheShrinkReclaimer]:
    """Let the scheduler's token KV pools evict its prefix cache to shrink.

    Runs when the scheduler is built, so an allocation that applies a lower
    limit can reclaim before the scheduler has ever been idle.
    """
    reclaimers = getattr(scheduler, "_kvcached_shrink_reclaimers", None)
    if reclaimers is None:
        reclaimers = []
        # Ranks see a new limit at different iterations; one rank evicting
        # alone would make their radix caches, and so their batches, diverge.
        # Under TP or PP the ranks evict together from the idle hook instead
        # (_shrink_in_lockstep), so the manager gets no reclaimer of its own.
        lockstep = _sglang_lockstep_shrink_groups(scheduler)
        scheduler._kvcached_shrink_lockstep_groups = lockstep
        scheduler._kvcached_shrink_hicache = None
        if lockstep:
            from kvcached.integration.sglang.hicache_retention import shrink_trim_cache

            scheduler._kvcached_shrink_hicache = shrink_trim_cache(scheduler)
        if _sglang_parallel_size(scheduler) == 1 or lockstep:
            request_state = (_sglang_request_state(scheduler)
                             if not lockstep else None)
            if request_state is not None:
                def standby_reclaimable():
                    coordinator = getattr(scheduler, "beam_coordinator", None)
                    pending = getattr(coordinator, "pending_member_rows", None)
                    return (coordinator is None or callable(pending)
                            and pending(scheduler.running_batch) == 0)

                request_state.standby_reclaimable = standby_reclaimable
                request_state.register_reclaimers()
            for manager in _token_kv_managers(
                    getattr(scheduler, "token_to_kv_pool_allocator", None)):
                register = getattr(manager, "_register_shrink_reclaimer", None)
                if register is None or getattr(manager, "page_allocator", None) is None:
                    continue
                reclaimer = _PrefixCacheShrinkReclaimer(scheduler, manager)
                register_owner = getattr(manager, "_register_cache_owner", None)
                if not lockstep:
                    register(reclaimer.reclaim)
                    if register_owner is not None:
                        register_owner(reclaimer.count_pages, reclaimer.evict_pages)
                elif register_owner is not None:
                    # Offer the cache to higher priorities, but leave its
                    # eviction to the ranks' lockstep round.
                    register_owner(reclaimer.offered_pages, reclaimer.defer_evict_pages)
                reclaimers.append(reclaimer)
            # A companion (QSA's index, DSA's index-K) has no radix IDs of its
            # own. When only it exceeds its target, evict full prefixes; their
            # freed IDs retire its references.
            allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
            companion = _token_companion(allocator)
            if companion is not None:
                reclaimer = _CompanionShrinkReclaimer(scheduler, companion)
                register = getattr(companion.manager, "_register_shrink_reclaimer", None)
                if not lockstep and register is not None:
                    register(reclaimer.reclaim)
                reclaimers.append(reclaimer)
            if lockstep and getattr(allocator, "_pipeline_index", None) is not None:
                if scheduler._kvcached_shrink_hicache is None:
                    state = _qsa_tree_state_manager(scheduler.tree_cache)
                    if state is not None:
                        reclaimers.append(_QsaMambaShrinkReclaimer(scheduler, state))
        scheduler._kvcached_shrink_reclaimers = reclaimers
    return reclaimers


def _sglang_lockstep_shrink_groups(scheduler: Any) -> List[Any]:
    """CPU groups the TP and PP ranks evict over in lockstep; empty when they cannot.

    A single rank needs none. The stages of a pipeline run the same
    micro-batch in each slot of ``event_loop_pp``, so they reach the idle
    hook on the same pass, like TP ranks do. The PD loops and DP attention do
    not keep that order. With HiCache, whether a device prefix can go
    depends on the rank's own host pool, so an agreed count can still pick
    different victims; only a cache whose ranks agree on the victims
    themselves (#641) takes part, and only without a pipeline.
    """
    if _sglang_parallel_size(scheduler) == 1:
        return []
    cache = getattr(scheduler, "tree_cache", None)
    hicache = (getattr(scheduler, "enable_hierarchical_cache", False)
               or getattr(getattr(cache, "inner", cache), "cache_controller", None) is not None)
    if pipeline_stages() > 1:
        ps = scheduler_parallel(scheduler)
        mode = getattr(getattr(scheduler, "disaggregation_mode", None), "value", "null")
        if hicache or mode != "null" or int(getattr(ps, "attn_dp_size", 1) or 1) > 1 or pp_cpu_group() is None:
            return []
    elif hicache:
        from kvcached.integration.sglang.hicache_retention import shrink_trim_cache

        # Victim agreement needs its protocol installed.
        if shrink_trim_cache(scheduler) is None:
            return []
    return stage_cpu_groups()


# Idle passes between two lockstep shrink rounds. A pass count, not a clock:
# every rank must issue the all-reduce on the same pass.
_LOCKSTEP_SHRINK_INTERVAL = 8


def _agreed_shrink_tokens(reclaimers: Sequence[_PrefixCacheShrinkReclaimer],
                          groups: Sequence[Any], hicache: Any = None,
                          capacity: Any = None) -> List[int]:
    """Agree on full/SWA tokens and, without HiCache, inactive Mamba slots.

    Counts go by component, not by position: pipeline stages hold different
    layers and need not have the same pools. Every rank reduces, even one
    without a reclaimer, so the collective always matches. With HiCache
    the group also agrees on write policy and backup-pool support.

    Under a pipeline capacity decided by global rank 0, which every rank
    takes or none does, a shrink first returns the native list's surplus,
    so only the rest is evicted; and the last count is minus the smallest
    capacity any rank's shrink allows.

    Without HiCache, a fourth count says whether any rank's higher priority
    asked for its cache, so a rank without an ask still keeps what the
    eviction empties (_hold_priority_surplus).
    """
    # HiCache has two token counts followed by its policy flags. Only
    # device-only QSA registers a separate Mamba reclaimer. HiCache offers
    # no cache to higher priorities, so it needs no priority flag.
    counts = [0, 0] if hicache is not None else [0, 0, 0, 0]
    for reclaimer in reclaimers:
        slot = 2 if isinstance(reclaimer, _QsaMambaShrinkReclaimer) else int(reclaimer.swa)
        tokens = reclaimer.shrink_tokens()
        if capacity is not None and reclaimer.manager is capacity.allocator.kvcached_allocator:
            tokens = min(tokens, capacity.shrink_evict_tokens())
        priority = reclaimer.take_priority_tokens()
        if hicache is None and priority > 0:
            counts[3] = 1
        counts[slot] = max(counts[slot], tokens, priority)
    if hicache is not None:
        from kvcached.integration.sglang.hicache_retention import _backup_host_pool, _write_through

        through = _write_through(hicache)
        counts += [int(through), int(not through), int(not through and _backup_host_pool(hicache) is None)]
    if capacity is not None:
        counts.append(-capacity.shrink_cap())
    return reduce_counts(counts, groups, "MAX")


def _hold_hicache_shrink(scheduler: Any, agreed: Sequence[int]) -> bool:
    """Hold HiCache shrinks when ranks cannot agree on safe write-back victims.

    Ranks on different policies cannot agree on what a victim is. The flags
    come from one reduce, so every rank decides alike. While they hold, the
    pools report a lower max unsupported to kvctl and only cap growth.
    """
    hold = bool((agreed[2] and agreed[3]) or agreed[4])
    if hold != getattr(scheduler, "_kvcached_hicache_shrink_held", False):
        scheduler._kvcached_hicache_shrink_held = hold
        if hold:
            reason = "unsupported write-back host pool" if agreed[4] else "different HiCache write policies"
            logger.warning("Holding KV pool shrinks: %s", reason)
        for manager in getattr(scheduler, "_kvcached_control_managers", ()):
            control = getattr(manager, "_runtime_control", None)
            if control is not None:
                control.hold_shrink(hold)
    return hold


@contextlib.contextmanager
def _hold_priority_surplus(reclaimers: Sequence[_PrefixCacheShrinkReclaimer],
                           asked: bool) -> Iterator[None]:
    """Release only each rank's own priority allowance during a lockstep eviction.

    Every rank evicts the largest ask, but its ledger may have asked it for
    fewer pages, or none. free() releases empty pages to the allocator unless
    a priority reclaim is active, and a full or disabled reserve unmaps them,
    so a rank could drop below its floor. Mark the reclaim active for the
    eviction: free() then releases up to the allowance of this rank's last
    plan and keeps the rest mapped. A shrinking pool still releases.
    """
    held = []
    if asked:
        for manager in {id(r.manager): r.manager for r in reclaimers}.values():
            if (getattr(manager, "_priority_reclaim_group", None) is None
                    and not getattr(manager, "in_shrink", False)):
                held.append((manager, getattr(manager, "_priority_reclaim_active", False)))
                manager._priority_reclaim_active = True
    try:
        yield
    finally:
        for manager, active in held:
            manager._priority_reclaim_active = active


def _shrink_in_lockstep(scheduler: Any, reclaimers: Sequence[_PrefixCacheShrinkReclaimer],
                        groups: Sequence[Any]) -> None:
    """Evict prefix cache for a pending shrink on every TP and PP rank at once.

    Each rank reads its own GPU's limit, so the ranks enter a shrink at
    different iterations and must not evict alone. They do reach the idle
    hook on the same iteration, since they run the same batches. Every
    _LOCKSTEP_SHRINK_INTERVAL passes, one MAX all-reduce agrees on how many
    tokens the full and the SWA pool evict, and every rank evicts that many,
    once per component. Without HiCache this is native eviction: the trees
    are replicated, so the ranks drop the same prefixes even though each
    frees its own pages. With HiCache, whether a prefix can go depends on
    the rank's own host backups, so the ranks agree on the victims
    themselves (#641) in bounded steps, one per idle pass, until the trim
    reaches a verdict. Each of those passes reduces the counts again and
    drops the trim once no rank needs space. A rank whose own limit is not
    lower yet simply keeps those pages mapped.
    """
    passes = getattr(scheduler, "_kvcached_lockstep_idle_passes", 0) + 1
    scheduler._kvcached_lockstep_idle_passes = passes
    from kvcached.integration.sglang import hicache_retention

    hicache = getattr(scheduler, "_kvcached_shrink_hicache", None)
    pending = hicache is not None and hicache_retention.parallel_hicache_trim_pending(hicache)
    if not pending and passes % _LOCKSTEP_SHRINK_INTERVAL:
        return
    capacity = getattr(getattr(scheduler, "token_to_kv_pool_allocator", None),
                       "_kvcached_capacity", None)
    priority_asked = any(reclaimer.priority_ask_pages for reclaimer in reclaimers)
    agreed = _agreed_shrink_tokens(reclaimers, groups, hicache, capacity)
    if capacity is not None:
        # Same pass, same reduce: every rank lowers K alike.
        capacity.lower_to(-agreed.pop())
    held = hicache is not None and _hold_hicache_shrink(scheduler, agreed)
    if pending:
        # A HiCache trim does bounded work per pass. The ranks started it on
        # the same pass and its verdicts are group votes, so they continue
        # and finish it together. kvctl may have raised the limit since the
        # trim began, so it continues only while some rank still needs space.
        # A partial raise keeps the old target, since a new one would restart
        # the plan's index; the check on the next pass bounds the excess to
        # one poll.
        if agreed[0] > 0 and not held:
            hicache_retention.evict_parallel_hicache(hicache, 0)
        else:
            hicache_retention.cancel_parallel_hicache_trim(hicache)
    else:
        # Pipeline stages share the logical prefix tree even when a stage
        # has no local backing pool for the component that requested space.
        full, swa = agreed[:2]
        if hicache is not None:
            if full and not held:
                hicache_retention.evict_parallel_hicache(hicache, full)
        else:
            mamba = agreed[2]
            with _hold_priority_surplus(reclaimers, bool(agreed[3])):
                if mamba:
                    # Native eviction credits checkpoints freed by full-prefix
                    # victims against the same call's Mamba demand.
                    params = _sglang_evict_params_cls()(num_tokens=full, mamba_num=mamba)
                    evict_prefix_cache(scheduler.tree_cache, params)
                elif full:
                    _evict_shrink_tokens(scheduler.tree_cache, full, swa=False)
                if swa:
                    _evict_shrink_tokens(scheduler.tree_cache, swa, swa=True)
    if capacity is not None:
        capacity.trim()  # evicted pages stay on the native list until here
    for reclaimer in reclaimers:
        if reclaimer.manager.in_shrink:
            # No reclaimer is registered, so this only releases the pages
            # the eviction emptied and completes the shrink.
            reclaimer.manager.reclaim_for_shrink()
    if priority_asked:
        # Hand the pages this eviction emptied to the higher priority now,
        # not on the idle hook's next reclaim. A rank only a peer's ask made
        # evict keeps them mapped, as for a peer's shrink.
        _sglang_reclaim_for_priority(scheduler)


def _sglang_reclaim_for_priority(scheduler: Any) -> int:
    """Release what higher priorities ask of this rank's token pool (#585).

    Returns the pages still asked of running requests. Under TP or PP the
    cache owner only records the cache ask; every rank evicts it together in
    _shrink_in_lockstep, as it does the cache a lowered target needs.
    """
    for reclaimer in getattr(scheduler, "_kvcached_shrink_reclaimers", None) or ():
        # Only this reclaim's plan stands: a plan without a cache ask never
        # calls the owner, so an earlier ask must not outlive it.
        reclaimer.priority_ask_pages = 0
    manager = _sglang_demand_manager(scheduler)
    if (getattr(manager, "_priority_reclaim_group", None) is not None
            and _frees_are_deferred(getattr(scheduler, "token_to_kv_pool_allocator", None))):
        return 0  # Keep the previous shared allowance until native grouped frees finish.
    reclaim = getattr(manager, "reclaim_for_priority", None)
    if reclaim is None:
        return 0
    try:
        return int(reclaim())
    except Exception as error:  # never fail a scheduling round
        logger.warning("Could not release KV memory for a higher priority: %s", error)
        return 0


def _apply_kvcached_limits_on_idle(scheduler: Any) -> None:
    scheduler._kvcached_idle_hook_ran = True
    request_state = getattr(getattr(scheduler, "req_to_token_pool", None),
                            "_kvcached_dsv4_request_state", None)
    if request_state is not None:
        pending_rows = getattr(getattr(scheduler, "beam_coordinator", None),
                               "pending_member_rows", None)
        # A beam can own promised backing before native member-row allocation.
        # Unknown pending state conservatively retains the standby leases.
        keep = not callable(pending_rows) or pending_rows(scheduler.running_batch) > 0
        request_state.reclaim_on_idle(keep_standby=keep)
    for manager in getattr(scheduler, "_kvcached_control_managers", ()):
        manager.apply_resize_target()
    now = time.monotonic()
    if now - getattr(scheduler, "_kvcached_idle_reclaim_at", 0.0) >= 0.05:
        # An idle scheduler holds no running requests; its empty pages and
        # cache go to a higher priority that asks for them.
        scheduler._kvcached_idle_reclaim_at = now
        _register_shrink_reclaimers(scheduler)
        # The last round posted its levels before its last requests finished.
        manager = _sglang_demand_manager(scheduler)
        post_levels = getattr(manager, "post_reclaimable_levels", None)
        if post_levels is not None:
            try:
                post_levels()
            except Exception as error:
                logger.warning("Could not post KV reclaimable levels: %s", error)
        _sglang_reclaim_for_priority(scheduler)
    reclaimers = _register_shrink_reclaimers(scheduler)
    groups = getattr(scheduler, "_kvcached_shrink_lockstep_groups", None)
    if groups:
        # The control managers above already applied their published limits.
        _shrink_in_lockstep(scheduler, reclaimers, groups)
        return
    for reclaimer in reclaimers:
        manager = reclaimer.manager
        # kvctl publishes a target; set_memory_limit() bumps a revision.
        limits = (manager.page_allocator.get_resize_target(),
                  getattr(manager, "_memory_limit_revision", -1))
        changed = limits != reclaimer.seen_limits
        if changed:
            reclaimer.seen_limits = limits
            manager.apply_resize_target()
        if manager.in_shrink and (changed or now - reclaimer.last_attempt >= 1.0):
            reclaimer.last_attempt = now
            manager.reclaim_for_shrink()


class _SGLangPrefixRetentionUpdate(NamedTuple):
    assignment: Optional[Dict[str, Any]]
    error: Optional[str]


def _wrap_sglang_retention_broadcast(
    original: Callable[..., Any], *, attention_groups: bool = False,
) -> Callable[..., Any]:
    """Carry retention on the existing request broadcast, including idle polls."""
    @functools.wraps(original)
    def wrapped(data: Any, *args: Any, **kwargs: Any) -> Any:
        if not enable_kvcached() or pipeline_stages() != 1:
            return original(data, *args, **kwargs)
        groups = queue_cpu_groups()
        leader = all(torch.distributed.get_rank(group) == 0 for group in groups)
        final_broadcast = True
        if not attention_groups:
            src = kwargs.get("src", args[2] if len(args) > 2 else 0)
            leader &= torch.distributed.get_rank() == src
            group = kwargs.get("dist_group", args[1] if len(args) > 1 else None)
            # Older receivers broadcast along TP then CP separately. Keep
            # the assignment in flight until the last queue group receives it.
            final_broadcast = not groups or group is groups[-1] or all(group is not peer for peer in groups)
        update = None
        error = None
        if leader and not (data and isinstance(data[-1], _SGLangPrefixRetentionUpdate)):
            try:
                update = _read_prefix_cache_retention_update(throttle=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                error = str(exc)
        if update is not None or error is not None:
            data = [*(data or []), _SGLangPrefixRetentionUpdate(update, error)]
        result = original(data, *args, **kwargs)
        if final_broadcast and result and isinstance(result[-1], _SGLangPrefixRetentionUpdate):
            assignment = result.pop()
            if assignment.error is not None:
                raise RuntimeError(f"Cannot read prefix retention control: {assignment.error}")
            _apply_prefix_cache_retention_update(assignment.assignment)
        return result

    return wrapped


class SchedulerIdleLimitPatch(VersionAwarePatch, BasePatch):
    """Apply lowered kvcached limits while the SGLang scheduler is idle.

    `kvctl limit` and set_memory_limit() only record a limit, and the next
    allocation applies it, so an idle server kept its whole prefix cache
    mapped. The idle hook runs on the scheduler thread, which owns the radix
    cache. The prefix cache reclaimers are registered when the scheduler is
    built.
    """

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_idle_limit"

    def apply(self, sched_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_idle_hook(sched_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_idle_hook(self, sched_mod: types.ModuleType) -> bool:
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False
        receiver = sched_mod.SchedulerRequestReceiver
        module = importlib.import_module(receiver.__module__)
        for broadcast_name in ("broadcast_pyobj", "attn_cp_tp_broadcast_pyobj"):
            broadcast = getattr(module, broadcast_name, None)
            marker = "__kvcached_prefix_retention_broadcast__"
            if broadcast is None or self._is_already_patched(broadcast, marker):
                continue
            wrapped = _wrap_sglang_retention_broadcast(
                broadcast, attention_groups=broadcast_name == "attn_cp_tp_broadcast_pyobj")
            self._mark_as_patched(wrapped, marker)
            setattr(module, broadcast_name, wrapped)
        receive = getattr(receiver, "recv_requests", None)
        marker = "__kvcached_scheduler_retention_receive__"
        if receive is not None and not self._is_already_patched(receive, marker):

            @functools.wraps(receive)
            def _wrapped_receive(sched_self: Any, *args: Any, **kwargs: Any) -> Any:
                result = receive(sched_self, *args, **kwargs)
                if (enable_kvcached() and pipeline_stages() == 1
                        and not queue_cpu_groups()):
                    _apply_prefix_cache_retention_update(
                        _read_prefix_cache_retention_update(throttle=True))
                return result

            self._mark_as_patched(_wrapped_receive, marker)
            receiver.recv_requests = _wrapped_receive
        # SGLang 0.5.20 calls on_idle; earlier releases (e.g. 0.5.10) call
        # self_check_during_idle.
        name = next((name for name in ("on_idle", "self_check_during_idle")
                     if callable(getattr(Scheduler, name, None))), None)
        if name is None:
            self.logger.warning("No SGLang scheduler idle hook found")
            return False

        original_init = Scheduler.__init__
        init_marker = "__kvcached_scheduler_idle_limit_init__"
        if not self._is_already_patched(original_init, init_marker):

            @functools.wraps(original_init)
            def _patched_init(sched_self: Any, *args: Any, **kwargs: Any) -> None:
                original_init(sched_self, *args, **kwargs)
                if enable_kvcached():
                    reclaimers = _register_shrink_reclaimers(sched_self)
                    from kvcached.runtime_control import initialize_runtime_controls

                    token_managers = _token_kv_managers(
                        getattr(sched_self, "token_to_kv_pool_allocator", None))
                    request_state = _sglang_request_state(sched_self)
                    managed = token_managers + (request_state.managers() if request_state is not None else [])
                    # The index shares the token pool's budget. Only the main
                    # pool uses radix IDs for the shrink callbacks registered above.
                    index = getattr(token_managers[0], "_block_backing", None) if token_managers else None
                    ranks = _sglang_parallel_size(sched_self)
                    control_options: dict[str, Any] = {}
                    pipeline = getattr(scheduler_parallel(sched_self), "pp_size", 1) > 1
                    if pipeline:
                        from kvcached.integration.sglang.scheduler.pipeline import (
                            sum_pipeline_counts,
                        )

                        control_options["count_participants"] = functools.partial(
                            sum_pipeline_counts, sched_self)
                    # Under TP or PP only pools the ranks reclaim in lockstep
                    # may shrink; others keep the native cap on growth.
                    shrinkable = ([*managed, *(reclaimer.manager for reclaimer in reclaimers)] if ranks == 1 else
                                  [reclaimer.manager for reclaimer in reclaimers
                                   # HiCache victim agreement covers only the full component.
                                   if not (reclaimer.swa and sched_self._kvcached_shrink_hicache is not None)]
                                  if sched_self._kvcached_shrink_lockstep_groups else [])
                    hicache = getattr(sched_self, "_kvcached_shrink_hicache", None)
                    if hicache is not None:
                        # Publish capability only after every rank has checked
                        # its layout and policy, even if the server never idles.
                        agreed = _agreed_shrink_tokens((), sched_self._kvcached_shrink_lockstep_groups, hicache)
                        control_options["initially_held"] = _hold_hicache_shrink(sched_self, agreed)
                    sched_self._kvcached_control_managers = initialize_runtime_controls(
                        "sglang", ranks=ranks, **control_options,
                        can_shrink=lambda manager: any(
                            manager is member for member in shrinkable))
                    if index is not None:
                        from kvcached.priority_reclaim import PriorityReclaimGroup

                        overlap = getattr(sched_self, "enable_overlap", None)
                        if overlap is None:
                            from sglang.srt.runtime_context import get_schedule

                            overlap = get_schedule().launches_before_result
                        index.forward_stream = (sched_self.tp_worker.model_runner.forward_stream
                                                if overlap or pipeline
                                                else sched_self.schedule_stream)
                        members = (*token_managers, index.manager)
                        passive = tuple(pool for pool in sched_self._kvcached_control_managers if pool not in members)
                        PriorityReclaimGroup(members, report_only=ranks > 1, passive=passive)
                    elif len(managed) > 1 and (
                            ranks == 1 or _sglang_dsv4_demand_allocator(sched_self) is not None):
                        from kvcached.priority_reclaim import PriorityReclaimGroup

                        PriorityReclaimGroup(tuple(managed), report_only=ranks > 1)

            self._mark_as_patched(_patched_init, init_marker)
            Scheduler.__init__ = _patched_init

        original = getattr(Scheduler, name)
        if self._is_already_patched(original):
            return True

        @functools.wraps(original)
        def _wrapped(sched_self: Any, *args: Any, **kwargs: Any) -> Any:
            if enable_kvcached():
                _apply_kvcached_limits_on_idle(sched_self)
            return original(sched_self, *args, **kwargs)

        self._mark_as_patched(_wrapped)
        setattr(Scheduler, name, _wrapped)
        return True


def _prefix_cache_completion_name(cache_cls: Any) -> str:
    # From 0.5.21 release_kv_cache invokes on_release after unpinning KV.
    return "on_release" if hasattr(cache_cls, "on_release") else "cache_finished_req"


def _wrap_prefix_cache_completion(
    patch: BasePatch,
    cache_cls: Any,
    original_cache_finished: Callable[..., Any],
    completion_name: str = "cache_finished_req",
) -> None:
    @functools.wraps(original_cache_finished)
    def wrapped_cache_finished(cache: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_cache_finished(cache, *args, **kwargs)
        cache._enforce_prefix_cache_retention(
            get_prefix_cache_retention_limit())
        return result

    patch._mark_as_patched(wrapped_cache_finished)
    setattr(cache_cls, completion_name, wrapped_cache_finished)


def _install_prefix_cache_retention_hooks(
    patch: BasePatch,
    cache_cls: Any,
    original_cache_finished: Callable[..., Any],
    enforce: Callable[[Any, int], None],
) -> None:
    """Install the common runtime retention hooks on one cache adapter."""
    name = _prefix_cache_completion_name(cache_cls)

    def is_builtin_cache(cache: Any) -> bool:
        if type(cache) is cache_cls:
            return True
        # PureSWA uses the ordinary RadixCache release and eviction hooks.
        pure_swa = sys.modules.get("sglang.srt.mem_cache.pure_swa_radix_cache")
        return type(cache) is getattr(pure_swa, "PureSWARadixCache", None)

    if name == "on_release":
        from kvcached.integration.sglang.hicache_retention import (
            _write_through,
            parallel_cache,
        )

        @functools.wraps(enforce)
        def enforce_device_cache(cache: Any, limit: int) -> None:
            if not is_builtin_cache(cache) or getattr(cache, "linker", None) is not None:
                return
            controller = getattr(cache, "cache_controller", None)
            if controller is None:
                if getattr(cache, "_storage_attachment", None) is None:
                    enforce(cache, limit)
                return

            # Unified HiCache creates a storage attachment even for CPU-only
            # backups. A single rank can use native eviction after unpinning.
            # Distributed caches need an agreed victim set at the shared poll.
            if (patch.target_class == "UnifiedRadixCache"
                    and not getattr(cache, "enable_storage", True)
                    and not getattr(controller, "enable_storage", True)
                    and _write_through(cache) and not parallel_cache(cache)):
                enforce(cache, limit)

        cache_cls._enforce_prefix_cache_retention = enforce_device_cache
        for close in ("release_session", "release_radix_session"):
            original_close = vars(cache_cls).get(close)
            if original_close is not None:
                _wrap_prefix_cache_completion(patch, cache_cls, original_close, close)
    else:
        cache_cls._enforce_prefix_cache_retention = enforce
    _wrap_prefix_cache_completion(patch, cache_cls, original_cache_finished, name)
    original_init = cache_cls.__init__
    marker = "__kvcached_retention_registration__"
    if patch._is_already_patched(original_init, marker):
        return

    @functools.wraps(original_init)
    def wrapped_init(cache: Any, *args: Any, **kwargs: Any) -> None:
        original_init(cache, *args, **kwargs)
        if name != "on_release" or is_builtin_cache(cache):
            prefix_cache_retention._policy.register(cache)

    patch._mark_as_patched(wrapped_init, marker)
    cache_cls.__init__ = wrapped_init


class RadixCacheLimitPatch(VersionAwarePatch, BasePatch):
    """Enforce KVCACHED_MAX_CACHED_TOKENS limit on SGLang's RadixCache.

    After each finished request is inserted into the radix cache, if the
    evictable (cached) size exceeds the configured limit, immediately evict
    down to that limit.  This prevents the cache from consuming all KV pool
    capacity and leaves headroom for running requests.

    KVCACHED_MAX_CACHED_TOKENS semantics:
      < 0  → unlimited; the installed runtime hook is a no-op.
      == 0 → disabled; every cached entry is evicted immediately on insert.
      > 0  → cap evictable size at this many tokens.
    """

    library = "sglang"
    target_module = "sglang.srt.mem_cache.radix_cache"
    target_class = "RadixCache"
    patch_name = "radix_cache_limit"

    def apply(self, radix_cache_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False

        return self.patch_radix_cache_limit(radix_cache_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_radix_cache_limit(self, radix_cache_mod: types.ModuleType) -> bool:
        RadixCache = self._get_target_class(radix_cache_mod)
        if RadixCache is None:
            return False

        original_cache_finished = getattr(RadixCache, _prefix_cache_completion_name(RadixCache), None)
        if original_cache_finished is None:
            self.logger.warning("RadixCache request completion hook not found")
            return False

        if self._is_already_patched(original_cache_finished):
            self.logger.debug("RadixCache request completion already patched")
            return True

        EvictParams = radix_cache_mod.EvictParams

        def _enforce(self_rc: Any, limit_tokens: int) -> None:
            if limit_tokens < 0:
                return
            excess = self_rc.evictable_size_ - limit_tokens
            if excess <= 0:
                return
            evict_prefix_cache(
                self_rc, EvictParams(num_tokens=excess)
            )

        _install_prefix_cache_retention_hooks(
            self, RadixCache, original_cache_finished, _enforce)

        original_reset = RadixCache.reset

        @functools.wraps(original_reset)
        def _wrapped_reset(
            self_rc: Any, *args: Any, **kwargs: Any
        ) -> Any:
            result = original_reset(self_rc, *args, **kwargs)
            self_rc._kvcached_radix_block_index = None
            return result

        self._mark_as_patched(
            _wrapped_reset, "__kvcached_radix_block_index_reset__"
        )
        RadixCache.reset = _wrapped_reset  # type: ignore

        logger.info(
            "[kvcached] RadixCache retention limit initialized at %d tokens",
            get_prefix_cache_retention_limit(),
        )
        return True


class PureSWARadixCacheLimitPatch(RadixCacheLimitPatch):
    """PureSWA inherits RadixCache's evictable count but overrides request completion."""

    target_module = "sglang.srt.mem_cache.pure_swa_radix_cache"
    target_class = "PureSWARadixCache"
    patch_name = "pure_swa_radix_cache_limit"

    @version_range(">=0.5.15,<0.5.21.dev0")
    def patch_radix_cache_limit(self, module: types.ModuleType) -> bool:
        cache_cls = self._get_target_class(module)
        if not callable(getattr(cache_cls, "_enforce_prefix_cache_retention", None)):
            return False
        original = vars(cache_cls).get("cache_finished_req")
        if original is None:
            return False
        if not self._is_already_patched(original):
            _wrap_prefix_cache_completion(self, cache_cls, original)
        return True


class _FullTokenCacheLimitPatch(RadixCacheLimitPatch):
    """Enforce KVCACHED_MAX_CACHED_TOKENS on a prefix cache that is not a
    RadixCache subclass, so RadixCacheLimitPatch alone leaves it unbounded.
    FULL counts full-attention tokens, like RadixCache.evictable_size_.
    Caches with native SWA accounting may opt into an independent SWA limit.
    """

    supports_swa_limit = False

    @version_range(SGLANG_ALL_RANGE)
    def patch_radix_cache_limit(self, radix_cache_mod: types.ModuleType) -> bool:
        cache_cls = self._get_target_class(radix_cache_mod)
        if cache_cls is None:
            return False

        original_cache_finished = getattr(cache_cls, _prefix_cache_completion_name(cache_cls), None)
        if original_cache_finished is None:
            self.logger.warning("%s request completion hook not found", self.target_class)
            return False

        if self._is_already_patched(original_cache_finished):
            return True

        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        max_swa = MAX_CACHED_SWA_TOKENS if self.supports_swa_limit and enable_kvcached() else -1
        # SGLang 1.x names each window sub-pool; 0.5.x has a single SWA count.
        windowed = hasattr(EvictParams(), "window_num_tokens")
        if max_swa >= 0:
            # PatchManager treats patch-time exceptions as optional hook failures.
            # Validate only when SGLang constructs the selected cache.
            original_init = cache_cls.__init__
            accounting = (("window_sub_pools", "window_evictable_size") if windowed
                          else ("swa_evictable_size",))

            @functools.wraps(original_init)
            def checked_init(cache: Any, *args: Any, **kwargs: Any) -> None:
                if not all(callable(getattr(cache, name, None)) for name in accounting):
                    raise KVCachedConfigError(
                        "KVCACHED_MAX_CACHED_SWA_TOKENS requires native SWA cache "
                        "accounting; set it to -1 to retain FULL-only cache limits"
                    )
                if not windowed:
                    try:
                        EvictParams(num_tokens=0, swa_num_tokens=0)
                    except TypeError as exc:
                        raise KVCachedConfigError(
                            "KVCACHED_MAX_CACHED_SWA_TOKENS requires native SWA eviction "
                            "parameters; set it to -1 to retain FULL-only cache limits"
                        ) from exc
                original_init(cache, *args, **kwargs)

            cache_cls.__init__ = checked_init

        def _swa_demand(self_rc: Any) -> Dict[str, Any]:
            if max_swa < 0:
                return {}
            if windowed:
                # Each window sub-pool is held to the same limit.
                windows = {name: size - max_swa for name, _ in self_rc.window_sub_pools()
                           if (size := self_rc.window_evictable_size(name)) > max_swa}
                return {"window_num_tokens": windows} if windows else {}
            swa_excess = self_rc.swa_evictable_size() - max_swa
            return {"swa_num_tokens": swa_excess} if swa_excess > 0 else {}

        def _enforce(self_rc: Any, limit_tokens: int) -> None:
            excess = max(0, self_rc.full_evictable_size() - limit_tokens) if limit_tokens >= 0 else 0
            swa_demand = _swa_demand(self_rc)
            if swa_demand:
                # FULL eviction can also free SWA. Submit both demands together.
                evict_prefix_cache(self_rc, EvictParams(num_tokens=excess, **swa_demand))
            elif excess:
                evict_prefix_cache(self_rc, EvictParams(num_tokens=excess))

        if max_swa >= 0:
            setattr(_enforce, "_kvcached_max_swa_tokens", max_swa)
        _install_prefix_cache_retention_hooks(
            self, cache_cls, original_cache_finished, _enforce)

        original_reset = getattr(cache_cls, "reset", None)
        if self.target_class == "UnifiedRadixCache" and original_reset is not None:
            @functools.wraps(original_reset)
            def wrapped_reset(cache: Any, *args: Any, **kwargs: Any) -> Any:
                result = original_reset(cache, *args, **kwargs)
                cache._kvcached_radix_block_index = None
                return result

            self._mark_as_patched(wrapped_reset)
            cache_cls.reset = wrapped_reset

        logger.info(
            "[kvcached] %s retention limits initialized at FULL=%d, SWA=%d tokens",
            self.target_class, get_prefix_cache_retention_limit(), max_swa,
        )
        return True


class UnifiedRadixCacheLimitPatch(_FullTokenCacheLimitPatch):
    """SGLang's unified cache for hybrid SWA/Mamba and ordinary radix caching."""

    target_module = "sglang.srt.mem_cache.unified_radix_cache"
    target_class = "UnifiedRadixCache"
    patch_name = "unified_radix_cache_limit"
    supports_swa_limit = True


class SWARadixCacheLimitPatch(_FullTokenCacheLimitPatch):
    """Hybrid SWA models (gpt-oss, Gemma) use SWARadixCache up to 0.5.15."""

    target_module = "sglang.srt.mem_cache.swa_radix_cache"
    target_class = "SWARadixCache"
    patch_name = "swa_radix_cache_limit"
    supports_swa_limit = True


class MambaRadixCacheLimitPatch(_FullTokenCacheLimitPatch):
    """Hybrid Mamba models (Qwen3-Next, Qwen3.5) use MambaRadixCache up to
    0.5.15."""

    target_module = "sglang.srt.mem_cache.mamba_radix_cache"
    target_class = "MambaRadixCache"
    patch_name = "mamba_radix_cache_limit"
