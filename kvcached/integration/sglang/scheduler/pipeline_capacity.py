# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Global rank 0 decides a pipeline's KV capacity, as vLLM's scheduler does.

SGLang's pipeline stages stay consistent only if the allocator answers from
logical state, but kvcached reports each GPU's own headroom. So every rank
reports ``K - used`` pages. Rank 0 (stage 0, TP rank 0) picks ``K`` each
round, has every rank's listener hold ``K`` pages before ``K`` rises, and
sends ``K`` with the round's requests so every rank applies it in the same
round. Freed pages stay on SGLang's native free list, so ``K - used`` is
always backed and the rounds run no collective.

A hybrid linear-attention pool's Mamba state slots are a second count
``S`` under the same scheme: each stage holds its own layers' state.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Protocol, Tuple

from kvcached.integration.sglang.scheduler.admission import admission_module, running_limit
from kvcached.utils import get_kvcached_logger

if TYPE_CHECKING:
    from kvcached.integration.sglang.native.allocator import (
        PipelineMambaSlotsMixin,
        PipelineNativeAllocatorMixin,
    )

logger = get_kvcached_logger()

GROW_CMD = "kvcached_sglang_pp_grow"
# Seconds rank 0 waits after a rank fell short before it asks again.
GROW_RETRY_S = 0.5


@dataclass(frozen=True)
class CapacityMarker:
    """The capacities decided for the round whose requests carry it:
    ``(K,)``, or ``(K, S)`` over a hybrid pool."""

    caps: Tuple[int, ...]
    seq: int

    @property
    def k(self) -> int:
        return self.caps[0]


class NativeList(Protocol):
    """A native free list a pipeline rank fills from kvcached."""

    manager: Any  # the kvcached allocator its IDs come from

    @property
    def held(self) -> int:
        """Taken from kvcached: in use or on the list."""

    def used(self) -> int: ...
    def add(self, ids: List[int]) -> None: ...
    def trim(self, keep: int) -> int: ...


class _Pages:
    """The paged allocator's free list as a ``NativeList``."""

    def __init__(self, allocator: "PipelineNativeAllocatorMixin") -> None:
        self.allocator = allocator
        self.manager = allocator.kvcached_allocator

    @property
    def held(self) -> int:
        return self.allocator.held_pages

    def used(self) -> int:
        return self.allocator.used_pages()

    def add(self, ids: List[int]) -> None:
        self.allocator.add_native_pages(ids)

    def trim(self, keep: int) -> int:
        return self.allocator.trim_native_pages(keep)


def _take(manager: Any, count: int) -> List[int]:
    """Up to ``count`` IDs from kvcached, fewer if it is short."""
    count = min(count, int(manager.available_size()))
    return list(manager.alloc(count) or []) if count > 0 else []


class _Count:
    """One count rank 0 decides, ``K`` pages or ``S`` Mamba slots, and
    what this rank holds for it. Callers hold the capacity's lock."""

    def __init__(self, name: str, native: NativeList, min_slack: int) -> None:
        self.name = name
        self.native = native
        self.min_slack = min_slack
        self.cap = 0
        # IDs a grow took, until the next marker puts them on the list.
        self.pending: List[int] = []
        # Never trim below what a grow reported until its marker arrives.
        self.floor = 0

    def slack(self, need: int) -> int:
        """Headroom over the need, so a few arrivals do not each ask every rank."""
        return max(self.min_slack, need // 8)

    def held(self) -> int:
        return self.native.held + len(self.pending)

    def grow(self, target: int) -> int:
        self.pending.extend(_take(self.native.manager, target - self.held()))
        self.floor = max(self.floor, self.held())
        return self.held()

    def apply(self, cap: int, rank: str) -> None:
        ids, self.pending = self.pending, []
        self.native.add(ids)
        self.cap = cap
        # A clear() may have dropped what a grow took for this marker.
        self.native.add(_take(self.native.manager, cap - self.native.held))
        if self.native.held < cap:
            raise RuntimeError(f"{self.name} capacity {cap} exceeds the "
                               f"{self.native.held} rank {rank} holds")

    def trim(self) -> int:
        return self.native.trim(max(self.cap, self.floor, self.native.used()))

    def reset(self) -> None:
        """The pool's clear() returned everything, pending IDs included."""
        self.cap, self.pending, self.floor = 0, [], 0

    def lowered(self, target: int) -> int:
        """The cap, lowered once it is well above ``target``. The gap
        between growing and lowering keeps it from swinging every round."""
        if self.cap > target + 2 * self.slack(target):
            return target + self.slack(target)
        return self.cap


class PipelineCapacity:
    def __init__(self, scheduler: Any, allocator: "PipelineNativeAllocatorMixin",
                 parallel: Any, slots: Optional["PipelineMambaSlotsMixin"] = None) -> None:
        self.scheduler = scheduler
        self.allocator = allocator
        self.page_size = int(allocator.page_size)
        self.pp_rank, self.tp_rank = parallel.pp_rank, parallel.tp_rank
        self.rank = f"pp{self.pp_rank}/tp{self.tp_rank}"
        self.decider = self.pp_rank == 0 and self.tp_rank == 0
        self.peers = [(pp, tp) for pp in range(parallel.pp_size) for tp in range(parallel.tp_size)
                      if (pp, tp) != (self.pp_rank, self.tp_rank)]
        self.pages = _Count("KV", _Pages(allocator), min_slack=32)
        # A slot holds a request's whole recurrent state, often a page or more.
        self.slot_allocator = slots
        self.slots = None if slots is None else _Count("Mamba slot", slots, min_slack=4)
        self.counts = [self.pages] if self.slots is None else [self.pages, self.slots]
        # The listener thread grows while the scheduler thread applies and trims.
        self.lock = threading.RLock()
        # The newest grow a floor stands for.
        self.floor_seq = 0
        # Rank 0 only.
        self.seq = 0
        self.short_until = 0.0

    @property
    def k(self) -> int:
        return self.pages.cap

    # Every rank -----------------------------------------------------------

    def grow(self, targets: List[int], seq: int) -> List[int]:
        """Hold each count's target, or as much as kvcached gives. Listener thread."""
        with self.lock:
            self.floor_seq = max(self.floor_seq, seq)
            return [count.grow(target) for count, target in zip(self.counts, targets)]

    def apply(self, marker: CapacityMarker) -> None:
        """Adopt the round's capacities. Scheduler thread, before it schedules."""
        with self.lock:
            if marker.seq >= self.floor_seq:
                for count in self.counts:
                    count.floor = 0
            for count, cap in zip(self.counts, marker.caps):
                count.apply(cap, self.rank)
            self.trim()

    def trim(self) -> int:
        """Return what is above each cap and above what is in use; the pages returned."""
        with self.lock:
            if self.slots is not None:
                self.slots.trim()
            return self.pages.trim()

    # A kvctl shrink, agreed by every rank on the same idle pass ------------

    def _excess_blocks(self) -> int:
        manager = self.allocator.kvcached_allocator
        excess = int(manager.shrink_excess_pages())
        if excess <= 0:
            return 0
        return excess * max(1, int(manager.page_size) // int(manager.block_mem_size))

    def shrink_cap(self) -> int:
        """Pages this rank may hold for its pending shrink to end; at least K without one."""
        return max(0, self.allocator.held_pages - self._excess_blocks())

    def shrink_evict_tokens(self) -> int:
        """Tokens of prefix cache to evict beyond what the free list returns."""
        surplus = self.allocator.held_pages - self.allocator.used_pages()
        return max(0, self._excess_blocks() - surplus) * self.page_size

    def lower_to(self, cap: int) -> None:
        """Lower ``K`` to an agreed cap and return what it frees."""
        with self.lock:
            if cap < self.k:
                logger.info("%s: a shrink lowers the KV capacity %d -> %d pages",
                            self.rank, self.k, cap)
                self.pages.cap = cap
            self.trim()

    # Rank 0 ---------------------------------------------------------------

    def decide(self, new_reqs: List[Any]) -> Optional[CapacityMarker]:
        # Like vLLM's scheduler, look at every round: grow before the need
        # outruns a cap, and give back once a cap is well above it.
        targets = [count.native.used() + need
                   for count, need in zip(self.counts, self._need(new_reqs))]
        caps = [count.cap for count in self.counts]
        if any(target > cap for target, cap in zip(targets, caps)):
            if time.monotonic() < self.short_until:
                return None  # a rank is out of memory; do not ask every round
            # One grow asks every rank for every count.
            return self._grow_all([max(count.cap, target + count.slack(target))
                                   for count, target in zip(self.counts, targets)])
        lowered = [count.lowered(target) for count, target in zip(self.counts, targets)]
        if lowered == caps:
            return None
        self.seq += 1
        logger.debug("Pipeline capacity %s -> %s", caps, lowered)
        return CapacityMarker(tuple(lowered), self.seq)

    def _grow_all(self, goals: List[int]) -> CapacityMarker:
        from kvcached.tp_ipc_util import request_workers

        self.seq += 1
        held = [self.grow(goals, self.seq)]
        if self.peers:
            replies = request_workers(self.peers, {"cmd": GROW_CMD, "targets": goals,
                                                   "seq": self.seq})
            for reply in replies:
                if reply.get("status") != "success":
                    raise RuntimeError(f"KV capacity grow failed on a peer: {reply}")
                held.append([int(n) for n in reply["held"]])
        # Every rank holds at least the smallest count any rank reached.
        caps = [max(count.cap, min(ranks)) for count, ranks in zip(self.counts, zip(*held))]
        short = any(cap < goal for cap, goal in zip(caps, goals))
        self.short_until = time.monotonic() + GROW_RETRY_S if short else 0.0
        (logger.info if short else logger.debug)(
            "Pipeline capacity %s -> %s (wanted %s), held %s",
            [count.cap for count in self.counts], caps, goals, held)
        return CapacityMarker(tuple(caps), self.seq)

    def _need(self, new_reqs: List[Any]) -> List[int]:
        """Pages, and Mamba slots over a hybrid pool, the requests still
        take, as SGLang's admission prices them.

        A running request reserves its remaining output times SGLang's
        ``new_token_ratio``; a waiting or arriving one its whole input and
        output, as ``PrefillAdder`` charges it. Only a waiting or arriving
        request still takes Mamba slots, plus the spare admission keeps
        over a radix cache: without it, ``S`` could sit exactly at the
        need and never grow while admission waits for one more slot.
        """
        CLIP_MAX_NEW_TOKENS = admission_module().CLIP_MAX_NEW_TOKENS

        from kvcached.integration.sglang.native.allocator import mamba_copy_spare
        from kvcached.integration.sglang.patches import _sglang_request_need_tokens

        scheduler, page = self.scheduler, self.page_size
        slot_allocator = self.slot_allocator
        new_token_ratio = scheduler.new_token_ratio_tracker.current
        seen = set()
        pages = slots = 0
        for batch in [*scheduler.running_mbs, *scheduler.mbs]:
            for req in getattr(batch, "reqs", None) or ():
                if id(req) in seen:
                    continue
                seen.add(id(req))
                params = req.sampling_params
                max_new = int(getattr(params, "max_new_tokens", 0) or 0)
                ratio = 1.0 if getattr(params, "ignore_eos", False) else new_token_ratio
                left = max(0, min(max_new - len(req.output_ids), CLIP_MAX_NEW_TOKENS)) * ratio
                pages += -(-int(left) // page) + 1
        room = running_limit(scheduler) - len(seen)
        waiting = list(itertools.islice(scheduler.waiting_queue, max(0, room)))
        chunked = scheduler.chunked_req
        if chunked is not None and id(chunked) not in seen:
            waiting.insert(0, chunked)
        arriving = [sub for req in new_reqs for sub in getattr(req, "batch", None) or [req]
                    if getattr(sub, "input_ids", None) is not None
                    and getattr(sub, "sampling_params", None) is not None]
        for req in waiting[:max(0, room)]:
            pages += -(-_sglang_request_need_tokens(req) // page) + 1
            if slot_allocator is not None:
                slots += slot_allocator.request_slots(req)
        room -= len(waiting)
        for sub in arriving[:max(0, room)]:
            params = sub.sampling_params
            limit = getattr(params, "max_new_tokens", None)
            if limit is None and isinstance(params, dict):
                limit = params.get("max_new_tokens")
            tokens = len(sub.input_ids) + min(int(limit or 0), CLIP_MAX_NEW_TOKENS)
            pages += -(-tokens // page) + 1
            if slot_allocator is not None:
                slots += slot_allocator.request_slots(sub)
        if slots:
            slots += mamba_copy_spare(getattr(scheduler, "tree_cache", None))
        return [pages, slots][:len(self.counts)]


def _slot_allocator(scheduler: Any) -> Optional["PipelineMambaSlotsMixin"]:
    """SGLang's slot allocator for the Mamba slots, if kvcached backs them."""
    from kvcached.integration.sglang.native.allocator import build_pipeline_mamba_slots

    table = getattr(scheduler, "req_to_token_pool", None)
    elastic: Any = getattr(table, "mamba_allocator", None)
    if getattr(getattr(elastic, "mamba_pool", None), "kvcached_allocator", None) is None:
        return None  # no Mamba pool, or SGLang's own static one
    return build_pipeline_mamba_slots(elastic, table)


def prepare(scheduler: Any, allocator: "PipelineNativeAllocatorMixin",
            parallel: Any) -> PipelineCapacity:
    """Serve grow requests on this rank. Must run before the startup vote,
    which is the barrier after which rank 0 can reach every listener.

    A grow that reaches this rank before ``activate`` only parks pages; the
    marker that applies them rides the request stream ``activate`` patches.
    """
    from kvcached.tp_ipc_util import (
        listener_running,
        register_listener_command,
        resolve_gpu_device_index,
        start_worker_listener_thread,
    )

    capacity = PipelineCapacity(scheduler, allocator, parallel, _slot_allocator(scheduler))

    def serve_grow(msg: Any) -> Any:
        held = capacity.grow([int(n) for n in msg["targets"]], int(msg["seq"]))
        return {"status": "success", "held": held}

    register_listener_command(GROW_CMD, serve_grow)
    if not listener_running(parallel.tp_rank, parallel.pp_rank):
        start_worker_listener_thread(parallel.tp_rank, parallel.pp_rank,
                                     device_index=resolve_gpu_device_index(str(allocator.device)))
    return capacity


def activate(capacity: PipelineCapacity) -> None:
    """Install the one capacity of this process."""
    _patch_request_stream(capacity)
    capacity.allocator._kvcached_capacity = capacity
    slots = capacity.slot_allocator
    if slots is not None:
        table = capacity.scheduler.req_to_token_pool
        elastic = table.mamba_allocator
        # Slots the elastic allocator handed out came straight from
        # kvcached; S - used would not count them. The loop starts before
        # any request runs.
        if len(elastic.free_slots) != elastic.size:
            raise RuntimeError("Mamba slots were in use before the pipeline capacity started")
        slots._kvcached_capacity = capacity
        table.mamba_allocator = slots


def request_stream_blocker() -> Optional[str]:
    """Why the capacity cannot ride this SGLang's request stream, if it cannot."""
    try:
        if not hasattr(admission_module(), "CLIP_MAX_NEW_TOKENS"):
            return "SGLang has no prefill token limit"
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (  # noqa: F401
            NewTokenRatioTracker,
        )
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )
    except ImportError as exc:
        return f"SGLang's scheduler is not laid out as this version expects ({exc})"
    for owner, name in ((SchedulerRequestReceiver, "_pull_raw_reqs"),
                        (SchedulerRequestReceiver, "_recv_and_broadcast"),
                        (Scheduler, "process_input_requests")):
        if not callable(getattr(owner, name, None)):
            return f"SGLang has no {owner.__name__}.{name}"
    return None


def _patch_request_stream(capacity: PipelineCapacity) -> None:
    """Carry markers from rank 0 to every rank with the round's requests."""
    from functools import wraps

    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.request_receiver import (
        SchedulerRequestReceiver,
    )

    pull = SchedulerRequestReceiver._pull_raw_reqs
    receive = SchedulerRequestReceiver._recv_and_broadcast
    process = Scheduler.process_input_requests

    @wraps(pull)
    def pull_raw_reqs(self):
        reqs = pull(self)
        marker = capacity.decide(reqs) if reqs is not None else None
        return reqs if marker is None else [*reqs, marker]

    @wraps(receive)
    def recv_and_broadcast(self, local_reqs):
        reqs = receive(self, local_reqs)
        for req in reqs or ():
            if isinstance(req, CapacityMarker):
                capacity.apply(req)
        return reqs

    @wraps(process)
    def process_input_requests(self, recv_reqs):
        return process(self, [req for req in recv_reqs if not isinstance(req, CapacityMarker)])

    if capacity.decider:
        SchedulerRequestReceiver._pull_raw_reqs = pull_raw_reqs
    SchedulerRequestReceiver._recv_and_broadcast = recv_and_broadcast
    Scheduler.process_input_requests = process_input_requests
