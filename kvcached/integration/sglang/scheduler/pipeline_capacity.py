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
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional

from kvcached.integration.sglang.scheduler.admission import admission_module, running_limit
from kvcached.utils import get_kvcached_logger

if TYPE_CHECKING:
    from kvcached.integration.sglang.native_allocator import PipelineNativeAllocatorMixin

logger = get_kvcached_logger()

GROW_CMD = "kvcached_sglang_pp_grow"
# Seconds rank 0 waits after a rank fell short before it asks again.
GROW_RETRY_S = 0.5


@dataclass(frozen=True)
class CapacityMarker:
    """The capacity decided for the round whose requests carry it."""

    k: int
    seq: int


def _take_pages(manager: Any, count: int) -> List[int]:
    """Up to ``count`` page IDs from kvcached, fewer if it is short."""
    count = min(count, int(manager.available_size()))
    return list(manager.alloc(count) or []) if count > 0 else []


def _slack(pages: int) -> int:
    """Headroom over the need, so a few arrivals do not each ask every rank."""
    return max(32, pages // 8)


class PipelineCapacity:
    def __init__(self, scheduler: Any, allocator: "PipelineNativeAllocatorMixin",
                 parallel: Any) -> None:
        self.scheduler = scheduler
        self.allocator = allocator
        self.page_size = int(allocator.page_size)
        self.pp_rank, self.tp_rank = parallel.pp_rank, parallel.tp_rank
        self.decider = self.pp_rank == 0 and self.tp_rank == 0
        self.peers = [(pp, tp) for pp in range(parallel.pp_size) for tp in range(parallel.tp_size)
                      if (pp, tp) != (self.pp_rank, self.tp_rank)]
        self.k = 0
        # The listener thread grows while the scheduler thread applies and trims.
        self.lock = threading.RLock()
        # Pages a grow request took on this rank, until the next marker.
        self.pending: List[int] = []
        # A rank never trims below what it reported to a grow request the
        # markers it has applied do not cover yet.
        self.floor = 0
        self.floor_seq = 0
        # Rank 0 only.
        self.seq = 0
        self.short_until = 0.0

    # Every rank -----------------------------------------------------------

    def held(self) -> int:
        return self.allocator.held_pages + len(self.pending)

    def grow(self, target: int, seq: int) -> int:
        """Hold ``target`` pages, or as many as kvcached gives. Listener thread."""
        with self.lock:
            self.pending.extend(_take_pages(self.allocator.kvcached_allocator,
                                            target - self.held()))
            held = self.held()
            self.floor = max(self.floor, held)
            self.floor_seq = max(self.floor_seq, seq)
            return held

    def apply(self, marker: CapacityMarker) -> None:
        """Adopt the round's capacity. Scheduler thread, before it schedules."""
        with self.lock:
            if self.pending:
                ids, self.pending = self.pending, []
                self.allocator.add_native_pages(ids)
            self.k = marker.k
            if marker.seq >= self.floor_seq:
                self.floor = 0
            # A clear() may have dropped pages a grow had taken for this marker.
            self.allocator.add_native_pages(_take_pages(
                self.allocator.kvcached_allocator, self.k - self.allocator.held_pages))
            if self.allocator.held_pages < self.k:
                raise RuntimeError(
                    f"KV capacity {self.k} exceeds the {self.allocator.held_pages} "
                    f"pages pipeline rank pp{self.pp_rank}/tp{self.tp_rank} holds")
            self.trim()

    def trim(self) -> int:
        """Return the pages above ``K`` and above what is in use."""
        with self.lock:
            keep = max(self.k, self.floor, self.allocator.used_pages())
            if self.allocator.held_pages <= keep:
                return 0
            return int(self.allocator.trim_native_pages(keep))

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
                logger.info("pp%d/tp%d: a shrink lowers the KV capacity %d -> %d pages",
                            self.pp_rank, self.tp_rank, self.k, cap)
                self.k = cap
            self.trim()

    def after_clear(self) -> None:
        """``clear()`` returned every page, pending ones included.

        SGLang clears only an idle pool, through a request every rank
        handles in the same round, so every rank drops ``K`` together.
        """
        with self.lock:
            self.k = 0
            self.pending = []
            self.floor = 0

    # Rank 0 ---------------------------------------------------------------

    def decide(self, new_reqs: List[Any]) -> Optional[CapacityMarker]:
        # Like vLLM's scheduler, look at every round: grow before the need
        # outruns K, and give pages back as soon as K is well above it. The
        # gap between the two thresholds keeps K from swinging every round.
        target = self.allocator.used_pages() + self._need_pages(new_reqs)
        if target > self.k:
            if time.monotonic() < self.short_until:
                return None  # a rank is out of memory; do not ask every round
            return self._grow_all(target + _slack(target))
        if self.k <= target + 2 * _slack(target):
            return None
        self.seq += 1
        logger.debug("Pipeline KV capacity %d -> %d pages (need %d)",
                    self.k, target + _slack(target), target)
        return CapacityMarker(target + _slack(target), self.seq)

    def _grow_all(self, goal: int) -> CapacityMarker:
        from kvcached.tp_ipc_util import request_workers

        self.seq += 1
        held = [self.grow(goal, self.seq)]
        if self.peers:
            replies = request_workers(self.peers, {"cmd": GROW_CMD, "target": goal, "seq": self.seq})
            for reply in replies:
                if reply.get("status") != "success":
                    raise RuntimeError(f"KV capacity grow failed on a peer: {reply}")
                held.append(int(reply["held"]))
        k = max(self.k, min(held))
        self.short_until = time.monotonic() + GROW_RETRY_S if k < goal else 0.0
        (logger.info if k < goal else logger.debug)(
            "Pipeline KV capacity %d -> %d pages (wanted %d, held %s)", self.k, k, goal, held)
        return CapacityMarker(k, self.seq)

    def _need_pages(self, new_reqs: List[Any]) -> int:
        """Pages the requests still take, as SGLang's admission prices them.

        A running request reserves its remaining output times SGLang's
        ``new_token_ratio``; a waiting or arriving one its whole input and
        output, as ``PrefillAdder`` charges it.
        """
        CLIP_MAX_NEW_TOKENS = admission_module().CLIP_MAX_NEW_TOKENS

        from kvcached.integration.sglang.patches import _sglang_request_need_tokens

        scheduler, page = self.scheduler, self.page_size
        new_token_ratio = scheduler.new_token_ratio_tracker.current
        seen = set()
        pages = 0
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
        slots = running_limit(scheduler) - len(seen)
        waiting = list(itertools.islice(scheduler.waiting_queue, max(0, slots)))
        chunked = scheduler.chunked_req
        if chunked is not None and id(chunked) not in seen:
            waiting.insert(0, chunked)
        for req in waiting[:max(0, slots)]:
            pages += -(-_sglang_request_need_tokens(req) // page) + 1
        slots -= len(waiting)
        for req in new_reqs:
            for sub in getattr(req, "batch", None) or [req]:
                if slots <= 0:
                    return pages
                input_ids = getattr(sub, "input_ids", None)
                params = getattr(sub, "sampling_params", None)
                if input_ids is None or params is None:
                    continue
                limit = getattr(params, "max_new_tokens", None)
                if limit is None and isinstance(params, dict):
                    limit = params.get("max_new_tokens")
                tokens = len(input_ids) + min(int(limit or 0), CLIP_MAX_NEW_TOKENS)
                pages += -(-tokens // page) + 1
                slots -= 1
        return pages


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

    capacity = PipelineCapacity(scheduler, allocator, parallel)
    register_listener_command(GROW_CMD, lambda msg: {
        "status": "success", "held": capacity.grow(int(msg["target"]), int(msg["seq"]))})
    if not listener_running(parallel.tp_rank, parallel.pp_rank):
        start_worker_listener_thread(parallel.tp_rank, parallel.pp_rank,
                                     device_index=resolve_gpu_device_index(str(allocator.device)))
    return capacity


def activate(capacity: PipelineCapacity) -> None:
    """Install the one capacity of this process."""
    _patch_request_stream(capacity)
    capacity.allocator._kvcached_capacity = capacity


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
