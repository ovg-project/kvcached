# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Instance-local scheduling consensus, independent of performance policies.

No cost tables, peer-instance state, CUDA collectives or barriers.
Native resource checks remain authoritative; actual disagreements fail closed
before model forward, rather than pretending a preview reserved physical KV.
"""

from __future__ import annotations

import functools
import logging
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from .admission import admission_module, order_waiting
from .prefill_transaction import (
    PrefillAllocationMiss,
    PrefillAllocationTransaction,
    PrefillPrepareDeferred,
    PrefillScheduleSnapshot,
)
from .rank_plan import (
    batch_signature,
    common_funded_rows,
    common_plan,
    prefix_length,
    preview,
    request_row,
    request_slot,
    set_extend,
    window_hit,
)

LOG = logging.getLogger(__name__)
_ACTIVE: ContextVar[Any] = ContextVar("kvcached_rank_coordination", default=None)
_PATCHED = False


def active():
    return _ACTIVE.get()


def _enabled(name):
    return os.getenv(name, "0").lower() in {"1", "true", "yes", "on"}


class RankConsensusError(RuntimeError):
    """Fatal mismatch; never retry a collective after this exception."""


class _PrefillDeferred(RuntimeError):
    """Internal control flow: retry this prefill after running decode."""


def _request_state(reqs):
    return [(str(req.rid), len(req.origin_input_ids), len(req.output_ids), bool(req.finished()))
            for req in reqs]


def _mtp_window(batch, indices):
    """Use the same page-rounded bounds as SGLang's EAGLE decode allocation."""
    from sglang.srt.mem_cache import allocation_sizing

    # SGLang 1.0.1 renamed the helper when ordinary decode began using it too.
    targets = getattr(allocation_sizing, "decode_alloc_targets", None)
    if targets is None:
        targets = allocation_sizing.decode_alloc_lens
    requests = [batch.reqs[i] for i in indices]
    page_size = batch.token_to_kv_pool_allocator.page_size
    allocated, ends, _ = targets(requests, page_size=page_size)
    return [(str(req.rid), req.kv.kv_committed_len, start, end)
            for req, start, end in zip(requests, allocated, ends, strict=True)]


class RankCoordinator:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.group = getattr(scheduler, "tp_group", None)
        ps = getattr(scheduler, "ps", None)
        self.tp_size = int(getattr(self.group, "world_size", getattr(ps, "tp_size", 1)))
        self.tp_rank = int(getattr(self.group, "rank_in_group", 0))
        pp_group = getattr(scheduler, "pp_group", None)
        self.pp_size = int(getattr(ps, "pp_size", getattr(pp_group, "world_size", 1)))
        self.pp_rank = int(getattr(pp_group, "rank_in_group", 0))
        self.pp_cpu_group = getattr(pp_group, "cpu_group", None)
        if self.pp_size > 1 and (
            self.pp_cpu_group is None or getattr(pp_group, "world_size", None) != self.pp_size
            or getattr(scheduler, "_kvcached_pipeline_progress", None) is None
        ):
            raise RankConsensusError("PP coordination requires the native pipeline progress hooks")
        self.size = self.tp_size * self.pp_size
        self.rank = self.pp_rank * self.tp_size + self.tp_rank
        self.committed_signature = None
        self.cpu_group = getattr(scheduler, "tp_cpu_group", None)
        if self.tp_size > 1 and (self.group is None or self.cpu_group is None):
            raise RankConsensusError("rank coordination requires the instance TP CPU group")
        self.round = 0
        self.last_restriction_log = float("-inf")
        self.restriction_count = 0
        self.has_running_decode = False
        self.prefill_backoff_until = 0.0
        self.prefill_backoff_failures = 0
        try:
            self.prefill_backoff_base = max(
                float(os.getenv("KVCACHED_RANK_COORDINATION_PREFILL_BACKOFF_MS", "10")) / 1000.0,
                0.0,
            )
        except ValueError as exc:
            raise RankConsensusError(
                "KVCACHED_RANK_COORDINATION_PREFILL_BACKOFF_MS must be numeric"
            ) from exc
        self.slot_budget = None
        self.new_slot_budget = None
        self.prefill_plan = None
        self.admission_materialization = None
        self.outer_required = None
        self.token_budget = None
        self.row_retry_cap = None
        self.prefill_retry_cap = None
        self.leading_row_reused = False
        self.prefill_attempt = None
        self.qsa_slots_pending = False
        self.row_reservation: Any = None
        self.planned = self.grammar_polled = self.priority_sorted = False
        error = None
        if bool(getattr(scheduler, "enable_dp_attention", False)):
            error = "rank coordination requires attention-DP disabled"
        spec = getattr(scheduler, "spec_algorithm", None)
        self.mtp = None
        self.mtp_window = None
        if spec is not None and not spec.is_none():
            from .config import dsv4_mtp_settings
            from .pipeline import managed_dsv4_allocator

            try:
                if (getattr(spec, "name", None) == "EAGLE" and managed_dsv4_allocator(scheduler) is not None
                        and callable(getattr(scheduler.token_to_kv_pool_allocator,
                                             "_kvcached_release_decode_reservation", None))):
                    self.mtp = dsv4_mtp_settings(self.tp_size, self.pp_size)
                if self.mtp is None:
                    error = "rank coordination requires non-speculative generation or supported DeepSeek-V4 MTP"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        if any(
            (
                getattr(scheduler, name, None)
                for name in (
                    "is_mixed_chunk",
                    "dllm_config",
                    "dynamic_chunk_sizer",
                    "enable_dynamic_chunking",
                    "enable_hisparse",
                )
            )
        ):
            error = "rank coordination requires ordinary P/D batches with fixed chunking"
        cp = getattr(scheduler, "attn_cp_group", None)
        if (
            cp is not None
            and self.group is not None
            and (not set(cp.ranks) <= set(self.group.ranks))
        ):
            error = "instance TP consensus must contain every CP rank"
        topology = self.exchange("init", (self.tp_size, self.pp_size, self.rank, self.mtp), error=error)
        expected = [(self.tp_size, self.pp_size, rank, self.mtp) for rank in range(self.size)]
        if topology != expected:
            raise RankConsensusError(f"invalid TP/PP rank layout: {topology}")
        if self.rank == 0:
            LOG.info(
                "[kvcached-rank-consensus] enabled size=%s ranks=%s; no cross-instance collective",
                self.size,
                getattr(self.group, "ranks", None),
            )

    def exchange(self, stage, value, *, error=None, tp_only=False):
        """Every boundary uses the same tagged CPU collective protocol.

        A peer taking a different branch meets a phase/round mismatch rather
        than interpreting another boundary's payload as its own decision.
        """
        local = {"round": self.round, "stage": stage, "value": value, "error": error}
        import torch.distributed as dist

        states: list[Any] = [local]
        if self.tp_size > 1:
            states = [None] * self.tp_size
            dist.all_gather_object(states, local, group=self.cpu_group)
        if self.pp_size > 1 and not tp_only:
            stages: list[Any] = [None] * self.pp_size
            dist.all_gather_object(stages, states, group=self.pp_cpu_group)
            states = [state for peers in stages for state in peers]
        if any((s["round"] != self.round or s["stage"] != stage or s["error"] for s in states)):
            raise RankConsensusError(
                f"rank consensus boundary failed: local={stage} states={states}"
            )
        return [s["value"] for s in states]

    def agree(self, stage, value, *, error=None, tp_only=False):
        values = self.exchange(stage, value, error=error, tp_only=tp_only)
        if any((v != values[0] for v in values[1:])):
            raise RankConsensusError(
                f"rank consensus mismatch before forward: round={self.round} stage={stage} values={values}"
            )
        return values[0]

    def report_restriction(self, stage, values, decision):
        """Bound diagnostics under sustained memory pressure; never log tokens."""
        if self.rank != 0:
            return
        self.restriction_count += 1
        now = time.monotonic()
        if now - self.last_restriction_log >= 5:
            LOG.warning(
                "[kvcached-rank-consensus] restricted round=%s stage=%s count=%s values=%s decision=%s",
                self.round,
                stage,
                self.restriction_count,
                values,
                decision,
            )
            self.last_restriction_log = now

    def start(self, running, last):
        self.round += 1
        self.prefill_plan = None
        self.slot_budget = None
        self.new_slot_budget = None
        self.planned = self.grammar_polled = self.priority_sorted = False
        self.has_running_decode = bool(
            running is not None
            and (not bool(getattr(running, "is_prefill_only", False)))
            and any(
                (
                    not req.finished() and (not bool(getattr(req, "is_retracted", False)))
                    for req in getattr(running, "reqs", ())
                )
            )
        )

        def state(batch):
            return (
                None
                if batch is None
                else {
                    "reqs": _request_state(batch.reqs),
                    "full": bool(batch.batch_is_full),
                    "mode": getattr(getattr(batch, "forward_mode", None), "name", None),
                }
            )

        chunk = getattr(self.scheduler, "chunked_req", None)
        error, value = (None, None)
        try:
            value = {
                "running": state(running),
                "last": state(last),
                "waiting": (len(self.scheduler.waiting_queue) if hasattr(self.scheduler.waiting_queue, "reorder")
                            else _request_state(self.scheduler.waiting_queue)),
                "chunk": str(chunk.rid) if chunk is not None else None,
                "forward_ct": self.scheduler.forward_ct,
                "defer": getattr(self.scheduler, "_prefill_decode_interval_remaining", 0),
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        allocator = getattr(self.scheduler, "token_to_kv_pool_allocator", None)
        counts = getattr(allocator, "_kvcached_budget_counts", None)
        if value is not None:
            value["native_backing"] = counts is not None
        progress = getattr(self.scheduler, "_kvcached_pipeline_progress", None)
        if self.pp_size > 1 and value is not None:
            try:
                value["pipeline"] = (
                    self.scheduler.pp_loop_size,
                    next(i for i, batch in enumerate(self.scheduler.running_mbs) if batch is running),
                )
            except Exception as exc:
                error = f"invalid PP microbatch: {exc}"
        self.agree("start", value, error=error)
        if progress is not None:
            release_error = None
            try:
                progress.after_agreement()
                progress.release_storage()
            except Exception as exc:
                release_error = f"{type(exc).__name__}: {exc}"
            self.exchange("pipeline_release", None, error=release_error)
        self.start_state = value
        self.token_budget = None
        if counts is not None:
            local, count_error = None, None
            try:
                local = counts()
            except Exception as exc:
                count_error = f"{type(exc).__name__}: {exc}"
            peers = self.exchange("token_capacity", local, error=count_error)
            self.token_budget = tuple(min(values) for values in zip(*peers))

    def capacity_context(self):
        if getattr(getattr(self.scheduler, "token_to_kv_pool_allocator", None), "_pipeline_index", None) is not None:
            return self.qsa_budget_context()
        if self.token_budget is None:
            return nullcontext()
        return self.scheduler.token_to_kv_pool_allocator._kvcached_budget_context(self.token_budget)

    @contextmanager
    def qsa_budget_context(self):
        from kvcached.integration.sglang.patches import (
            _SGLANG_BUDGET,
            _sglang_budget_managers,
            _SGLangBudgetRound,
        )

        managers = _sglang_budget_managers(self.scheduler)
        error, local = None, []
        try:
            local = [int(manager.available_size()) for manager in managers]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        counts = self.exchange("qsa_radix_budget", local, error=error)
        if any(len(peer) != len(local) for peer in counts):
            raise RankConsensusError(f"QSA pool membership differs across stages: {counts}")
        previous = getattr(_SGLANG_BUDGET, "round", None)
        _SGLANG_BUDGET.round = _SGLangBudgetRound(managers, [min(group) for group in zip(*counts)])
        try:
            yield
        finally:
            _SGLANG_BUDGET.round = previous

    def reserve_slots(self, query, *, demand_preview=None, matches=None):
        """One tagged boundary combines physical C128 readiness and slot MIN.

        All ranks participate, including those with a standby, zero logical
        rows, or a previously blocked allocator. No conditional inner AND can
        collide with the scheduler's next collective.
        """
        pool: Any = getattr(self.scheduler, "req_to_token_pool", None)
        allocator: Any = getattr(pool, "_kvcached_dsv4_request_state", None)
        reservation, local_slots, error = (None, 0, None)
        ownership, reused = (None, 0)
        leading_reuse = False

        @contextmanager
        def capacity(count):
            if allocator is not None:
                with allocator.capacity_query(count):
                    yield
            else:
                # Expose held chunk rows as logical capacity without editing
                # native free lists. The scheduler owns this synchronous query.
                previous = pool.__dict__.get("available_size")
                pool.available_size = lambda: count
                try:
                    yield
                finally:
                    if previous is None:
                        del pool.available_size
                    else:
                        pool.available_size = previous

        try:
            logical = allocator.logical_available() if allocator is not None else None
            if demand_preview is not None:
                if logical is None:
                    logical = pool.available_size()
                chunk = getattr(self.scheduler, "chunked_req", None)
                reqs = ([chunk] if chunk is not None else []) + list(self.scheduler.waiting_queue)
                by_id = {str(req.rid): req for req in reqs}
                if len(by_id) != len(reqs):
                    raise ValueError("duplicate prefill request IDs")
                # A streaming session may restore its row during prefix matching,
                # including on a stage that uses only native request rows.
                with capacity(logical + len(reqs)):
                    logical_slots = int(query())
                candidate = demand_preview(logical_slots)["p"]
                matched_requests = matches.get("requests", {}) if matches is not None else {}
                slots_by_id = {
                    rid: request_slot(matched_requests.get(rid, req)) for rid, req in by_id.items()
                }
                ownership = [(rid, slot is not None) for rid, slot in slots_by_id.items()]
                if allocator is not None:
                    for rid, slot in slots_by_id.items():
                        if slot is not None and int(slot) not in allocator.active:
                            raise ValueError(f"request {rid} does not own a backed C128 row")
                rows = [] if candidate is None else candidate["rows"]
                reused = sum(slots_by_id[row["rid"]] is not None for row in rows)
                target = len(rows) - reused
                leading_reuse = bool(rows and slots_by_id[rows[0]["rid"]] is not None)
                if self.row_retry_cap is not None and (self.row_retry_cap > 0 or leading_reuse):
                    target = min(target, self.row_retry_cap)
            elif allocator is not None:
                with capacity(logical):
                    target = max(0, int(query()))
            if allocator is not None:
                reservation = allocator.prepare_admission(target)
                self.row_reservation = (allocator, reservation)
                with capacity(reservation.available + reused):
                    local_slots = int(query())
            elif demand_preview is not None:
                assert logical is not None
                with capacity(logical + reused):
                    local_slots = int(query())
            else:
                local_slots = int(query())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        value = {
            "slots": local_slots,
            "ownership": ownership,
            "leading_reuse": leading_reuse,
            "c128": None
            if reservation is None
            else {"available": reservation.available, "target": reservation.target},
        }
        try:
            states = self.exchange("slots", value, error=error)
            for offset in range(0, self.size, self.tp_size):
                peers = states[offset:offset + self.tp_size]
                if any((s["c128"] is None) != (peers[0]["c128"] is None) for s in peers):
                    raise RankConsensusError(f"C128 allocator presence differs within TP: {states}")
            if any((s["ownership"] != states[0]["ownership"] for s in states)):
                raise RankConsensusError(f"C128 request row ownership differs: {states}")
        except Exception as exc:
            if reservation is not None:
                try:
                    self.release_slots()
                except Exception:
                    LOG.exception("C128 rollback failed after rank consensus failure")
            if isinstance(exc, RankConsensusError):
                raise
            raise RankConsensusError(
                "C128 slot exchange failed; refusing collective retry"
            ) from exc
        self.slot_budget = max(0, min((s["slots"] for s in states)))
        managed = [s["c128"]["available"] for s in states if s["c128"] is not None]
        if managed:
            self.leading_row_reused = all(s["leading_reuse"] for s in states)
            self.new_slot_budget = max(0, min(managed))
            finish_error = None
            if allocator is None:
                # A stage without C128 rows still joins the release and budget
                # refresh for this distributed admission.
                self.row_reservation = (None, None)
            else:
                try:
                    allocator.finish_admission(reservation, self.new_slot_budget)
                except Exception as exc:
                    finish_error = f"{type(exc).__name__}: {exc}"
            if self.token_budget is not None:
                self.refresh_token_budget("token_capacity_after_rows", finish_error)
            elif self.pp_size > 1:
                self.exchange("row_finalize", None, error=finish_error)
            elif finish_error is not None:
                raise RuntimeError(finish_error)
        return self.slot_budget

    def refresh_token_budget(self, stage, error=None):
        backing = self.scheduler.token_to_kv_pool_allocator
        local = None
        try:
            if error is None:
                backing._kvcached_invalidate_token_capacity()
                local = backing._kvcached_budget_counts()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            peers = self.exchange(stage, local, error=error)
        except RankConsensusError:
            raise
        except Exception as exc:
            raise RankConsensusError(f"C128 {stage} exchange failed") from exc
        self.token_budget = tuple(min(values) for values in zip(*peers))
        backing._kvcached_update_budget(self.token_budget)

    def release_slots(self, *, refresh=False):
        """Release this attempt's unused leases; active and older rows survive."""
        pending, self.row_reservation = self.row_reservation, None
        if pending is None:
            return
        allocator, reservation = pending
        refresh_budget = refresh and self.token_budget is not None and bool(self.new_slot_budget)
        error = None
        if allocator is not None:
            try:
                try:
                    allocator.finish_admission(reservation, 0)
                finally:
                    allocator.end_admission()
            except Exception as exc:
                if not refresh:
                    raise
                error = f"{type(exc).__name__}: {exc}"
        if refresh_budget:
            # Decode in this round must see pages returned by the rollback.
            self.refresh_token_budget("token_capacity_after_row_release", error)
        elif refresh and self.pp_size > 1:
            self.exchange("row_release", None, error=error)
        elif error is not None:
            raise RuntimeError(error)

    def prepare(self, candidates, *, error=None):
        states = self.exchange("candidates", candidates, error=error)
        self.qsa_slot_miss = any(s.get("qsa_slot_miss") for s in states)
        decision, decision_error = (None, None)
        if self.rank == 0:
            try:
                selected = common_plan([s["p"] for s in states], "P")
                if selected is not None and "funding" in states[0]:
                    rows = selected["rows"]
                    count = common_funded_rows(len(rows), [s["funding"] for s in states])
                    selected = dict(selected, rows=rows[:count]) if count else None
                if self.prefill_retry_cap and selected:
                    selected = dict(selected, rows=selected["rows"][:self.prefill_retry_cap])
                decision = {"p": selected}
            except Exception as exc:
                decision_error = f"{type(exc).__name__}: {exc}"
        self.prefill_plan = self.exchange("decision", decision, error=decision_error)[0]["p"]
        self.planned = True
        if any(s["p"] != states[0]["p"] for s in states[1:]):
            self.report_restriction("preview", states, self.prefill_plan)
        # A parked prefill may fit after native DSA frees are sorted. Only
        # reorder at this shared boundary, with no pending decode reservation.
        return (self.prefill_plan is None and any(s.get("free_order") == "changed" for s in states)
                and all(s.get("free_order") in ("ready", "changed") for s in states))

    def vote_qsa_request_slots(self, ready, *, error=None):
        self.qsa_slots_pending = False
        return all(self.exchange("prepare_extend.request_slots", ready, error=error))

    def other_pipeline_work(self, req):
        busy, error = self.has_running_decode, None
        try:
            inflight = getattr(self.scheduler, "collect_inflight_reqs", None)
            if inflight is not None:
                busy |= any(other.rid != req.rid and not other.finished() for other in inflight())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return any(self.exchange("qsa_retry_busy", busy, error=error))

    def retry_alignment(self):
        import math

        return math.lcm(self.scheduler.page_size, self.scheduler.truncation_align_size or 1)

    def record_qsa_miss(self, reqs):
        self.prefill_retry_cap = max(1, len(reqs) // 2)
        if len(reqs) != 1:
            return
        req = reqs[0]
        row = self.row(req)
        if row is None:
            raise RankConsensusError("Missing QSA admission plan for failed singleton")
        # Both the native preview and the actual adder receive the reduced
        # chunk budget on retry. Preserve the engine's legal cut boundaries.
        step = self.retry_alignment()
        tokens = row["tokens"]
        limit = max(step, (tokens // 2 // step) * step)
        repeated = getattr(req, "_kvcached_qsa_retry", None) == limit
        if all(self.exchange("qsa_retry_min", repeated)) and not self.other_pipeline_work(req):
            limit = 0
        req._kvcached_qsa_retry = limit

    def reject_qsa_retry(self, req):
        message = "Insufficient KV capacity for the minimum QSA prefill chunk"
        if req is self.scheduler.chunked_req:
            # The previous chunk can still have a pending output. Let native
            # scheduling retire it at the safe boundary used for client aborts.
            from http import HTTPStatus

            from sglang.srt.managers.schedule_batch import FINISH_ABORT

            req.request_discard(FINISH_ABORT(message, HTTPStatus.SERVICE_UNAVAILABLE))
            self.scheduler._pending_chunked_abort_req = req
        else:
            self.scheduler._abort_unavailable(req, message=message)
        req._kvcached_qsa_retry = None
        self.prefill_retry_cap = None

    def selected(self, batch, *, error=None, stage="selected"):
        signature = None
        if error is None:
            try:
                signature = batch_signature(batch)
                if self.mtp and signature and batch.forward_mode.is_decode():
                    signature["allocated"] = [req.kv.kv_allocated_len for req in batch.reqs]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        tp_only = self.pp_size > 1 and stage == "forward"
        if tp_only and signature != self.committed_signature:
            error = error or "PP batch changed after admission consensus"
        if (stage == "selected" and self.pp_size > 1
                and getattr(getattr(self.scheduler, "token_to_kv_pool_allocator", None), "_pipeline_index", None)
                is not None):
            from .qsa_checkpoints import reserve_checkpoints

            def vote(name, offers, *, error):
                ballot_stage = stage if name == "qsa.checkpoint_slots" else name
                ballots = self.exchange(ballot_stage, (signature, offers), error=error)
                if any(peer[0] != signature for peer in ballots):
                    raise RankConsensusError(f"PP checkpoint batch differs: {ballots}")
                return [peer[1] for peer in ballots]

            if batch is None or error is not None:
                vote("qsa.checkpoint_slots", ([], 0), error=error)
            else:
                reserve_checkpoints(batch, vote)
        else:
            self.agree(stage, signature, error=error, tp_only=tp_only)
        if stage == "selected":
            self.committed_signature = signature

    def begin_admission(self, req, states):
        """Accept tier-placement differences for one logical prefix.

        A rank which completed an earlier deferred H2D can have the prefix on
        device while a peer still sees the same prefix in host cache.  The
        request identity and logical input must remain identical; only the
        local materialization state may differ.
        """
        stable_keys = ("rid", "input", "context", "max_new", "output", "admitted")
        reference = {key: states[0][key] for key in stable_keys}
        if any(({key: state[key] for key in stable_keys} != reference for state in states[1:])):
            raise RankConsensusError(
                f"rank admission input mismatch before materialization: {states}"
            )
        if reference["rid"] != str(req.rid):
            raise RankConsensusError(
                f"rank admission request mismatch: local={req.rid} states={states}"
            )
        self.admission_materialization = {
            "rid": str(req.rid),
            "required": any((state["needs_load"] for state in states)),
            "done": False,
            "accepted": None,
        }

    def materialized(self, req, *, ready, context, error=None):
        """AND actual load-back completion before any rank commits prefill.

        This is deliberately after the real allocator call, rather than a
        capacity preview.  On rejection, a successful peer may have populated
        an ordinary cache node, but no request state or prefill batch has been
        committed.  The waiting request is re-matched on the next scheduler
        pass and the current pass can continue with decode.
        """
        state = self.admission_materialization
        if state is None or state["rid"] != str(req.rid):
            raise RankConsensusError(f"missing materialization state for request {req.rid}")
        if state["done"]:
            return bool(state["accepted"])
        values = self.exchange(
            "admission_materialize",
            {"rid": str(req.rid), "ready": bool(ready), "context": int(context)},
            error=error,
        )
        accepted = all(
            (value["rid"] == str(req.rid) and value["ready"] for value in values)
        ) and all((value["context"] == values[0]["context"] for value in values[1:]))
        state["done"] = True
        state["accepted"] = accepted
        if accepted:
            self.prefill_backoff_failures = 0
            self.prefill_backoff_until = 0.0
        else:
            self.defer_prefill("admission_materialize", values)
        return accepted

    def defer_prefill(self, stage, values):
        if self.has_running_decode:
            self.prefill_backoff_failures = 0
            self.prefill_backoff_until = 0.0
        else:
            self.prefill_backoff_failures = min(self.prefill_backoff_failures + 1, 5)
            delay = min(self.prefill_backoff_base * 2 ** (self.prefill_backoff_failures - 1), 0.2)
            self.prefill_backoff_until = time.monotonic() + delay
        decision = (
            "defer_prefill_run_decode" if self.has_running_decode else "defer_prefill_backoff"
        )
        self.report_restriction(stage, values, decision)

    def prefill_backoff_active(self):
        """Back off allocation retries only when there is no decode work."""
        return not self.has_running_decode and time.monotonic() < self.prefill_backoff_until

    def row(self, req):
        return next(
            (r for r in (self.prefill_plan or {}).get("rows", []) if r["rid"] == str(req.rid)), None
        )


def _runtime(scheduler):
    runtime = getattr(scheduler, "_kvcached_rank_coordinator", None)
    if runtime is None:
        runtime = RankCoordinator(scheduler)
        scheduler._kvcached_rank_coordinator = runtime
    return runtime


def installed() -> bool:
    return _PATCHED


def _skip_rank_coordination(reason: str) -> bool:
    LOG.info(
        "Skipping SGLang rank coordination (%s). "
        "Multi-rank DeepSeek V4 and resident DSA keep native KV storage.",
        reason,
    )
    return False


def patch_rank_coordination(scheduler_module) -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if not _enabled("ENABLE_KVCACHED"):
        return False
    try:
        from sglang.srt.constrained.grammar_manager import GrammarManager
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        policy = admission_module()
        PrefillAdder, AddReqResult = policy.PrefillAdder, policy.AddReqResult
        if hasattr(policy, "SchedulePolicy"):
            planner = policy.SchedulePolicy
        else:
            from sglang.srt.managers.schedule_policies.planner import SchedulePlanner

            planner = SchedulePlanner
    except ImportError as exc:
        return _skip_rank_coordination(f"scheduler import failed: {exc}")

    from .pipeline import patch_pipeline_progress, select_rank_coordination

    Scheduler = getattr(scheduler_module, "Scheduler", None)
    if Scheduler is None:
        return _skip_rank_coordination("missing Scheduler")
    hooks = (
        (Scheduler, ("get_next_batch_to_run", "get_new_batch_prefill",
                     "get_num_allocatable_reqs", "run_batch")),
        (PrefillAdder, ("add_one_req", "_select_prefill_admission",
                       "_commit_prefill_admission", "add_chunked_req")),
        (planner, ("calc_priority",)),
        (GrammarManager, ("get_ready_grammar_requests",)),
        (ScheduleBatch, ("check_decode_mem", "prepare_for_extend", "prepare_for_decode")),
    )
    for owner, names in hooks:
        for name in names:
            if not callable(getattr(owner, name, None)):
                owner_name = getattr(owner, "__name__", type(owner).__name__)
                return _skip_rank_coordination(f"missing method {owner_name}.{name}")
    original_init = Scheduler.__init__

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._kvcached_coordinate_ranks = select_rank_coordination(self)

    original_next = Scheduler.get_next_batch_to_run
    original_new = Scheduler.get_new_batch_prefill
    native_add = PrefillAdder.add_one_req
    original_add = native_add
    original_select = PrefillAdder._select_prefill_admission
    original_commit = PrefillAdder._commit_prefill_admission
    original_chunk = PrefillAdder.add_chunked_req
    original_sort = planner.calc_priority
    original_grammar = GrammarManager.get_ready_grammar_requests
    original_check = ScheduleBatch.check_decode_mem
    original_slots = Scheduler.get_num_allocatable_reqs
    original_run = Scheduler.run_batch

    def empty_prefill(running_batch):
        from sglang.srt.managers.scheduler import NextBatchPlan

        return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

    def admission_shape(admission):
        return {
            name: getattr(admission, name)
            for name in ("prefix_len", "extend_len", "max_new_tokens", "is_chunked", "replay_len", "chunk_limit", "branch_cut")
            if hasattr(admission, name)
        }

    # Since 0.5.21 the adder delegates capacity checks to PrefillBudget.
    # Coordinate the native verdict, not the individual (short-circuited)
    # reads of its total, current and window pools.
    separate_budget = not hasattr(PrefillAdder, "rem_swa_tokens")
    if separate_budget:
        try:
            from sglang.srt.mem_cache.prefill_budget import PrefillBudget
        except ImportError:
            return _skip_rank_coordination("missing PrefillAdder.rem_swa_tokens and PrefillBudget")
        if not (
            callable(getattr(PrefillAdder, "budget_state", None))
            and all(callable(getattr(PrefillBudget, name, None)) for name in ("reserve", "check_prefill"))
            and all(
                isinstance(getattr(PrefillBudget, name, None), property)
                for name in ("remaining_total", "remaining_current")
            )
            and any(
                isinstance(getattr(PrefillBudget, name, None), property)
                for name in ("remaining_swa", "remaining_window_tokens")
            )
        ):
            return _skip_rank_coordination("unsupported PrefillBudget")
        original_state = PrefillAdder.budget_state

        @functools.wraps(original_state)
        def budget_state(self):
            runtime = _ACTIVE.get()
            if runtime is None:
                return original_state(self)
            state, error = None, None
            try:
                state = original_state(self).name
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            decisions = runtime.exchange("budget.state", state, error=error)
            if "NO_TOKEN" in decisions:
                return AddReqResult.NO_TOKEN
            if "OTHER" in decisions:
                return AddReqResult.OTHER
            return AddReqResult.CONTINUE

        PrefillAdder.budget_state = budget_state

    budget_properties = {}
    budget_names = () if separate_budget else ("rem_total_tokens", "cur_rem_tokens", "rem_swa_tokens")
    for name in budget_names:
        prop = getattr(PrefillAdder, name, None)
        if not isinstance(prop, property) or prop.fget is None:
            return _skip_rank_coordination(f"missing readable property PrefillAdder.{name}")
        budget_properties[name] = prop

    # On static storage the scheduler uses this imported predicate to choose
    # when a prefix hit acquires its Mamba copy-on-write slot. The QSA pools
    # compete for the same physical memory. Defer the take until the voted
    # preparation, including the native cleanup of an unadmitted match.
    native_shares_memory = getattr(scheduler_module, "shares_memory", None)
    if native_shares_memory is not None:
        @functools.wraps(native_shares_memory)
        def shares_memory(allocator):
            if _ACTIVE.get() is not None and getattr(allocator, "_pipeline_index", None) is not None:
                return True
            return native_shares_memory(allocator)

        scheduler_module.shares_memory = shares_memory

    allocation = sys.modules.get("sglang.srt.mem_cache.allocation")
    native_req_slots = getattr(allocation, "alloc_req_slots", None)
    if allocation is not None and native_req_slots is not None:
        state_exhausted = getattr(sys.modules.get("sglang.srt.mem_cache.kv.state_storage"), "StateSlotsExhausted", ())

        def take_qsa_slots(storage, state, reqs, tree_cache):
            # Static storage still binds the rows, working state and tracking
            # buffers. No tree means ensure_mamba_capacity cannot evict locally.
            return native_req_slots(storage, state, reqs, None)

        @functools.wraps(native_req_slots)
        def alloc_req_slots(*args, **kwargs):
            runtime = _ACTIVE.get()
            if runtime is None or not runtime.qsa_slots_pending:
                return native_req_slots(*args, **kwargs)
            try:
                rows = take_qsa_slots(*args, **kwargs)
            except state_exhausted as exc:
                raise PrefillAllocationMiss("native state slots exhausted") from exc
            if not runtime.vote_qsa_request_slots(rows is not None):
                raise PrefillAllocationMiss("a rank could not acquire QSA request state")
            return rows

        setattr(allocation, "alloc_req_slots", alloc_req_slots)

    validate_request = getattr(Scheduler, "_set_or_validate_priority", None)
    if validate_request is not None and hasattr(Scheduler, "_reject_bad_request"):
        @functools.wraps(validate_request)
        def validate(self, req):
            if (getattr(self, "_kvcached_coordinate_ranks", False)
                    and getattr(self.token_to_kv_pool_allocator, "_pipeline_index", None) is not None
                    and (req.beam_group is not None or req.multimodal_inputs is not None)):
                self._reject_bad_request(req, "KVCached QSA pipeline parallelism supports text requests without beam search")
                return False
            return validate_request(self, req)

        Scheduler._set_or_validate_priority = validate

    for name, prop in budget_properties.items():

        def coordinated_budget(original, stage):

            @functools.wraps(original)
            def getter(self):
                runtime = _ACTIVE.get()
                if runtime is None:
                    return original(self)
                value, error = (None, None)
                try:
                    value = original(self)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                if stage == "rem_total_tokens" and runtime.outer_required is not None:
                    required = runtime.outer_required
                    runtime.outer_required = None
                    values = runtime.exchange(
                        "admission_total_gate",
                        {"required": required, "available": value},
                        error=error,
                    )
                    # Make the native local-demand comparison test the largest
                    # peer demand, including a host-only prefix.
                    return (
                        min(v["available"] for v in values)
                        + required
                        - max(v["required"] for v in values)
                    )
                values = runtime.exchange("budget." + stage, value, error=error)
                decision = min(values)
                if any((v != values[0] for v in values[1:])):
                    runtime.report_restriction("budget." + stage, values, decision)
                return decision

            return getter

        setattr(
            PrefillAdder,
            name,
            property(coordinated_budget(prop.fget, name), prop.fset, prop.fdel, prop.__doc__),
        )

    @functools.wraps(original_next)
    def next_batch(self, running_batch, last_batch):
        if not getattr(self, "_kvcached_coordinate_ranks", False):
            return original_next(self, running_batch, last_batch)
        progress = getattr(self, "_kvcached_pipeline_progress", None)
        if progress is not None:
            progress.before_admission()
        runtime = _runtime(self)
        if runtime.size == 1:
            return original_next(self, running_batch, last_batch)
        runtime.start(running_batch, last_batch)
        token = _ACTIVE.set(runtime)
        selected = False
        try:
            try:
                with runtime.capacity_context():
                    result = original_next(self, running_batch, last_batch)
            except RankConsensusError:
                raise
            except Exception as exc:
                runtime.selected(None, error=f"{type(exc).__name__}: {exc}")
                raise
            runtime.selected(result.batch_to_run)
            selected = True
            return result
        finally:
            _ACTIVE.reset(token)
            if runtime.mtp:
                # Native alloc_extend consumes the claimed pages. On an early
                # exit only unused reservations are still held here.
                runtime.mtp_window = None
                try:
                    self.token_to_kv_pool_allocator._kvcached_release_decode_reservation()
                except Exception:
                    if selected:
                        raise
                    # A failed rollback poisons the allocator. Keep the original
                    # consensus error visible on this rank as well as its peers.
                    LOG.exception("Failed to release MTP reservation during scheduler error handling")
            index = getattr(getattr(self, "token_to_kv_pool_allocator", None), "_pipeline_index", None)
            if index is not None:
                index.release_pipeline_decode()

    @functools.wraps(original_grammar)
    def grammar(self, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is not None:
            if runtime.grammar_polled:
                return []
            runtime.grammar_polled = True
        return original_grammar(self, *args, **kwargs)

    @functools.wraps(original_sort)
    def sort(self, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is not None and runtime.priority_sorted:
            # New schedulers reorder the queue using the returned iterable.
            queue = runtime.scheduler.waiting_queue
            return list(queue) if hasattr(queue, "reorder") else None
        return original_sort(self, *args, **kwargs)

    @functools.wraps(original_new)
    def new(self, running_batch):
        runtime = _ACTIVE.get()
        if runtime is None:
            return original_new(self, running_batch)
        allocator = getattr(
            getattr(self, "req_to_token_pool", None), "_kvcached_dsv4_request_state", None
        )
        previous_chunk_limit = None
        applied_limit: int | None = None
        try:
            candidates: dict[str, Any] | None = None
            error = None
            try:
                if self.grammar_manager.has_waiting_grammars():
                    for req in self.grammar_manager.get_ready_grammar_requests():
                        self._add_request_to_queue(req)
                queue = self.waiting_queue
                if hasattr(queue, "reorder"):
                    preempt = getattr(self, "enable_priority_preemption", False)
                    full = (bool(running_batch.reqs) and running_batch.batch_is_full
                            and not getattr(self, "is_hybrid_swa", False)
                            and not preempt)
                    eligible = self.chunked_req is not None or (bool(queue) and not full)
                    if eligible and self.chunked_req is None and running_batch.reqs and not preempt:
                        # A borrowed session row can increase the row budget,
                        # but cannot add another slot to a full PP microbatch.
                        get_parallel = getattr(scheduler_module, "get_parallel", None)
                        if get_parallel is not None:
                            max_batch = get_parallel().pp_max_micro_batch_size
                            eligible = max_batch is None or len(running_batch.reqs) < max_batch
                    if not all(runtime.exchange("prefill_eligible", eligible)):
                        runtime.prepare({"p": None})
                        return empty_prefill(running_batch)
                    if not running_batch.reqs:
                        running_batch.batch_is_full = False
                runtime.agree(
                    "prefill_input",
                    {
                        "waiting": _request_state(queue) if hasattr(queue, "reorder") else [str(r.rid) for r in queue],
                        "chunk": str(self.chunked_req.rid)
                        if self.chunked_req is not None
                        else None,
                    },
                )
                if hasattr(queue, "reorder"):
                    if hasattr(self, "_ack_waiting_health_checks"):
                        self._ack_waiting_health_checks()
                    owner = getattr(self, "schedule_planner", None) or self.policy
                    if hasattr(owner, "poll_storage_prefetches"):
                        owner.poll_storage_prefetches(queue)
                ordered = order_waiting(self, running_batch)
                if hasattr(queue, "reorder"):
                    queue.reorder(ordered)
                runtime.priority_sorted = True
                leading = self.chunked_req
                if leading is None:
                    # Preview skips completed entries still awaiting queue cleanup.
                    leading = next((req for req in queue if not req.finished()), None)
                limit = getattr(leading, "_kvcached_qsa_retry", None)
                retry = (str(leading.rid), limit) if leading is not None and limit is not None else None
                backoff_states = runtime.exchange(
                    "prefill_backoff", {"active": runtime.prefill_backoff_active(), "retry": retry}
                )
                if retry is not None and all(state["retry"] == retry for state in backoff_states):
                    if limit == 0:
                        runtime.reject_qsa_retry(leading)
                        runtime.prepare({"p": None})
                        return empty_prefill(running_batch)
                    previous_chunk_limit = self.chunked_prefill_size
                    if previous_chunk_limit is not None:
                        self.chunked_prefill_size = min(previous_chunk_limit, limit)
                    applied_limit = limit
                if self.chunked_req is not None and any(
                    (state["active"] for state in backoff_states)
                ):
                    runtime.prepare({"p": None})
                    return empty_prefill(running_batch)
                if self.chunked_req is None and any((state["active"] for state in backoff_states)):
                    runtime.slot_budget = 0
                    runtime.new_slot_budget = 0
                    candidates = {"p": None}
                    runtime.prepare(candidates)
                    result = original_new(self, running_batch)
                    running_batch.batch_is_full = False
                    return result
                preview_matches: dict[str, Any] = {}

                def shadow(slots, **kwargs):
                    token = _ACTIVE.set(None)
                    try:
                        return preview(
                            self, running_batch, slots=slots, match_cache=preview_matches, **kwargs
                        )
                    finally:
                        _ACTIVE.reset(token)

                runtime.reserve_slots(
                    lambda: original_slots(
                        self, len(running_batch.reqs), **{"running_batch": running_batch}
                    ),
                    demand_preview=shadow if allocator is not None or runtime.pp_size > 1 else None,
                    matches=preview_matches,
                )
                def preview_slots() -> dict[str, Any]:
                    return shadow(runtime.slot_budget,
                                  **{"new_slots": runtime.new_slot_budget} if runtime.new_slot_budget is not None else {})

                candidates = preview_slots()
                backing: Any = getattr(self, "token_to_kv_pool_allocator", None)
                order = getattr(backing, "_kvcached_prefill_order", None)
                if order is not None and runtime.slot_budget and (self.waiting_queue or self.chunked_req is not None):
                    first = self.chunked_req if self.chunked_req is not None else self.waiting_queue[0]
                    admission = (runtime.start_state, str(first.rid), runtime.slot_budget, runtime.token_budget)
                    candidates["free_order"] = order(admission)
            except RankConsensusError:
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            restore = None
            if runtime.prepare(candidates, error=error):
                previous_budget = runtime.token_budget
                improved = True
                try:
                    try:
                        restore = backing._kvcached_stage_prefill_order(admission)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    # Use the same capacity policy as an actual sorted
                    # allocation, including its allowance for future tokens.
                    runtime.refresh_token_budget("prefill_sorted_capacity", error)
                    improved = runtime.token_budget[0] > previous_budget[0]
                    if improved:
                        try:
                            candidates = preview_slots()
                            candidates["funding"] = backing._kvcached_prefill_funding(candidates["p"], self.tree_cache)
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                        runtime.prepare(candidates, error=error)
                finally:
                    if runtime.prefill_plan is None:
                        if restore is not None:
                            restore(no_gain=not improved)
                            restore = None
                        runtime.token_budget = previous_budget
                        backing._kvcached_update_budget(previous_budget)
            if ((applied_limit is not None or runtime.qsa_slot_miss)
                    and leading is not None and runtime.prefill_plan is None
                    and not runtime.other_pipeline_work(leading)):
                if applied_limit is None:
                    # A slot miss before allocation never reaches record_qsa_miss.
                    # Give the idle head one aligned retry on every rank.
                    leading._kvcached_qsa_retry = runtime.retry_alignment()
                    return empty_prefill(running_batch)
                # A matched prefix can require more replay rows than the
                # smaller cut permits. Avoid parking the same idle head forever.
                step = runtime.retry_alignment()
                smaller = max(step, applied_limit // 2 // step * step)
                leading._kvcached_qsa_retry = smaller if previous_chunk_limit is not None and smaller < applied_limit else 0
                return empty_prefill(running_batch)
            if allocator is not None:
                # If the row leases left too little room for even one token
                # prefix, retry a smaller window when the next round starts.
                minimum = 0 if runtime.leading_row_reused else 1
                if runtime.prefill_plan is None and (runtime.new_slot_budget or 0) > minimum:
                    runtime.row_retry_cap = runtime.new_slot_budget // 2
                elif runtime.prefill_plan is not None or runtime.new_slot_budget == 0:
                    runtime.row_retry_cap = None
            attempt = PrefillScheduleSnapshot(self)
            runtime.prefill_attempt = attempt
            try:
                result = original_new(self, running_batch)
            except PrefillPrepareDeferred:
                rollback_error = None
                try:
                    attempt.rollback(running_batch)
                except Exception as exc:
                    rollback_error = f"{type(exc).__name__}: {exc}"
                runtime.exchange("prepare_extend.schedule_rollback", True, error=rollback_error)
                result = empty_prefill(running_batch)
            finally:
                runtime.prefill_attempt = None
            if restore is not None:
                committed = getattr(result, "batch_to_run", result) is not None
                runtime.agree("prefill_order.committed", committed)
                if not committed:
                    restore_error = None
                    prior_quote = None
                    try:
                        prior_quote = restore(after_native=True)
                    except Exception as exc:
                        restore_error = f"{type(exc).__name__}: {exc}"
                    runtime.refresh_token_budget("prefill_restored_capacity", restore_error)
                    backing._kvcached_keep_prefill_rejection(prior_quote, admission, runtime.token_budget)
            return result
        except RankConsensusError:
            try:
                runtime.release_slots()
            except Exception:
                LOG.exception("C128 rollback failed after rank consensus failure")
            raise
        finally:
            if applied_limit is not None:
                self.chunked_prefill_size = previous_chunk_limit
            if runtime.row_reservation is not None:
                runtime.release_slots(refresh=True)

    @functools.wraps(original_slots)
    def slots(self, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is not None and runtime.slot_budget is not None:
            return runtime.slot_budget
        return original_slots(self, *args, **kwargs)

    @functools.wraps(original_add)
    def add(self, req, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is None:
            return native_add(self, req, *args, **kwargs)
        local_input = {
            "rid": str(req.rid),
            "input": len(req.full_untruncated_fill_ids),
            "context": prefix_length(req) + int(req.host_hit_length),
            "prefix": prefix_length(req),
            "host": int(req.host_hit_length),
            "swa_host": window_hit(req),
            "needs_load": bool(req.needs_host_load_back()),
            "max_new": req.sampling_params.max_new_tokens,
            "output": len(req.output_ids),
            "admitted": [str(r.rid) for r in self.can_run_list],
        }
        states = runtime.exchange("admission_input", local_input)
        runtime.begin_admission(req, states)
        if runtime.planned and runtime.row(req) is None:
            runtime.admission_materialization = None
            return AddReqResult.OTHER
        error, result = (None, None)
        cache: Any = getattr(self, "tree_cache", None)
        original_init_load_back: Any = (
            getattr(cache, "init_load_back", None) if cache is not None else None
        )
        original_load_back = getattr(cache, "load_back", None) if cache is not None else None
        own_init_load_back = (
            getattr(cache, "__dict__", {}).get("init_load_back") if cache is not None else None
        )
        own_load_back = (
            getattr(cache, "__dict__", {}).get("load_back") if cache is not None else None
        )
        load_state = {"called": False, "success": None}
        budget: Any = getattr(self, "memory_budget", None)
        state_slots_fit: Any = getattr(budget, "state_slots_fit", None)
        own_slots_fit = getattr(budget, "__dict__", {}).get("state_slots_fit")
        allocator = getattr(runtime.scheduler, "token_to_kv_pool_allocator", None)
        defer_state = hasattr(budget, "prepare_state_slots") and getattr(allocator, "_pipeline_index", None) is not None
        own_prepare = getattr(budget, "__dict__", {}).get("prepare_state_slots")

        initial_slot_check = True

        def coordinated_slots_fit(count):
            nonlocal initial_slot_check
            # Only the gate before selection is unconditional. After commit,
            # admits_more() may skip the slot check on a token-starved rank.
            # budget_state() already votes on that combined verdict.
            if not initial_slot_check or _ACTIVE.get() is None:
                return state_slots_fit(count)
            initial_slot_check = False
            ready, error = False, None
            try:
                ready = state_slots_fit(count)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            return all(runtime.exchange("admission_state_slots", ready, error=error))
        if original_init_load_back is not None and original_load_back is not None:

            def tracked_load_back(*load_args, **load_kwargs):
                load_state["called"] = True
                load_state["success"] = bool(original_load_back(*load_args, **load_kwargs))
                return load_state["success"]

            cache.load_back = tracked_load_back

        def coordinated_init_load_back(params):
            loaded, load_error = (None, None)
            try:
                loaded = original_init_load_back(params)
            except Exception as exc:
                load_error = f"{type(exc).__name__}: {exc}"
            ready = loaded is not None
            if load_state["called"]:
                ready = ready and bool(load_state["success"])
            loaded_count = 0
            if loaded is not None:
                try:
                    # Since 0.5.22 load-back returns a length instead of indices.
                    loaded_count = loaded[0] if isinstance(loaded[0], int) else len(loaded[0])
                except Exception as exc:
                    load_error = f"{type(exc).__name__}: {exc}"
                    ready = False
            context = prefix_length(req) + loaded_count
            if not runtime.materialized(req, ready=ready, context=context, error=load_error):
                return None
            return loaded

        if original_init_load_back is not None:
            cache.init_load_back = coordinated_init_load_back
        if state_slots_fit is not None:
            budget.state_slots_fit = coordinated_slots_fit
        if defer_state:
            # 1.0.1 may evict after selection but before committing admission.
            # Selection already priced these slots. Bind them in prepare_extend.
            budget.prepare_state_slots = lambda state_slots: True
        try:
            try:
                if not separate_budget and hasattr(self, "_mamba_gap_budget_for_req"):
                    CLIP_MAX_NEW_TOKENS = policy.CLIP_MAX_NEW_TOKENS

                    runtime.outer_required = (
                        len(req.full_untruncated_fill_ids)
                        - prefix_length(req)
                        + min(
                            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
                            CLIP_MAX_NEW_TOKENS,
                        )
                        + self.page_size
                        + self._mamba_gap_budget_for_req(req)
                    )
                result = original_add(self, req, *args, **kwargs)
            except _PrefillDeferred:
                result = AddReqResult.OTHER
        except RankConsensusError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if defer_state:
                if own_prepare is None:
                    del budget.prepare_state_slots
                else:
                    budget.prepare_state_slots = own_prepare
            if state_slots_fit is not None:
                if own_slots_fit is None:
                    del budget.state_slots_fit
                else:
                    budget.state_slots_fit = own_slots_fit
            if original_init_load_back is not None:
                if own_init_load_back is None:
                    del cache.init_load_back
                else:
                    cache.init_load_back = own_init_load_back
            if original_load_back is not None:
                if own_load_back is None:
                    del cache.load_back
                else:
                    cache.load_back = own_load_back
        try:
            outcomes = runtime.exchange(
                "admission_result",
                {
                    "result": getattr(result, "name", None),
                    "admitted": [str(r.rid) for r in self.can_run_list],
                },
                error=error,
            )
            if any(v["admitted"] != outcomes[0]["admitted"] for v in outcomes):
                raise RankConsensusError(f"prefill admission membership differs: {outcomes}")
            verdicts = {v["result"] for v in outcomes}
            if len(verdicts) > 1:
                if not verdicts <= {"CONTINUE", "NO_TOKEN", "OTHER"}:
                    raise RankConsensusError(f"prefill admission results differ: {outcomes}")
                return AddReqResult.NO_TOKEN if "NO_TOKEN" in verdicts else AddReqResult.OTHER
            return result
        finally:
            runtime.admission_materialization = None
            runtime.outer_required = None

    @functools.wraps(original_select)
    def select(self, req, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is None:
            return original_select(self, req, **kwargs)
        admission: Any = None
        error = None
        token = _ACTIVE.set(None)
        try:
            admission = original_select(self, req, **kwargs)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            _ACTIVE.reset(token)
        if runtime is not None and runtime.planned and (not isinstance(admission, AddReqResult)):
            row = runtime.row(req)
            if error is None and (
                row is None
                or (
                    not row.get("host_load", False)
                    and (
                        admission.prefix_len != row["context"]
                        or admission.extend_len > row["tokens"]
                    )
                )
            ):
                admission = AddReqResult.OTHER
        value = (
            None
            if error
            else {"reject": admission.name}
            if isinstance(admission, AddReqResult)
            else {"shape": admission_shape(admission)}
        )
        values = runtime.exchange("admission_select", value, error=error)
        if any((v != values[0] for v in values[1:])):
            runtime.report_restriction("admission_select", values, "reject_prefill")
        if any((v.get("reject") == "NO_TOKEN" for v in values)):
            return AddReqResult.NO_TOKEN
        if any(("reject" in v for v in values)) or any((v != values[0] for v in values[1:])):
            return AddReqResult.OTHER
        return admission

    @functools.wraps(original_commit)
    def commit(self, req, admission, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is not None:
            materialization = runtime.admission_materialization
            if materialization is not None and materialization["required"]:
                if not runtime.materialized(req, ready=True, context=prefix_length(req)):
                    raise _PrefillDeferred()
            runtime.agree(
                "admission_commit",
                {
                    "rid": str(req.rid),
                    "prefix": prefix_length(req),
                    "shape": admission_shape(admission),
                },
            )
        result = original_commit(self, req, admission, *args, **kwargs)
        if runtime is not None and runtime.prefill_attempt is not None:
            if hasattr(req, "lock_receipt") or hasattr(req, "lock"):
                runtime.prefill_attempt.record_admission(req)
        return result

    @functools.wraps(original_chunk)
    def chunk(self, req, *args, **kwargs):
        runtime = _ACTIVE.get()
        if runtime is None:
            return original_chunk(self, req, *args, **kwargs)
        runtime.agree(
            "chunk_input",
            {
                "rid": str(req.rid),
                "prefix": prefix_length(req),
                "input": len(req.full_untruncated_fill_ids),
                "max_new": req.sampling_params.max_new_tokens,
            },
        )
        row = runtime.row(req) if runtime.planned else None
        if runtime.planned and row is None:
            set_extend(req, prefix_length(req), prefix_length(req))
            if hasattr(self, "chunked_req_waits"):
                self.chunked_req_waits = True
            return req
        if row is not None and row.get("continuation"):
            limit = self.chunked_req_limit
            self.chunked_req_limit = row["tokens"] if limit is None else min(limit, row["tokens"])
        result, error = (None, None)
        try:
            result = original_chunk(self, req, *args, **kwargs)
        except RankConsensusError:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        runtime.agree(
            "chunk_result",
            {
                "pending": result is not None,
                "shape": request_row(req, "P") if req in self.can_run_list else None,
                "admitted": [str(r.rid) for r in self.can_run_list],
            },
            error=error,
        )
        return result

    @functools.wraps(original_check)
    def check(self, selected_indices=None):
        runtime = _ACTIVE.get()
        if runtime is None:
            return original_check(self, selected_indices=selected_indices)
        allocator = getattr(self, "token_to_kv_pool_allocator", None)
        previous = None
        recounted = False
        while True:
            local, error, ids = False, None, None
            try:
                indices = range(len(self.reqs)) if selected_indices is None else selected_indices
                ids = _mtp_window(self, indices) if runtime.mtp else [str(self.reqs[i].rid) for i in indices]
                local = original_check(self, selected_indices=selected_indices)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            states = runtime.exchange(
                "decode_capacity", {"ids": ids, "can_run": bool(local),
                                    "retry_eviction": getattr(allocator, "_kvcached_decode_eviction_tokens", 0),
                                    "budget_miss": getattr(allocator, "_kvcached_decode_budget_miss", False) is True},
                error=error
            )
            mismatch = any(s["ids"] != states[0]["ids"] for s in states[1:])
            accepted = not mismatch and all(s["can_run"] for s in states)
            if runtime.mtp:
                runtime.mtp_window = ids if accepted else None
            if not accepted:
                rollback_error = None
                try:
                    release = getattr(allocator, "_kvcached_release_decode_reservation", None)
                    if release is not None:
                        release()
                except Exception as exc:
                    rollback_error = f"{type(exc).__name__}: {exc}"
                runtime.exchange("decode_capacity.release", True, error=rollback_error)
                if mismatch:
                    raise RankConsensusError(f"decode retraction membership or MTP window differs: {states}")
            remaining = max(s.get("retry_eviction", 0) for s in states)
            retry_eviction = remaining and (previous is None or remaining < previous)
            # Give the same MTP batch one retry after every peer has returned its
            # tentative pages. A persistent shortfall goes to native retraction.
            stale_budget = not recounted and (runtime.mtp is not None or any(s.get("budget_miss") for s in states))
            if not accepted and (retry_eviction or stale_budget):
                # Refresh once for a stale admission snapshot. Further passes
                # require measurable progress evicting unlocked prefixes.
                recounted = True
                previous = remaining if remaining else None
                runtime.refresh_token_budget("decode_eviction_capacity")
                continue
            return accepted

    def wrap_prepare(original, name):

        @functools.wraps(original)
        def prepare(self, *args, **kwargs):
            runtime = _ACTIVE.get()
            if runtime is None:
                return original(self, *args, **kwargs)
            transaction = None
            if name == "prepare_extend" and runtime.prefill_attempt is not None:
                setup_error = None
                try:
                    transaction = PrefillAllocationTransaction.create(self)
                except Exception as exc:
                    setup_error = f"{type(exc).__name__}: {exc}"
                runtime.agree(
                    name + ".enter",
                    {
                        "ids": [str(r.rid) for r in self.reqs],
                        "transaction": transaction is not None,
                    },
                    error=setup_error,
                )
                if transaction is not None:
                    error, miss, result = (None, None, None)
                    # The native request-slot helper binds rows and Mamba state.
                    # Only after all peers pass it may token allocation evict KV.
                    runtime.qsa_slots_pending = (
                        transaction.qsa_held is not None and native_req_slots is not None
                        and getattr(self.token_to_kv_pool_allocator, "_pipeline_index", None) is not None
                    )
                    try:
                        with transaction:
                            result = original(self, *args, **kwargs)
                    except PrefillAllocationMiss as exc:
                        miss = str(exc)
                    except RankConsensusError:
                        raise
                    except Exception as exc:
                        LOG.exception(
                            "[kvcached-rank-consensus] local %s failed before forward; reqs=%s",
                            name,
                            [str(req.rid) for req in self.reqs],
                        )
                        error = f"{type(exc).__name__}: {exc}"
                    local_slot_miss = runtime.qsa_slots_pending
                    if local_slot_miss:
                        # An exception before the native helper returns still
                        # has to join peers waiting at the request-state vote.
                        if error is None and miss is None:
                            error = "static QSA prefill bypassed native request-slot acquisition"
                        runtime.vote_qsa_request_slots(False, error=error)
                    states = runtime.exchange(
                        name + ".ready", {"ready": miss is None, "miss": miss, "slot_miss": local_slot_miss}, error=error
                    )
                    if all((state["ready"] for state in states)):
                        transaction.commit()
                        for req in self.reqs:
                            if getattr(req, "_kvcached_qsa_retry", None) is not None:
                                req._kvcached_qsa_retry = None
                        runtime.prefill_retry_cap = None
                        return result
                    rollback_error = None
                    try:
                        transaction.rollback()
                    except Exception as exc:
                        rollback_error = f"{type(exc).__name__}: {exc}"
                    runtime.exchange(name + ".allocation_rollback", True, error=rollback_error)
                    if transaction.qsa_held is not None:
                        from .qsa_checkpoints import reclaim_for_retry

                        reclaim = any(s["slot_miss"] for s in states)
                        if not reclaim or not reclaim_for_retry(self, local_slot_miss, runtime):
                            runtime.record_qsa_miss(self.reqs)
                    runtime.defer_prefill(name + ".allocation", states)
                    raise PrefillPrepareDeferred()
            else:
                if runtime.mtp and name == "prepare_decode":
                    error = None
                    try:
                        window = _mtp_window(self, range(len(self.reqs)))
                        if window != runtime.mtp_window:
                            error = "MTP window changed after decode admission"
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    runtime.agree(name + ".enter", runtime.mtp_window, error=error)
                else:
                    runtime.agree(name + ".enter", [str(r.rid) for r in self.reqs])
            error, result = (None, None)
            try:
                result = original(self, *args, **kwargs)
            except RankConsensusError:
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            runtime.exchange(name + ".ready", True, error=error)
            return result

        return prepare

    @functools.wraps(original_run)
    def run(self, batch, *args, **kwargs):
        if not getattr(self, "_kvcached_coordinate_ranks", False):
            return original_run(self, batch, *args, **kwargs)
        runtime = _runtime(self)
        if runtime.size > 1:
            runtime.selected(batch, stage="forward")
        return original_run(self, batch, *args, **kwargs)

    Scheduler.get_next_batch_to_run = next_batch
    Scheduler.get_new_batch_prefill = new
    Scheduler.get_num_allocatable_reqs = slots
    PrefillAdder.add_one_req = add
    PrefillAdder.add_chunked_req = chunk
    PrefillAdder._select_prefill_admission = select
    PrefillAdder._commit_prefill_admission = commit
    def once_before_priority(method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            runtime = _ACTIVE.get()
            if runtime is None or not runtime.priority_sorted:
                return method(self, *args, **kwargs)
            return None

        return call

    if hasattr(planner, "poll_storage_prefetches"):
        planner.poll_storage_prefetches = once_before_priority(planner.poll_storage_prefetches)
    if hasattr(Scheduler, "_ack_waiting_health_checks"):
        Scheduler._ack_waiting_health_checks = once_before_priority(Scheduler._ack_waiting_health_checks)
    planner.calc_priority = sort
    GrammarManager.get_ready_grammar_requests = grammar
    ScheduleBatch.check_decode_mem = check
    ScheduleBatch.prepare_for_extend = wrap_prepare(
        ScheduleBatch.prepare_for_extend, "prepare_extend"
    )
    ScheduleBatch.prepare_for_decode = wrap_prepare(
        ScheduleBatch.prepare_for_decode, "prepare_decode"
    )
    Scheduler.run_batch = run
    patch_pipeline_progress(Scheduler)
    Scheduler.__init__ = initialize
    _PATCHED = True
    return True
