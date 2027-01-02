# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""CPU protocol and native-admission regressions; no model weights or CUDA."""

from __future__ import annotations

import ast
import copy
import importlib
import importlib.util
import os
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1] / "kvcached/integration/sglang/scheduler"
package = types.ModuleType("_rank_consensus_tests")
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
coord = importlib.import_module(package.__name__ + ".rank_coordination")
plans = importlib.import_module(package.__name__ + ".rank_plan")


class Req:
    def __init__(self, rid, tokens=16384, host=12288, output=0):
        self.rid = rid
        self.origin_input_ids = list(range(tokens))
        self.full_untruncated_fill_ids = self.origin_input_ids + [1] * output
        self.output_ids = [1] * output
        self.prefix_indices = []
        self.host_hit_length = host
        self.storage_hit_length = 0
        self.mamba_pool_idx = None
        self.swa_host_hit_length = 0
        self.is_retracted = self.retracted_stain = False
        self.beam_group = None
        self.kv = NS(kv_committed_len=tokens, cache_protected_len=0)
        self.sampling_params = NS(ignore_eos=False, max_new_tokens=200)
        self.last_node = self.best_match_node = rid
        self.set_extend_range(0, tokens)

    def set_extend_range(self, start, end):
        self.extend_range = NS(start=start, end=end, length=end - start)

    def init_next_round_input(self, tree=None, cow_mamba=False):
        assert not cow_mamba

    def needs_host_load_back(self):
        return self.host_hit_length > 0

    def finished(self):
        return False


def mode(name):
    return NS(name=name, is_decode=lambda: name == "DECODE", is_extend=lambda: name == "EXTEND")


class ThreadWorld:
    """Ordered, blocking object collectives with a timeout, not canned results."""

    def __init__(self, size):
        self.size = size
        self.local = threading.local()
        self.condition = threading.Condition()
        self.rounds = {}

    def gather(self, output, value, group=None):
        rank, step = (self.local.rank, getattr(self.local, "step", 0))
        self.local.step = step + 1
        with self.condition:
            rows = self.rounds.setdefault(step, {})
            rows[rank] = copy.deepcopy(value)
            self.condition.notify_all()
            if not self.condition.wait_for(lambda: len(rows) == self.size, timeout=5):
                raise TimeoutError(f"collective {step} hung: {rows}")
            output[:] = [copy.deepcopy(rows[i]) for i in range(self.size)]

    def run(self, worker):

        def invoke(rank):
            self.local.rank, self.local.step = (rank, 0)
            try:
                return worker(rank)
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(max_workers=self.size) as pool:
            return list(pool.map(invoke, range(self.size)))


class ContextTestCase(unittest.TestCase):
    def setUp(self):
        self.context = ExitStack()
        self.addCleanup(self.context.close)


class CoordinationFixture(ContextTestCase):
    separate_budget = split_planner = False

    def setUp(self):
        super().setUp()
        self.world = ThreadWorld(4)
        torch: Any = types.ModuleType("torch")
        dist: Any = types.ModuleType("torch.distributed")
        torch.distributed = dist
        dist.all_gather_object = self.world.gather
        self.context.enter_context(mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}))
        self.context.enter_context(
            mock.patch.dict(
                os.environ, {"ENABLE_KVCACHED": "true"}
            )
        )
        self.context.enter_context(mock.patch.object(coord, "_PATCHED", False))

        class Result(Enum):
            CONTINUE = auto()
            OTHER = auto()
            NO_TOKEN = auto()

        class Batch:
            transaction: Any
            tree_cache: Any
            prepare_error: bool
            allocate: Any
            token_to_kv_pool_allocator: Any
            req_to_token_pool: Any
            capacity_check: Any
            decode_allocate: Any = None

            def __init__(self, reqs, name="DECODE", capacity=True):
                self.reqs = reqs
                self.forward_mode = mode(name)
                self.batch_is_full = self.is_prefill_only = False
                self.seq_lens_cpu = [r.kv.kv_committed_len for r in reqs]
                self.capacity = capacity
                self.checks = 0

            def check_decode_mem(self, selected_indices=None):
                self.checks += 1
                if getattr(self, "check_error", False):
                    raise RuntimeError("simulated decode capacity failure")
                callback = getattr(self, "capacity_check", None)
                if callback is not None:
                    return callback()
                return self.capacity

            def prepare_for_extend(self):
                if getattr(self, "prepare_error", False):
                    raise RuntimeError("simulated prefill allocation failure")
                callback = getattr(self, "allocate", None)
                if callback is not None:
                    callback(self)

            def prepare_for_decode(self):
                if getattr(self, "prepare_error", False):
                    raise RuntimeError("simulated decode allocation failure")
                if self.decode_allocate is not None:
                    self.decode_allocate()

        class Adder:
            memory_budget: Any
            chunked_req_limit: int | None

            def __init__(self, available):
                self.available = available
                self.accepted: list[Any] = []
                self.can_run_list = self.accepted

            @property
            def rem_total_tokens(self):
                return self.available

            @property
            def cur_rem_tokens(self):
                return self.available

            @property
            def rem_swa_tokens(self):
                return self.available

            def budget_state(self):
                if self.available < 0:
                    return Result.OTHER
                if self.available == 0:
                    return Result.NO_TOKEN
                if hasattr(self, "memory_budget") and not self.memory_budget.state_slots_fit(1):
                    return Result.NO_TOKEN
                return Result.CONTINUE

            def add_one_req(self, req, **kwargs):
                if hasattr(self, "memory_budget"):
                    if not self.memory_budget.state_slots_fit(2):
                        return Result.NO_TOKEN
                    prepare = getattr(self.memory_budget, "prepare_state_slots", None)
                    if prepare is not None and not prepare(2):
                        return Result.NO_TOKEN
                    self.accepted.append(req)
                    return self.budget_state()
                if self.rem_total_tokens < len(req.origin_input_ids):
                    return Result.NO_TOKEN
                admission = self._select_prefill_admission(req)
                if admission == Result.OTHER:
                    return Result.OTHER
                self._commit_prefill_admission(req, admission)
                return Result.CONTINUE

            def _select_prefill_admission(self, req, **kwargs):
                return NS(
                    prefix_len=req.host_hit_length,
                    extend_len=len(req.origin_input_ids) - req.host_hit_length,
                    max_new_tokens=200,
                    is_chunked=False,
                )

            def _commit_prefill_admission(self, req, admission):
                req.set_extend_range(
                    admission.prefix_len, admission.prefix_len + admission.extend_len
                )
                self.accepted.append(req)

            def add_chunked_req(self, req, truncation_align_size=None):
                self.alignment = truncation_align_size
                if hasattr(self, "chunked_req_limit"):
                    req.set_extend_range(0, min(self.available, self.chunked_req_limit or self.available))
                self.accepted.append(req)
                return None

        class Policy:
            def __init__(self):
                self.calls = 0

            def poll_storage_prefetches(self, queue):
                self.polls = getattr(self, "polls", 0) + 1

            def calc_priority(self, waiting, running_batch=None, **kwargs):
                self.calls += 1
                self.ranking = (running_batch, kwargs)
                if hasattr(waiting, "reorder"):
                    return sorted(waiting, key=lambda req: req.rid)
                return None

        class Grammar:
            def has_waiting_grammars(self):
                return False

            def get_ready_grammar_requests(self):
                return []

        class Scheduler:
            _kvcached_coordinate_ranks: bool
            token_to_kv_pool_allocator: Any
            req_to_token_pool: Any
            available_slots: int
            enable_dp_attention: bool
            tree_cache: Any
            allocate: Any

            def __init__(self, rank, available, actual_available=None, bypass=False, capacity=True):
                self.tp_group = NS(world_size=4, rank_in_group=rank, ranks=list(range(4)))
                self.tp_cpu_group: Any = "instance-group"
                self.ps = NS(tp_size=4, pp_size=1)
                self.waiting_queue = [Req("prefill-request")]
                self.chunked_req = None
                self.forward_ct = 10
                self.grammar_manager = Grammar()
                self.policy = Policy()
                self.processed_tokens_counter = 0
                self.available = available
                self.actual_available = available if actual_available is None else actual_available
                self.bypass, self.capacity = (bypass, capacity)
                self.forwards = 0

            def get_next_batch_to_run(self, running_batch, last_batch):
                if self.bypass:
                    return NS(batch_to_run=running_batch)
                p = self.get_new_batch_prefill(running_batch)
                if hasattr(p, "batch_to_run"):
                    p = p.batch_to_run
                if p is not None:
                    return NS(batch_to_run=p)
                if not running_batch.check_decode_mem():
                    return NS(batch_to_run=None)
                running_batch.prepare_error = getattr(self, "decode_prepare_error", False)
                running_batch.prepare_for_decode()
                return NS(batch_to_run=running_batch)

            def _set_or_validate_priority(self, req):
                return True

            def _reject_bad_request(self, req, message):
                self.rejected = (req, message)

            def _ack_waiting_health_checks(self):
                self.health_checks = getattr(self, "health_checks", 0) + 1

            def get_new_batch_prefill(self, running_batch):
                self.native_chunk_limit = getattr(self, "chunked_prefill_size", None)
                if hasattr(self.waiting_queue, "reorder"):
                    self._ack_waiting_health_checks()
                    self.policy.poll_storage_prefetches(self.waiting_queue)
                    self.waiting_queue.reorder(self.policy.calc_priority(self.waiting_queue, running_batch))
                else:
                    self.policy.calc_priority(self.waiting_queue, running_batch)
                self.native_slots_seen = self.get_num_allocatable_reqs(len(running_batch.reqs))
                if self.native_slots_seen <= 0:
                    return None
                adder = Adder(self.actual_available)
                for req in self.waiting_queue:
                    if adder.add_one_req(req) != Result.CONTINUE:
                        break
                if adder.accepted:
                    batch = Batch(adder.accepted, "EXTEND")
                    batch.prepare_error = getattr(self, "prefill_prepare_error", False)
                    if hasattr(self, "allocate"):
                        batch.allocate = self.allocate
                        batch.token_to_kv_pool_allocator = self.token_to_kv_pool_allocator
                        batch.req_to_token_pool = self.req_to_token_pool
                    batch.prepare_for_extend()
                    return batch
                return None

            def run_batch(self, batch):
                self.forwards += 1

            def get_num_allocatable_reqs(self, *args, **kwargs):
                limit = getattr(self, "available_slots", 1)
                pool = getattr(self, "req_to_token_pool", None)
                return min(limit, pool.available_size()) if pool is not None else limit

        if self.separate_budget:
            delattr(Adder, "rem_swa_tokens")
            budget = NS(remaining_total=property(), remaining_current=property(),
                        remaining_window_tokens=property(), reserve=mock.Mock(), check_prefill=mock.Mock())
            self.context.enter_context(mock.patch.dict(
                sys.modules, {"sglang.srt.mem_cache.prefill_budget": NS(PrefillBudget=budget)}
            ))
        self.Batch, self.Scheduler, self.Adder, self.Result = (Batch, Scheduler, Adder, Result)

        def alloc_req_slots(storage, state, reqs, tree_cache):
            # Static SGLang first calls ensure_mamba_capacity, then binds rows.
            if tree_cache is not None and state is not None and not state.slots.slots_fit(1):
                tree_cache.evict_for_alloc(NS(state_slots=1))
            return storage.acquire(reqs)

        class StateSlotsExhausted(RuntimeError):
            pass

        self.slot_error = StateSlotsExhausted
        self.context.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    "sglang.srt.mem_cache.allocation": NS(alloc_req_slots=alloc_req_slots),
                    "sglang.srt.mem_cache.kv.state_storage": NS(StateSlotsExhausted=StateSlotsExhausted),
                    "sglang.srt.mem_cache.base_prefix_cache": NS(EvictParams=NS),
                    "sglang.srt.managers.scheduler": NS(Scheduler=Scheduler, NextBatchPlan=NS),
                    "sglang.srt.managers.schedule_batch": NS(ScheduleBatch=Batch),
                    "sglang.srt.managers.schedule_policy": NS(
                        PrefillAdder=Adder, SchedulePolicy=Policy, AddReqResult=Result, CLIP_MAX_NEW_TOKENS=4096
                    ),
                    "sglang.srt.constrained.grammar_manager": NS(GrammarManager=Grammar),
                },
            )
        )

        def preview(scheduler, running, **kwargs):
            req = scheduler.waiting_queue[0]
            p = plans.plan(
                "P", [dict(plans.request_row(req, "P", start=12288, tokens=4096), host_load=True)]
            )
            d = plans.plan("D", [plans.request_row(r, "D") for r in running.reqs])
            return {"p": p if scheduler.available >= 16384 else None, "d": d}

        self.context.enter_context(mock.patch.object(coord, "preview", side_effect=preview))
        pipeline = importlib.import_module(package.__name__ + ".pipeline")
        self.context.enter_context(mock.patch.object(pipeline, "select_rank_coordination", return_value=True))
        if self.split_planner:
            self.context.enter_context(mock.patch.dict(sys.modules, {
                "sglang.srt.managers.scheduler_components.prefill_admission": NS(
                    PrefillAdder=Adder, AddReqResult=Result, CLIP_MAX_NEW_TOKENS=4096
                ),
                "sglang.srt.managers.schedule_policies.planner": NS(SchedulePlanner=Policy),
            }))
            del sys.modules["sglang.srt.managers.schedule_policy"]
        self.assertTrue(coord.patch_rank_coordination(sys.modules["sglang.srt.managers.scheduler"]))

    def execute(
        self, capacities, actual=None, bypass=None, decode=None, configure=None, before_forward=None
    ):
        schedulers = [
            self.Scheduler(
                r,
                capacities[r],
                actual[r] if actual else None,
                bypass[r] if bypass else False,
                decode[r] if decode else True,
            )
            for r in range(4)
        ]

        def worker(rank):
            s = schedulers[rank]
            b = self.Batch([Req("decode", tokens=100, host=0, output=1)], capacity=s.capacity)
            if configure is not None:
                configure(rank, s, b)
            result = s.get_next_batch_to_run(b, None)
            if result.batch_to_run is not None:
                if before_forward is not None:
                    before_forward(rank, result.batch_to_run)
                s.run_batch(result.batch_to_run)
            return result.batch_to_run

        return (schedulers, self.world.run(worker))


class CoordinationTests(CoordinationFixture):
    def test_asymmetric_capacity_all_choose_decode(self):
        schedulers, results = self.execute([8192, 8192, 8192, 65536])
        self.assertEqual([b.forward_mode.name for b in results], ["DECODE"] * 4)
        self.assertEqual([s.policy.calls for s in schedulers], [1] * 4)
        self.assertTrue(all((s.waiting_queue[0].extend_range.start == 0 for s in schedulers)))

    def test_returned_queue_order_drives_preview_and_native_admission(self):
        class Queue(list):
            def reorder(self, rows):
                self[:] = rows

        def configure(rank, sched, batch):
            sched.waiting_queue = Queue([Req("z"), Req("a")])
            sched.disagg_prefill_bootstrap_queue = None

        schedulers, results = self.execute([65536] * 4, configure=configure)
        for sched, batch in zip(schedulers, results):
            self.assertEqual(batch.reqs[0].rid, "a")
            self.assertEqual((sched.policy.calls, sched.policy.polls, sched.health_checks), (1, 1, 1))

    def test_full_ordered_queue_skips_the_scan_and_runs_decode(self):
        class Queue(list):
            def reorder(self, rows):
                raise AssertionError("full decode batch sorted the waiting queue")

            def __iter__(self):
                raise AssertionError("full decode batch scanned the waiting queue")

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue([Req("pending")])
            batch.batch_is_full = True

        schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual([batch.forward_mode.name for batch in results], ["DECODE"] * 4)
        self.assertTrue(all(s.policy.calls == 0 for s in schedulers))

    def test_hybrid_swa_skips_queue_work_at_the_hard_microbatch_limit(self):
        class Queue(list):
            def reorder(self, rows):
                raise AssertionError("full PP microbatch sorted the waiting queue")

            def __iter__(self):
                raise AssertionError("full PP microbatch scanned the waiting queue")

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue([Req("pending")])
            scheduler.is_hybrid_swa = True
            batch.batch_is_full = False

        config = NS(pp_max_micro_batch_size=1)
        module = sys.modules["sglang.srt.managers.scheduler"]
        with mock.patch.object(module, "get_parallel", create=True, return_value=config):
            schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual([b.forward_mode.name for b in results], ["DECODE"] * 4)
        self.assertTrue(all(s.policy.calls == 0 for s in schedulers))

    def test_hard_microbatch_limit_preserves_native_priority_preemption_pass(self):
        class Queue(list):
            def reorder(self, rows):
                self[:] = rows

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue([Req("priority")])
            scheduler.disagg_prefill_bootstrap_queue = None
            scheduler.enable_priority_preemption = True
            batch.batch_is_full = True

        config = NS(pp_max_micro_batch_size=1)
        module = sys.modules["sglang.srt.managers.scheduler"]
        with mock.patch.object(module, "get_parallel", create=True, return_value=config):
            schedulers, _ = self.execute([65536] * 4, configure=configure)
        self.assertTrue(all(s.policy.calls == 1 for s in schedulers))

    def test_ordered_queue_checks_session_row_before_deferring_for_zero_slots(self):
        class Queue(list):
            def reorder(self, rows):
                self[:] = rows

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue([Req("session")])
            scheduler.waiting_queue[0].kv.req_pool_idx = 7
            scheduler.disagg_prefill_bootstrap_queue = None
            scheduler.available_slots = 0

        def reserve(runtime, query, **kwargs):
            self.assertEqual(query(), 0)
            self.assertEqual(plans.request_slot(runtime.scheduler.waiting_queue[0]), 7)
            runtime.slot_budget = 1

        with mock.patch.object(coord.RankCoordinator, "reserve_slots", reserve):
            schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual([b.reqs[0].rid for b in results], ["session"] * 4)
        self.assertTrue(all(s.native_slots_seen == 1 for s in schedulers))

    def test_rejects_only_unsupported_qsa_requests_at_queue_entry(self):
        scheduler = self.Scheduler(0, 65536)
        scheduler.token_to_kv_pool_allocator = NS(_pipeline_index=object())
        for beam, media in ((object(), None), (None, object())):
            req = NS(beam_group=beam, multimodal_inputs=media)
            self.assertFalse(scheduler._set_or_validate_priority(req))
            self.assertIs(scheduler.rejected[0], req)
        self.assertTrue(scheduler._set_or_validate_priority(NS(beam_group=None, multimodal_inputs=None)))
        scheduler._kvcached_coordinate_ranks = False
        self.assertTrue(scheduler._set_or_validate_priority(NS(beam_group=object(), multimodal_inputs=None)))

    def test_singleton_retry_reduces_aligned_chunks_before_retiring_one_request(self):
        req = NS(rid="r")
        scheduler = NS(page_size=64, truncation_align_size=128, chunked_req=None, _abort_unavailable=mock.Mock())
        runtime = coord.RankCoordinator.__new__(coord.RankCoordinator)
        runtime.scheduler = scheduler
        runtime.has_running_decode = False
        runtime.exchange = mock.Mock(side_effect=lambda stage, value, **kwargs: [value] * 4)
        for tokens, expected in ((320, 128), (128, 0)):
            runtime.prefill_plan = {"rows": [{"rid": "r", "tokens": tokens}]}
            runtime.record_qsa_miss([req])
            self.assertEqual(req._kvcached_qsa_retry, expected)
        runtime.reject_qsa_retry(req)
        scheduler._abort_unavailable.assert_called_once_with(req, message=mock.ANY)
        self.assertIsNone(req._kvcached_qsa_retry)

    def test_reduced_singleton_chunk_is_seen_by_preview_and_native_on_every_rank(self):
        original_preview = coord.preview.side_effect
        seen = {}

        def preview(scheduler, batch, **kwargs):
            seen[scheduler.tp_group.rank_in_group] = scheduler.chunked_prefill_size
            return original_preview(scheduler, batch, **kwargs)

        def configure(rank, scheduler, batch):
            scheduler.chunked_prefill_size = 512
            scheduler.waiting_queue[0]._kvcached_qsa_retry = 128

        coord.preview.side_effect = preview
        schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual(seen, dict.fromkeys(range(4), 128))
        self.assertEqual([s.native_chunk_limit for s in schedulers], [128] * 4)
        self.assertEqual([s.chunked_prefill_size for s in schedulers], [512] * 4)
        self.assertEqual([b.forward_mode.name for b in results], ["EXTEND"] * 4)

    def test_retry_respects_disabled_chunked_prefill(self):
        def configure(rank, scheduler, batch):
            scheduler.chunked_prefill_size = None
            scheduler.waiting_queue[0]._kvcached_qsa_retry = 128

        schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertTrue(all(s.native_chunk_limit is None for s in schedulers))
        self.assertEqual([b.forward_mode.name for b in results], ["EXTEND"] * 4)

    def test_one_rank_missing_qsa_state_slots_bounds_only_idle_retries(self):
        requests = [Req("head") for _ in range(4)]

        def preview(scheduler, batch, **kwargs):
            head = next(req for req in scheduler.waiting_queue if not req.finished())
            if scheduler.tp_group.rank_in_group != 2:
                return {"p": plans.plan("P", [plans.request_row(head, "P", start=0, tokens=128)])}
            result = {"p": None}
            adder = NS(memory_budget=NS(state_slots_fit=lambda count: False),
                       _prefill_charge=lambda req: (4096, 1))
            with ExitStack() as pins:
                self.assertFalse(plans._preview_budget(
                    adder, head, pins, 128, False, 200, qsa_head=result))
            return result

        coord.preview.side_effect = preview
        for busy, expected in ((True, None), (False, 128), (False, 0), (False, None)):
            self.world.rounds.clear()

            def configure(rank, scheduler, batch):
                if not busy:
                    batch.reqs.clear()
                done = Req("done")
                setattr(done, "finished", lambda: True)
                scheduler.waiting_queue = [done, requests[rank]]
                scheduler.page_size = 64
                scheduler.truncation_align_size = 128
                scheduler.chunked_prefill_size = 512
                scheduler._abort_unavailable = mock.Mock()

            schedulers, results = self.execute([65536] * 4, configure=configure)
            self.assertFalse(any(isinstance(result, BaseException) for result in results), results)
            for scheduler, req in zip(schedulers, requests):
                self.assertFalse(hasattr(scheduler.waiting_queue[0], "_kvcached_qsa_retry"))
                self.assertEqual(getattr(req, "_kvcached_qsa_retry", None), expected)
                if not busy and expected is None:
                    scheduler._abort_unavailable.assert_called_once_with(req, message=mock.ANY)
                else:
                    scheduler._abort_unavailable.assert_not_called()

    def test_empty_idle_retry_preview_checks_smaller_aligned_chunks(self):
        coord.preview.side_effect = lambda *args, **kwargs: {"p": None}
        for configured, attempted, next_cap in ((1024, 512, 256), (1024, 128, 0), (None, 512, 0)):
            self.world.rounds.clear()

            def configure(rank, scheduler, batch):
                batch.reqs.clear()
                scheduler.chunked_prefill_size = configured
                scheduler.page_size = 64
                scheduler.truncation_align_size = 128
                scheduler.waiting_queue[0]._kvcached_qsa_retry = attempted

            schedulers, results = self.execute([65536] * 4, configure=configure)
            self.assertFalse(any(isinstance(result, BaseException) for result in results), results)
            self.assertTrue(all(s.waiting_queue[0]._kvcached_qsa_retry == next_cap for s in schedulers))
            self.assertTrue(all(s.chunked_prefill_size == configured for s in schedulers))

    def test_reused_request_id_does_not_inherit_terminal_retry(self):
        def configure(rank, scheduler, batch):
            canceled = scheduler.waiting_queue.pop()
            canceled._kvcached_qsa_retry = 0
            scheduler.waiting_queue.append(Req(canceled.rid))

        _, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual([b.forward_mode.name for b in results], ["EXTEND"] * 4)

    def test_common_prefill_preserves_native_selection(self):
        schedulers, results = self.execute([65536] * 4)
        self.assertEqual([b.forward_mode.name for b in results], ["EXTEND"] * 4)
        self.assertEqual([b.reqs[0].extend_range.length for b in results], [4096] * 4)

    def test_native_pipeline_selects_and_runs_without_managed_collectives(self):
        scheduler = self.Scheduler(0, 65536, bypass=True)
        scheduler.ps.pp_size = 2
        scheduler._kvcached_coordinate_ranks = False
        running = self.Batch([Req("decode")])
        self.assertIs(scheduler.get_next_batch_to_run(running, None).batch_to_run, running)
        scheduler.run_batch(running)
        self.assertEqual(scheduler.forwards, 1)
        self.assertFalse(hasattr(scheduler, "_kvcached_rank_coordinator"))

    def test_dsa_sorted_preview_only_commits_an_admitted_prefill(self):
        for sorted_budget, funded, actual, mode, commits in (
            (65536, True, True, "EXTEND", 1), (8193, True, True, "DECODE", 0),
            (65536, False, True, "DECODE", 0), (65536, True, False, "DECODE", 0)
        ):
            self.world.rounds.clear()

            def configure(rank, scheduler, batch):
                scheduler.sorts = 0
                scheduler.tree_cache = NS()

                def update(counts):
                    scheduler.available = counts[0]
                    scheduler.actual_available = counts[0] if actual else 0

                def stage(admission):
                    scheduler.sorts += 1
                    def restore(*, no_gain=False, after_native=False):
                        scheduler.sorts -= 1
                    return restore

                scheduler.token_to_kv_pool_allocator = NS(
                    _kvcached_budget_counts=lambda: (sorted_budget if scheduler.sorts else 8192,),
                    _kvcached_budget_context=lambda counts: nullcontext(),
                    _kvcached_prefill_order=lambda admission: "changed" if rank == 0 else "ready",
                    _kvcached_prefill_funding=lambda plan, tree_cache: (
                        len((plan or {}).get("rows", [])) if funded or rank != 0 else 0, None),
                    _kvcached_invalidate_token_capacity=lambda: None,
                    _kvcached_update_budget=update, _kvcached_stage_prefill_order=stage,
                    _kvcached_keep_prefill_rejection=lambda prior, admission, counts: None,
                )

            schedulers, results = self.execute([8192] * 4, configure=configure)
            self.assertFalse(any(isinstance(result, Exception) for result in results), results)
            self.assertEqual([b.forward_mode.name for b in results], [mode] * 4)
            self.assertEqual([s.sorts for s in schedulers], [commits] * 4)
            self.assertEqual([s.available for s in schedulers], [sorted_budget if commits else 8192] * 4)

    def test_common_funding_preserves_peer_eviction_threshold(self):
        self.assertEqual(plans.common_funded_rows(2, [(1, 2), (0, 2)]), 2)
        self.assertEqual(plans.common_funded_rows(3, [(0, 2), (0, 2)]), 2)
        self.assertEqual(plans.common_funded_rows(2, [(1, None), (0, 2)]), 0)
        self.assertEqual(plans.common_funded_rows(2, [(1, 2), (1, 2)]), 1)
        self.assertEqual(plans.common_funded_rows(3, [(2, None), (0, 2)]), 2)

    def test_missing_memory_budget_keeps_native_scheduler(self):
        self.context.enter_context(mock.patch.dict(sys.modules, {"sglang.srt.mem_cache.prefill_budget": None}))
        scheduler = sys.modules["sglang.srt.managers.scheduler"]
        original = scheduler.Scheduler.get_new_batch_prefill
        allocation = sys.modules["sglang.srt.mem_cache.allocation"]
        take_slots = allocation.alloc_req_slots
        validate = scheduler.Scheduler._set_or_validate_priority
        total = self.Adder.rem_total_tokens
        delattr(self.Adder, "rem_swa_tokens")
        with mock.patch.object(coord, "_PATCHED", False), self.assertLogs(coord.LOG, "INFO") as logs:
            self.assertFalse(coord.patch_rank_coordination(scheduler))
            self.assertFalse(coord.installed())
            self.assertIs(scheduler.Scheduler.get_new_batch_prefill, original)
            self.assertIs(self.Adder.rem_total_tokens, total)
            self.assertIs(allocation.alloc_req_slots, take_slots)
            self.assertIs(scheduler.Scheduler._set_or_validate_priority, validate)
        self.assertFalse(hasattr(self.Adder, "rem_swa_tokens"))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("PrefillAdder.rem_swa_tokens", logs.output[0])
        self.assertIn("native KV storage", logs.output[0])

    def test_missing_scheduler_method_identifies_skipped_hook(self):
        scheduler = sys.modules["sglang.srt.managers.scheduler"]
        with (
            mock.patch.object(coord, "_PATCHED", False),
            mock.patch.object(scheduler.Scheduler, "run_batch", None),
            self.assertLogs(coord.LOG, "INFO") as logs,
        ):
            self.assertFalse(coord.patch_rank_coordination(scheduler))
        self.assertIn("Scheduler.run_batch", logs.output[0])

    def test_registration_is_idempotent(self):
        next_batch = self.Scheduler.get_next_batch_to_run
        run_batch = self.Scheduler.run_batch
        budget = self.Adder.rem_total_tokens
        self.assertTrue(coord.patch_rank_coordination(sys.modules["sglang.srt.managers.scheduler"]))
        self.assertIs(self.Scheduler.get_next_batch_to_run, next_batch)
        self.assertIs(self.Scheduler.run_batch, run_batch)
        self.assertIs(self.Adder.rem_total_tokens, budget)

    def test_budget_shrinks_after_preview_all_fall_back_to_decode(self):
        schedulers, results = self.execute([65536] * 4, actual=[65536, 65536, 65536, 0])
        self.assertEqual([b.forward_mode.name for b in results], ["DECODE"] * 4)
        self.assertEqual([s.forwards for s in schedulers], [1] * 4)

    def test_different_scheduler_branches_fail_without_collective_hang(self):
        schedulers, results = self.execute([65536] * 4, bypass=[False, False, False, True])
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_decode_capacity_requires_all_ranks(self):
        schedulers, results = self.execute([8192] * 4, decode=[True, True, True, False])
        self.assertEqual(results, [None] * 4)

    def test_qsa_request_state_miss_votes_before_any_rank_evicts_tokens(self):
        allocation = sys.modules["sglang.srt.mem_cache.allocation"]
        schedulers = [self.Scheduler(rank, 65536) for rank in range(4)]
        misses = [True]
        evictions = [0] * 4
        transactions = [mock.MagicMock(qsa_held=[]) for _ in range(4)]

        def worker(rank):
            runtime = coord._runtime(schedulers[rank])
            runtime.prefill_attempt = object()
            runtime.record_qsa_miss = mock.Mock()
            runtime.defer_prefill = mock.Mock()
            batch = self.Batch([Req("prefill")], "EXTEND")
            batch.transaction = transactions[rank]
            batch.token_to_kv_pool_allocator = NS(_pipeline_index=object())

            def acquire(reqs):
                if rank == 3 and misses[0]:
                    raise coord.PrefillAllocationMiss("Mamba slot unavailable")
                return [1]

            def allocate(batch):
                allocation.alloc_req_slots(NS(acquire=acquire), None, batch.reqs, None)
                evictions[rank] += 1

            batch.allocate = allocate
            token = coord._ACTIVE.set(runtime)
            try:
                batch.prepare_for_extend()
            finally:
                coord._ACTIVE.reset(token)

        with mock.patch.object(coord.PrefillAllocationTransaction, "create", side_effect=lambda b: b.transaction):
            rejected = self.world.run(worker)
            self.assertTrue(all(isinstance(e, coord.PrefillPrepareDeferred) for e in rejected), rejected)
            self.assertEqual(evictions, [0] * 4)
            self.assertTrue(all(tx.rollback.call_count == 1 for tx in transactions))
            misses[0] = False
            self.world.rounds.clear()
            self.assertEqual(self.world.run(worker), [None] * 4)
            self.assertEqual(evictions, [1] * 4)
            self.assertTrue(all(tx.commit.call_count == 1 for tx in transactions))

    def test_qsa_state_reclaim_waits_for_rollback_and_a_common_shortfall(self):
        allocation = sys.modules["sglang.srt.mem_cache.allocation"]
        # Rank 0 could replace a checkpoint but rank 3 cannot. Once a
        # checkpoint is unlocked on rank 3, every peer can reclaim one.
        free = [0, 1, 1, 0]
        cached = [1, 1, 1, 0]
        trace: list[list[str]] = [[] for _ in free]

        def worker(rank):
            runtime = coord._runtime(self.Scheduler(rank, 65536))
            runtime.prefill_attempt = object()
            runtime.record_qsa_miss = mock.Mock()
            runtime.defer_prefill = mock.Mock()
            batch = self.Batch([Req("prefill")], "EXTEND")
            slots = NS(slots_fit=lambda n: free[rank] >= n, schedulable_available_size=lambda: free[rank])
            state = NS(slots=slots, pending_request_slots=lambda table, req: 1, ckpt_pool=None)
            batch.token_to_kv_pool_allocator = NS(_pipeline_index=object(), state=state)
            batch.req_to_token_pool = NS(holds_state_slots=True, available_size=lambda: 1)
            held = False

            def acquire(reqs):
                nonlocal held
                if not free[rank]:
                    raise self.slot_error()
                held = True
                free[rank] -= 1
                return [1]

            def rollback():
                free[rank] += int(held)
                trace[rank].append("rollback")

            def evict(params):
                self.assertEqual(params.mamba_num, 1)
                self.assertGreater(cached[rank], 0)
                cached[rank] -= 1
                free[rank] += 1
                trace[rank].append("reclaim")
                return NS(mamba_num_evicted=1)

            cache = batch.tree_cache = NS(
                supports_mamba=lambda: True, request_mamba_only=False,
                mamba_evictable_size=lambda: cached[rank], evict=evict,
                evict_for_alloc=lambda demand: cached[rank] and evict(NS(mamba_num=demand.state_slots - free[rank])),
            )
            storage = NS(acquire=acquire, requests=batch.req_to_token_pool)

            def allocate(batch):
                allocation.alloc_req_slots(storage, state, batch.reqs, cache)
                trace[rank].append("KV")

            batch.allocate = allocate
            batch.transaction = mock.MagicMock(qsa_held=[], rollback=rollback)
            token = coord._ACTIVE.set(runtime)
            try:
                batch.prepare_for_extend()
            finally:
                coord._ACTIVE.reset(token)

        with mock.patch.object(coord.PrefillAllocationTransaction, "create", side_effect=lambda b: b.transaction):
            rejected = self.world.run(worker)
            self.assertTrue(all(isinstance(e, coord.PrefillPrepareDeferred) for e in rejected), rejected)
            self.assertEqual(cached, [1, 1, 1, 0])
            self.assertEqual(free, [0, 1, 1, 0])
            cached[3] = 1
            self.world.rounds.clear()
            retry = self.world.run(worker)
            self.assertTrue(all(isinstance(e, coord.PrefillPrepareDeferred) for e in retry), retry)
            self.assertEqual(trace, [["rollback", "rollback", "reclaim"]] * 4)
            self.world.rounds.clear()
            self.assertEqual(self.world.run(worker), [None] * 4)
            self.assertEqual(cached, [0] * 4)
            self.assertEqual(free, [0, 1, 1, 0])

    def test_qsa_checkpoint_consensus_before_result_callbacks(self):
        checkpoints = importlib.import_module(package.__name__ + ".qsa_checkpoints")
        class Kind(Enum):
            MAMBA = auto()

        kind = Kind.MAMBA

        class Mamba:
            quantizes_checkpoints = True

            def __init__(self, storage):
                self.storage = storage
                self.cache = NS(components={kind: self}, disable=False, mamba_evictable_size=lambda: 0,
                                token_to_kv_pool_allocator=NS(_pipeline_index=object()))

            def _state(self):
                return self.storage, "mamba"

            def checkpoint_takes_state_slot(self, req):
                return True

            def _try_alloc_mamba_slot(self, req=None):
                raise AssertionError("rank-local eviction")

            def _alloc_int8_ckpt_slot(self):
                raise AssertionError("rank-local checkpoint eviction")

            def prepare_for_caching_req(self, req, insert_params, token_ids_len, is_finished):
                if not is_finished and self._try_alloc_mamba_slot(req) is None:
                    return 0
                if self.quantizes_checkpoints:
                    insert_params.value = self._alloc_int8_ckpt_slot()
                return token_ids_len

        checkpoints.patch_checkpoint_component(Mamba)
        for quantized, miss, recycle in (
            (False, True, False), (False, False, False), (True, True, False),
            (True, False, False), (True, True, True),
        ):
            self.world.rounds.clear()

            def worker(rank):
                def vote(name, offers, *, error):
                    self.assertIsNone(error)
                    out: list[Any] = []
                    self.world.gather(out, offers)
                    return out

                storage = mock.Mock()
                storage.take_state_slots.return_value = None if miss and rank == 3 and not quantized else rank + 10
                storage.take_checkpoint_slot.return_value = None if miss and rank == 3 else rank + 20
                component = Mamba(storage)
                component.quantizes_checkpoints = quantized
                component.cache.mamba_evictable_size = lambda: int(recycle)
                if recycle and rank == 3:
                    storage.take_checkpoint_slot.side_effect = [None, rank + 20]
                component.cache.evict = mock.Mock()
                req = Req("checkpoint", tokens=4, host=0)
                batch = NS(reqs=[req], tree_cache=component.cache, forward_mode=NS(is_extend=lambda: True))
                checkpoints.reserve_checkpoints(batch, vote)
                params = NS(mamba_checkpoint_deferred=False)
                size = component.prepare_for_caching_req(req, params, 4, False)
                skipped = miss and not recycle
                self.assertEqual(size, 0 if skipped else 4)
                self.assertEqual(params.mamba_checkpoint_deferred, skipped)
                self.assertIsNone(getattr(req, "_kvcached_checkpoint", None))
                self.assertEqual(storage.free_state_slots.call_count, int(skipped and (rank != 3 or quantized)))
                self.assertEqual(storage.free_checkpoints.call_count, int(skipped and rank != 3 and quantized))
                self.assertEqual(component.cache.evict.call_count, int(recycle))
                if recycle:
                    self.assertEqual(component.cache.evict.call_args.args[0].mamba_num, 1)
                if not skipped and quantized:
                    self.assertEqual(params.value, rank + 20)

            with mock.patch.dict(sys.modules, {"sglang.srt.mem_cache.base_prefix_cache": NS(EvictParams=NS)}):
                self.assertEqual(self.world.run(worker), [None] * 4)

        class Session:
            publishes = False

            def checkpoints_into_tree(self, req):
                return self.publishes

            def try_cache_finished_req(self, req):
                self.retained = req
                return True

        storage = mock.Mock()
        component = Mamba(storage)
        session = Session()
        component.cache.session = session
        req = Req("session", tokens=4, host=0)
        batch = NS(reqs=[req], tree_cache=component.cache, forward_mode=NS(is_extend=lambda: True))
        checkpoints.reserve_checkpoints(batch, lambda name, offer, **kw: [offer])
        storage.take_state_slots.assert_not_called()
        session.publishes = True
        checkpoints.reserve_checkpoints(batch, lambda name, offer, **kw: [offer])
        self.assertTrue(session.try_cache_finished_req(req))
        self.assertIs(session.retained, req)
        self.assertIsNone(getattr(req, "_kvcached_checkpoint", None))
        storage.free_state_slots.assert_called_once()
        storage.free_checkpoints.assert_called_once()

        # A level-2 non-branching middle chunk cannot finish the request.
        # Even a full, evictable INT8 pool must keep its existing prefixes.
        storage.reset_mock()
        setattr(component, "checkpoint_takes_state_slot", mock.Mock(return_value=False))
        setattr(component, "_defers_checkpoint", mock.Mock(return_value=True))
        component.cache.enable_mamba_extra_buffer = True
        component.cache.evict = mock.Mock()
        storage.take_checkpoint_slot.return_value = None
        component.cache.mamba_evictable_size = lambda: 3
        batch.chunked_req = req
        setattr(req, "extend_end", 4)
        req.kv.mamba_last_track_seqlen = 4

        def single_rank(name, offer, *, error):
            self.assertIsNone(error)
            return [offer]

        checkpoints.reserve_checkpoints(batch, single_rank)
        storage.take_checkpoint_slot.assert_not_called()
        component.cache.evict.assert_not_called()

    def test_one_rank_extend_allocation_failure_stops_all_forward(self):
        schedulers, results = self.execute(
            [65536] * 4,
            configure=lambda rank, s, b: setattr(s, "prefill_prepare_error", rank == 3),
        )
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("prefill allocation failure" in str(r) for r in results)))
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_one_rank_decode_allocation_failure_stops_all_forward(self):
        schedulers, results = self.execute(
            [8192] * 4, configure=lambda rank, s, b: setattr(s, "decode_prepare_error", rank == 0)
        )
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("decode allocation failure" in str(r) for r in results)))
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_one_rank_decode_checker_error_is_propagated(self):
        schedulers, results = self.execute(
            [8192] * 4, configure=lambda rank, s, b: setattr(b, "check_error", rank == 2)
        )
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("decode capacity failure" in str(r) for r in results)))
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_mutation_after_selection_is_blocked_at_forward(self):

        def mutate(rank, batch):
            if rank == 3:
                batch.forward_mode = mode("DECODE")

        schedulers, results = self.execute([65536] * 4, before_forward=mutate)
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("stage=forward" in str(r) for r in results)))
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_native_defer_path_still_checks_actual_batch(self):
        schedulers, results = self.execute([8192] * 4, bypass=[True] * 4)
        self.assertEqual([b.forward_mode.name for b in results], ["DECODE"] * 4)

    def test_preview_error_is_propagated_to_every_rank(self):
        original = coord.preview.side_effect

        def preview(s, b, **kwargs):
            if s.tp_group.rank_in_group == 2:
                raise ValueError("simulated local preview error")
            return original(s, b)

        coord.preview.side_effect = preview
        schedulers, results = self.execute([65536] * 4)
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("simulated local preview error" in str(r) for r in results)))

    def test_leader_decision_error_is_propagated_to_every_rank(self):
        with mock.patch.object(coord, "common_plan", side_effect=ValueError("invalid leader plan")):
            schedulers, results = self.execute([65536] * 4)
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("invalid leader plan" in str(r) for r in results)))
        self.assertEqual([s.forwards for s in schedulers], [0] * 4)

    def test_slot_transport_failure_stops_before_the_next_collective(self):
        calls: list[list[str]] = [[] for _ in range(4)]

        def gather(output, value, group=None):
            calls[self.world.local.rank].append(value["stage"])
            if value["stage"] == "slots":
                raise OSError("TP peer disconnected")
            self.world.gather(output, value, group)

        with mock.patch.object(sys.modules["torch.distributed"], "all_gather_object", gather):
            _, results = self.execute([65536] * 4)
        for events, error in zip(calls, results):
            self.assertIsInstance(error, coord.RankConsensusError)
            self.assertIsInstance(error.__cause__, OSError)
            self.assertEqual(events[-1], "slots")

    def test_slot_capacity_uses_minimum_and_is_frozen_for_native_pass(self):
        schedulers = [self.Scheduler(r, 65536) for r in range(4)]
        for s, available in zip(schedulers, [3, 2, 1, 3]):
            s.available_slots = available
        original = coord.preview.side_effect
        observed = []

        def preview(s, b, *, slots, **kwargs):
            observed.append((slots, s.get_num_allocatable_reqs(1)))
            return original(s, b)

        coord.preview.side_effect = preview

        def worker(rank):
            s = schedulers[rank]
            b = self.Batch([Req("d", tokens=100, host=0)])
            result = s.get_next_batch_to_run(b, None)
            return result.batch_to_run

        results = self.world.run(worker)
        self.assertTrue(all((not isinstance(r, Exception) for r in results)), results)
        self.assertEqual(sorted(observed), [(1, 1), (1, 2), (1, 3), (1, 3)])
        self.assertEqual([s.native_slots_seen for s in schedulers], [1] * 4)

    def test_singleton_preserves_native_path_without_preview(self):
        s = self.Scheduler(0, 65536)
        s.tp_group.world_size = 1
        s.ps.tp_size = 1
        s.tp_cpu_group = None
        result = s.get_next_batch_to_run(self.Batch([]), None)
        self.assertEqual(result.batch_to_run.forward_mode.name, "EXTEND")
        coord.preview.assert_not_called()

    def test_unsupported_topology_fails_on_every_rank(self):

        def worker(rank):
            s = self.Scheduler(rank, 65536)
            s.enable_dp_attention = rank == 3
            return s.get_next_batch_to_run(self.Batch([]), None)

        results = self.world.run(worker)
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("attention-DP" in str(r) for r in results)))


class SplitPlannerTests(CoordinationFixture):
    separate_budget = split_planner = True

    def test_planner_receives_running_requests_and_bootstrap_queue_once(self):
        class Queue(list):
            def reorder(self, items):
                self[:] = items

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue(scheduler.waiting_queue)
            scheduler.schedule_planner = scheduler.policy
            scheduler.disagg_prefill_bootstrap_queue = NS(queue=[rank])
            scheduler.processed_tokens_counter = 17
            scheduler.running_reqs = batch.reqs

        schedulers, _ = self.execute([65536] * 4, configure=configure)
        for rank, scheduler in enumerate(schedulers):
            self.assertEqual(scheduler.schedule_planner.calls, 1)
            self.assertEqual(scheduler.schedule_planner.polls, 1)
            self.assertEqual(scheduler.health_checks, 1)
            running, kwargs = scheduler.schedule_planner.ranking
            self.assertIs(running, scheduler.running_reqs)
            self.assertEqual(kwargs, {"processed_tokens": 17, "bootstrap_queue": [rank]})

    def test_chunk_defers_decode_and_credits_native_window(self):
        req: Any = Req("0", tokens=4096, host=0)
        req.prefix_len, req.extend_end, req.window_host_hit_lengths = 0, 4096, {}
        admission = NS(prefix_len=0, extend_len=512, max_new_tokens=200, branch_cut=True,
                       is_chunked=True, replay_len=0, chunk_limit=512)
        update = mock.Mock()
        adder = NS(memory_budget=NS(state_slots_fit=lambda n: True, total_offset=0, current_offset=0),
                   is_hybrid_swa=False, can_run_list=[], _lock_node=nullcontext, ceil_paged_tokens=int,
                   _prefill_charge=lambda r: (4096, 0), _request_rows_for_req=lambda r: 1,
                   _select_prefill_admission=lambda r, **kw: admission,
                   _credited_window_tokens=lambda r, start: 128, _admitted_decode_tokens=lambda r: 32,
                   _update_prefill_budget=update)
        with ExitStack() as pins:
            self.assertTrue(plans._preview_budget(adder, req, pins, None, False, 200))
        self.assertEqual(update.call_args.args[2], 0)
        self.assertEqual(update.call_args.kwargs["deferred_max_new_tokens"], 32)
        self.assertEqual(update.call_args.kwargs["credited_window_tokens"], 128)
        self.assertTrue(update.call_args.kwargs["commit_unfinished"])

    def test_chunk_forwards_native_alignment(self):
        adder = self.Adder(4096)
        adder.add_chunked_req(Req("chunk"), 128)
        self.assertEqual(adder.alignment, 128)


class SeparateBudgetTests(CoordinationFixture):
    separate_budget = True

    def test_qsa_admission_defers_native_checkpoint_eviction(self):
        def worker(rank):
            scheduler = self.Scheduler(rank, 8192)
            scheduler.token_to_kv_pool_allocator = NS(_pipeline_index=object())
            adder = self.Adder(8192)
            prepare = mock.Mock(return_value=True)
            adder.memory_budget = NS(state_slots_fit=lambda count: True, prepare_state_slots=prepare)
            token = coord._ACTIVE.set(coord.RankCoordinator(scheduler))
            try:
                adder.add_one_req(Req("qsa"))
            finally:
                coord._ACTIVE.reset(token)
            self.assertIs(adder.memory_budget.prepare_state_slots, prepare)
            return prepare.call_count, len(adder.accepted)

        self.assertEqual(self.world.run(worker), [(0, 1)] * 4)

    def test_only_initial_state_slot_check_votes_before_asymmetric_budget_verdict(self):
        def worker(rank):
            adder = self.Adder(0 if rank == 2 else 8192)
            fit = mock.Mock(side_effect=lambda slots: slots <= 1 or rank != 0)
            adder.memory_budget = NS(state_slots_fit=fit)
            token = coord._ACTIVE.set(coord.RankCoordinator(self.Scheduler(rank, 8192)))
            try:
                rejected = adder.add_one_req(Req("first"))
                fit.side_effect = lambda slots: True
                admitted = adder.add_one_req(Req("second"))
                self.assertIs(adder.memory_budget.state_slots_fit, fit)
                return rejected, admitted, [r.rid for r in adder.accepted]
            finally:
                coord._ACTIVE.reset(token)

        self.assertEqual(self.world.run(worker), [(self.Result.NO_TOKEN, self.Result.NO_TOKEN, ["second"])] * 4)

    def test_post_commit_verdict_is_common_even_when_local_checks_short_circuit(self):
        def worker(rank):
            adder = self.Adder(0 if rank == 2 else 8192)
            runtime = coord.RankCoordinator(self.Scheduler(rank, 8192))
            token = coord._ACTIVE.set(runtime)
            try:
                first = adder.budget_state()
                adder.available = -1 if rank == 1 else 8192
                return first, adder.budget_state()
            finally:
                coord._ACTIVE.reset(token)

        self.assertEqual(self.world.run(worker), [(self.Result.NO_TOKEN, self.Result.OTHER)] * 4)
        self.assertIs(self.Adder(8192).budget_state(), self.Result.CONTINUE)

    def test_continuation_uses_common_positive_length_and_defers_stale_suffix(self):
        def worker(rank):
            scheduler = self.Scheduler(rank, 8192)
            req = Req("chunk", tokens=8192, host=0)
            available = 2048 if rank == 2 else 4096
            adder = self.Adder(available)
            adder.chunked_req_limit = None
            row = dict(plans.request_row(req, "P", start=0, tokens=available), continuation=True)
            suffix = {"rid": "next", "context": 0, "tokens": 512}
            runtime = coord.RankCoordinator(scheduler)
            runtime.prepare({"p": plans.plan("P", [row, suffix])})
            token = coord._ACTIVE.set(runtime)
            try:
                adder.add_chunked_req(req)
                return req.extend_range.length, len(runtime.prefill_plan["rows"])
            finally:
                coord._ACTIVE.reset(token)

        self.assertEqual(self.world.run(worker), [(2048, 1)] * 4)

    def test_continuation_requires_same_prefix_and_every_rank(self):
        row = {"rid": "chunk", "context": 0, "tokens": 4096, "continuation": True}
        plan = plans.plan("P", [row])
        for other in (dict(row, context=512), dict(row, rid="different"),
                      dict(row, continuation=False), dict(row, tokens=0)):
            peer = plans.plan("P", [other])
            self.assertIsNone(plans.common_plan([plan, peer], "P"))
        self.assertIsNone(plans.common_plan([plan, None], "P"))

    def test_queue_order_reused_by_native_pass(self):
        class Queue(list):
            def reorder(self, items):
                self[:] = items

        def configure(rank, scheduler, batch):
            scheduler.waiting_queue = Queue(scheduler.waiting_queue)

        schedulers, results = self.execute([65536] * 4, configure=configure)
        self.assertEqual([b.forward_mode.name for b in results], ["EXTEND"] * 4)
        self.assertEqual([s.policy.calls for s in schedulers], [1] * 4)

    def test_restore_indexed_waiters_and_chunk_after_prepare_miss(self):
        class Queue(list):
            def reorder(self, items):
                self[:] = items

        def move(requests, destination):
            for req in requests:
                self.assertIsNot(req.owner_list, destination)
                if req.owner_list is not None:
                    req.owner_list.remove(req)
                req.owner_list = destination
                destination.append(req)

        waiting, chunks, launched = Queue(), Queue(), Queue()
        first, second, chunk = [NS(rid=rid, last_node=rid, lock=None, extend_end=64)
                                for rid in ("first", "second", "chunk")]
        aborted = NS(rid="aborted", lock="old", extend_end=64)
        waiting.extend([aborted, first, second])
        chunks.append(chunk)
        aborted.owner_list = first.owner_list = second.owner_list = waiting
        chunk.owner_list = chunks
        cache = NS(unlock=mock.Mock())
        scheduler = NS(waiting_queue=waiting, chunked_reqs=chunks, chunked_req=chunk, tree_cache=cache)
        snapshot = coord.PrefillScheduleSnapshot(scheduler)
        # The 1.0 retirer detaches an unschedulable request before prepare.
        waiting.remove(aborted)
        aborted.owner_list = None
        aborted.lock, aborted.extend_end = None, 0
        move([first, chunk], launched)
        first.lock, first.extend_end = "admission", 32
        snapshot.record_admission(first)
        module = "sglang.srt.managers.scheduler_components.request_list"
        with mock.patch.dict(sys.modules, {module: NS(move=move)}):
            snapshot.rollback(NS(batch_is_full=True))
        self.assertIs(scheduler.waiting_queue, waiting)
        self.assertEqual(waiting, [first, second])
        self.assertIsNone(aborted.owner_list)
        self.assertEqual((aborted.lock, aborted.extend_end), (None, 0))
        self.assertEqual(chunks, [chunk])
        self.assertFalse(launched)
        self.assertEqual((first.lock, first.extend_end), (None, 64))
        cache.unlock.assert_called_once_with("admission")

    def test_preview_charges_pending_chunk_and_host_pages_on_private_budget(self):
        budget = NS(total_offset=0, current_offset=0, swa_offset=0, state_slots_fit=lambda n: True)
        req: Any = Req("0", tokens=4096, host=512)
        req.prefix_len, req.extend_end = 0, 4096
        req.window_host_hit_lengths = {"swa": 256}
        admission = NS(prefix_len=512, extend_len=1024, max_new_tokens=0,
                       is_chunked=True, replay_len=0, chunk_limit=1024)
        update = mock.Mock()
        adder = NS(memory_budget=budget, is_hybrid_swa=True, can_run_list=[],
                   _prefill_charge=lambda r: (4608, 0), _lock_node=nullcontext,
                   _request_rows_for_req=lambda r: 1, ceil_paged_tokens=int,
                   _select_prefill_admission=lambda r, **kwargs: admission,
                   _update_prefill_budget=update)
        with ExitStack() as pins:
            self.assertTrue(plans._preview_budget(adder, req, pins, None, False, 200))
        self.assertEqual(plans.request_row(req, "P"), {"rid": "0", "context": 512, "tokens": 1024})
        self.assertEqual((budget.total_offset, budget.current_offset, budget.swa_offset), (512, 512, 256))
        self.assertEqual(update.call_args.kwargs["unfinished_input_len"], 2560)
        self.assertEqual(update.call_args.kwargs["deferred_max_new_tokens"], 200)


class PurePlanTests(unittest.TestCase):
    def test_preview_passes_remaining_chunk_to_native_selector(self):
        waiting = Req("waiting", tokens=32, host=4)
        chunk = Req("chunk", tokens=8, host=0)
        scheduler = NS(
            waiting_queue=[waiting], chunked_req=chunk, tree_cache=NS(supports_mamba=lambda: False),
            token_to_kv_pool_allocator=NS(), tp_worker=NS(model_runner=NS(attn_backend=NS())),
            page_size=4, max_prefill_tokens=64, chunked_prefill_size=16, max_prefill_bs=8,
            max_running_requests=8, new_token_ratio_tracker=NS(current=1), truncation_align_size=None,
        )
        running = NS(reqs=[], batch_is_full=False, is_prefill_only=False)
        for pending in (False, True):
            with self.subTest(pending=pending):
                budget = NS(total_offset=0, current_offset=0, swa_offset=0)
                adder = mock.Mock(memory_budget=budget, page_size=4, per_req_token_overhead=4,
                                  chunked_req_waits=False, _prefill_charge=None,
                                  rem_total_tokens=1024, prefill_max_requests=None, can_run_list=[],
                                  is_hybrid_swa=False, exact_chunk_fill=True)
                del adder._request_slot_reserve_for_req
                del adder._credited_window_tokens
                adder.add_chunked_req.side_effect = lambda req: (
                    adder.can_run_list.append(req) or (req if pending else None)
                )
                adder._lock_node.return_value = ExitStack()
                adder._mamba_gap_budget_for_req.return_value = 0
                adder.ceil_paged_tokens.side_effect = int
                class Verdict(Enum):
                    CONTINUE = auto()
                    OTHER = auto()
                def select(req, *, has_chunked_req, **kwargs):
                    self.assertIs(has_chunked_req, pending)
                    return Verdict.OTHER if has_chunked_req else NS(prefix_len=4, extend_len=12, max_new_tokens=0)
                adder._select_prefill_admission.side_effect = select
                adder.budget_state.return_value = Verdict.CONTINUE
                with mock.patch.dict(sys.modules, {
                    "sglang.srt.managers.schedule_policy": NS(
                        CLIP_MAX_NEW_TOKENS=256, AddReqResult=Verdict, PrefillAdder=lambda *a, **k: adder),
                    "sglang.srt.runtime_context": NS(get_schedule=lambda: NS(prefill_max_requests=None)),
                }):
                    result = plans.preview(scheduler, running, slots=8)
                self.assertEqual([r["rid"] for r in result["p"]["rows"]],
                                 ["chunk"] if pending else ["chunk", "waiting"])
                self.assertEqual((budget.total_offset, budget.current_offset), (0, 0) if pending else (4, 4))
                self.assertEqual(waiting.extend_range.length, 32)

    def test_signature_does_not_read_cuda_tensors(self):

        class Tensor:
            device = NS(type="cuda")

            def tolist(self):
                raise AssertionError("must not synchronize with GPU")

        batch = NS(
            reqs=[Req("d", tokens=1, host=0)], forward_mode=mode("DECODE"), seq_lens_cpu=Tensor()
        )
        with self.assertRaisesRegex(ValueError, "must not materialize a GPU tensor"):
            plans.batch_signature(batch)

    def test_common_ordered_prefix_and_strict_decode(self):
        p = plans.plan(
            "P",
            [{"rid": "a", "context": 0, "tokens": 10}, {"rid": "b", "context": 0, "tokens": 20}],
        )
        q = copy.deepcopy(p)
        q["rows"][1]["tokens"] = 19
        self.assertEqual(len(plans.common_plan([p, q], "P")["rows"]), 1)
        self.assertIsNone(plans.common_plan([p, q], "D"))
        self.assertIsNone(plans.common_plan([p, None], "P"))

    def test_common_prefill_merges_host_materialization_state(self):
        host = plans.plan("P", [{"rid": "a", "context": 1024, "tokens": 256, "host_load": True}])
        device = plans.plan("P", [{"rid": "a", "context": 1024, "tokens": 256, "host_load": False}])
        self.assertEqual(
            plans.common_plan([host, device], "P"),
            plans.plan("P", [{"rid": "a", "context": 1024, "tokens": 256, "host_load": True}]),
        )

    def test_prefill_backoff_is_suppressed_by_running_decode(self):
        scheduler = NS(
            tp_group=NS(world_size=1, rank_in_group=0, ranks=[0]),
            tp_cpu_group=None,
            ps=NS(tp_size=1, pp_size=1),
        )
        runtime = coord.RankCoordinator(scheduler)
        runtime.prefill_backoff_until = float("inf")
        runtime.has_running_decode = True
        self.assertFalse(runtime.prefill_backoff_active())
        runtime.has_running_decode = False
        self.assertTrue(runtime.prefill_backoff_active())

    def test_disabled_registration_is_noop(self):
        with (
            mock.patch.dict(os.environ, {"ENABLE_KVCACHED": "0"}),
            self.assertNoLogs(coord.LOG, "INFO"),
            mock.patch.object(coord, "_PATCHED", False),
        ):
            self.assertFalse(coord.patch_rank_coordination(None))

    def test_library_defaults_to_disabled_without_importing_sglang(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(coord, "_PATCHED", False),
        ):
            self.assertFalse(coord.patch_rank_coordination(None))


SOURCE = Path(os.environ.get("SGLANG_SOURCE", "__sglang_source_unavailable__"))


def load_native_policy():
    """Execute the real source classes; stub imports, not admission control flow."""
    source = SOURCE / "python/sglang/srt/managers/schedule_policy.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes: list[ast.stmt] = [
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    ]
    nodes += [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name in {"AddReqResult", "_PrefillAdmission", "PrefillAdder"}
    ]
    ns = {
        "__name__": __name__,
        "dataclass": dataclass,
        "Enum": Enum,
        "auto": auto,
        "contextmanager": contextmanager,
        "is_swa_req_ring": lambda a: False,
        "_use_exact_chunk_fill": lambda: False,
        "_IS_HIP": False,
        "is_dsa_prefill_cp_in_seq_split": lambda: False,
        "is_prefill_context_parallel_enabled": lambda: False,
        "split_cached_prefix_by_tier": lambda **k: (k["prefix_len"], 0, 0),
        "CLIP_MAX_NEW_TOKENS": 4096,
        "InitLoadBackParams": NS,
        "torch": NS(cat=lambda arrays: sum(arrays, [])),
    }
    for name in (
        "SWATokenToKVPoolAllocator",
        "DeepSeekV4HiSparseTokenToKVPoolAllocator",
        "PureSWATokenToKVPoolAllocator",
        "UnifiedMambaTokenToKVPoolAllocator",
        "UnifiedMambaSWATokenToKVPoolAllocator",
    ):
        ns[name] = type(name, (), {})
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"
        ),
        ns,
    )
    return NS(**ns)


@unittest.skipUnless(SOURCE.is_dir(), "native SGLang source unavailable")
class NativePreviewTests(ContextTestCase):
    def setUp(self):
        super().setUp()
        self.native = load_native_policy()
        self.pins = 0

        def acquire(node):
            self.pins += 1

        def release(node):
            self.pins -= 1

        cache = NS(
            disable=False,
            supports_mamba=lambda: False,
            evictable_size=lambda: 0,
            inc_lock_ref=acquire,
            dec_lock_ref=release,
            is_tree_cache=lambda: False,
            init_load_back=mock.Mock(side_effect=AssertionError("preview must not load KV")),
        )
        self.available = 8192
        self.req = Req("8591b688c56745baafbc1f74d2723f49")
        self.scheduler = NS(
            waiting_queue=[self.req],
            chunked_req=None,
            tree_cache=cache,
            token_to_kv_pool_allocator=NS(available_size=lambda: self.available),
            page_size=256,
            chunked_prefill_size=32768,
            max_prefill_tokens=16384,
            max_prefill_bs=15,
            max_running_requests=15,
            truncation_align_size=None,
            new_token_ratio_tracker=NS(current=1.0),
            get_num_allocatable_reqs=lambda *a, **k: 15,
            tp_worker=NS(model_runner=NS(attn_backend=NS())),
        )
        self.running = NS(reqs=[], batch_is_full=False, is_prefill_only=False)
        self.context.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    "sglang.srt.managers.schedule_policy": self.native,
                    "sglang.srt.runtime_context": NS(
                        get_schedule=lambda: NS(prefill_max_requests=None)
                    ),
                },
            )
        )

    def test_native_gate_rejects_before_h2d(self):
        self.assertIsNone(plans.preview(self.scheduler, self.running)["p"])
        self.available = 65536
        p = plans.preview(self.scheduler, self.running)["p"]
        self.assertEqual(
            p["rows"][0], {"rid": self.req.rid, "context": 12288, "tokens": 4096, "host_load": True}
        )
        self.assertEqual(self.req.prefix_indices, [])
        self.assertEqual(self.req.extend_range.start, 0)
        self.assertEqual(self.pins, 0)
        self.scheduler.tree_cache.init_load_back.assert_not_called()

    def test_demand_and_final_preview_reuse_matches_without_mutating_snapshot(self):
        self.available = 65536
        touched = []

        def match(req, cache=None, cow_mamba=False):
            touched.append(req.rid)

        shared: dict[str, Any] = {}
        with mock.patch.object(Req, "init_next_round_input", match):
            first = plans.preview(self.scheduler, self.running, slots=1, match_cache=shared)
            second = plans.preview(self.scheduler, self.running, slots=0, match_cache=shared)
        self.assertEqual(touched, [self.req.rid])
        self.assertIsNotNone(first["p"])
        self.assertIsNone(second["p"])
        self.assertEqual(shared["requests"][self.req.rid].extend_range.start, 0)
        self.assertEqual(self.req.extend_range.start, 0)

    def test_matched_session_row_admits_with_zero_new_slots(self):
        self.available = 65536

        def restore(req, *args, **kwargs):
            req.kv.req_pool_idx = 8

        with mock.patch.object(Req, "init_next_round_input", restore):
            result = plans.preview(self.scheduler, self.running, slots=1, new_slots=0)
        self.assertEqual(result["p"]["rows"][0]["rid"], self.req.rid)
        self.assertIsNone(plans.request_slot(self.req))

    def test_fixed_match_traversal_is_bounded_by_common_running_limit(self):
        self.scheduler.max_running_requests = 2
        self.scheduler.waiting_queue = [Req(str(i)) for i in range(5)]
        self.running.reqs = [Req("running", host=0)]
        touched = []
        with mock.patch.object(
            Req, "init_next_round_input", lambda req, *a, **k: touched.append(req.rid)
        ):
            matches = plans.match_preview_requests(self.scheduler, self.running)
        self.assertEqual(touched, ["0"])
        self.assertEqual(list(matches), ["0"])


@unittest.skipUnless(SOURCE.is_dir(), "native SGLang source unavailable")
class NativeAdmissionTests(ContextTestCase):
    """Four ranks run actual native gate/select/H2D/commit/budget control flow."""

    def setUp(self):
        super().setUp()
        self.native = load_native_policy()
        self.world = getattr(self, "world", None) or ThreadWorld(4)
        torch: Any = types.ModuleType("torch")
        dist: Any = types.ModuleType("torch.distributed")
        torch.distributed = dist
        dist.all_gather_object = self.world.gather

        def noop(*args, **kwargs):
            return None

        scheduler = type(
            "Scheduler",
            (),
            {
                name: noop
                for name in (
                    "get_next_batch_to_run",
                    "get_new_batch_prefill",
                    "get_num_allocatable_reqs",
                    "run_batch",
                )
            },
        )
        batch = type(
            "Batch",
            (),
            {
                name: noop
                for name in ("check_decode_mem", "prepare_for_extend", "prepare_for_decode")
            },
        )
        self.native.SchedulePolicy = type("Policy", (), {"calc_priority": noop})
        grammar = type("Grammar", (), {"get_ready_grammar_requests": noop})
        modules = {
            "sglang.srt.managers.schedule_policy": self.native,
            "sglang.srt.managers.scheduler": NS(Scheduler=scheduler),
            "sglang.srt.managers.schedule_batch": NS(ScheduleBatch=batch),
            "sglang.srt.constrained.grammar_manager": NS(GrammarManager=grammar),
            "sglang.srt.mem_cache.base_prefix_cache": NS(InitLoadBackParams=NS),
        }
        if isinstance(self.world, ThreadWorld):
            torch.cat = lambda arrays: sum(arrays, [])
            modules.update({"torch": torch, "torch.distributed": dist})
        self.context.enter_context(mock.patch.dict(sys.modules, modules))
        self.context.enter_context(
            mock.patch.dict(
                os.environ, {"ENABLE_KVCACHED": "1"}
            )
        )
        self.context.enter_context(mock.patch.object(coord, "_PATCHED", False))
        coord.patch_rank_coordination(sys.modules["sglang.srt.managers.scheduler"])
        self.native.PrefillAdder._account_prefill_cache_admission = noop

    def execute(
        self,
        capacities,
        *,
        after_pin=None,
        loads=None,
        host=0,
        count=1,
        chunk=False,
        after_commit=None,
        swa=None,
        budget_error=None,
        device_resident=None,
    ):
        self.adders, self.loads, self.forwards = ([], [0] * 4, [0] * 4)
        for rank in range(4):
            state = NS(available=capacities[rank], pins=0)

            def available(rank=rank, state=state):
                if budget_error == rank:
                    raise RuntimeError("simulated live budget failure")
                return state.available

            def acquire(node, state=state, rank=rank):
                state.pins += 1
                if after_pin is not None:
                    state.available = after_pin[rank]
                return NS(to_dec_params=lambda: None)

            def release(node, state=state):
                state.pins -= 1

            def load(params, rank=rank):
                self.loads[rank] += 1
                n = host if loads is None else loads[rank]
                return None if n is None else ([0] * n, params.best_match_node)

            cache = NS(
                disable=False,
                supports_mamba=lambda: False,
                evictable_size=lambda: 0,
                full_evictable_size=lambda: 0,
                swa_evictable_size=lambda: 0,
                sliding_window_size=4096,
                inc_lock_ref=acquire,
                dec_lock_ref=release,
                is_tree_cache=lambda: False,
                init_load_back=load,
            )
            if swa is None:
                allocator = NS(available_size=available)
            else:
                allocator = self.native.SWATokenToKVPoolAllocator()
                allocator.full_available_size = available
                allocator.swa_available_size = lambda rank=rank: swa[rank]
                allocator.size_swa = 1000000
            adder = self.native.PrefillAdder(256, cache, allocator, NS(reqs=[]), 1.0, 16384, 32768)
            if after_commit is not None:
                commit = adder._update_prefill_budget

                def account(*args, state=state, rank=rank, commit=commit, **kwargs):
                    commit(*args, **kwargs)
                    state.available = after_commit[rank]

                adder._update_prefill_budget = account
            self.adders.append(adder)

        def worker(rank):
            runtime = coord.RankCoordinator(
                NS(
                    tp_group=NS(world_size=4, rank_in_group=rank, ranks=list(range(4))),
                    tp_cpu_group="instance",
                    ps=NS(tp_size=4, pp_size=1),
                )
            )
            token = coord._ACTIVE.set(runtime)
            try:
                adder = self.adders[rank]
                verdicts = []
                for i in range(count):
                    req = Req(str(i), tokens=16384 if host else 1024, host=host)
                    if device_resident is not None and device_resident[rank]:
                        req.prefix_indices = [0] * host
                        req.host_hit_length = 0
                    if chunk:
                        result = adder.add_chunked_req(req)
                        verdicts.append(result is not None)
                    else:
                        result = adder.add_one_req(
                            req, has_chunked_req=False, truncation_align_size=None
                        )
                        verdicts.append(result.name)
                        if result != self.native.AddReqResult.CONTINUE:
                            break
                runtime.agree("test_complete", verdicts)
                self.forwards[rank] += bool(adder.can_run_list)
                return verdicts
            except coord.RankConsensusError:
                raise
            except Exception as exc:
                runtime.exchange("test_complete", None, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                coord._ACTIVE.reset(token)

        return self.world.run(worker)

    def assert_no_admission(self, results, verdict):
        self.assertEqual(results, [[verdict]] * 4)
        self.assertEqual(self.loads, [0] * 4)
        self.assertEqual([len(a.can_run_list) for a in self.adders], [0] * 4)
        self.assertEqual(self.forwards, [0] * 4)

    def test_real_outer_gate_uses_minimum_before_any_host_load(self):
        results = self.execute([8192, 8192, 8192, 65536], host=12288)
        self.assert_no_admission(results, "NO_TOKEN")

    def test_capacity_drops_after_outer_gate_before_select(self):
        results = self.execute([65536] * 4, after_pin=[65536, 65536, 0, 65536], host=12288)
        self.assert_no_admission(results, "NO_TOKEN")

    def test_swa_rejection_inside_select_is_unanimous(self):
        results = self.execute([65536] * 4, swa=[10000, 10000, 10000, 0], host=12288)
        self.assert_no_admission(results, "NO_TOKEN")

    def test_native_success_loads_and_commits_same_shape(self):
        results = self.execute([65536] * 4, host=12288)
        self.assertEqual(results, [["CONTINUE"]] * 4)
        self.assertEqual(self.loads, [1] * 4)
        self.assertEqual([a.can_run_list[0].extend_range.length for a in self.adders], [4096] * 4)
        self.assertEqual(self.forwards, [1] * 4)

    def test_host_load_none_on_one_rank_defers_prefill_without_commit(self):
        results = self.execute([65536] * 4, host=12288, loads=[12288, 12288, 12288, None])
        self.assertEqual(results, [["OTHER"]] * 4)
        self.assertEqual(self.loads, [1] * 4)
        self.assertEqual([len(a.can_run_list) for a in self.adders], [0] * 4)
        self.assertEqual(self.forwards, [0] * 4)

    def test_host_load_zero_on_one_rank_defers_without_recompute(self):
        results = self.execute([65536] * 4, host=12288, loads=[12288, 12288, 0, 12288])
        self.assertEqual(results, [["OTHER"]] * 4)
        self.assertEqual([len(a.can_run_list) for a in self.adders], [0] * 4)
        self.assertEqual(self.forwards, [0] * 4)

    def test_host_load_shape_difference_defers_before_any_commit(self):
        results = self.execute([65536] * 4, host=12288, loads=[12288, 12288, 12288, 55553])
        self.assertEqual(results, [["OTHER"]] * 4)
        self.assertEqual([len(a.can_run_list) for a in self.adders], [0] * 4)
        self.assertEqual(self.forwards, [0] * 4)

    def test_deferred_cache_tier_difference_waits_for_last_rank(self):
        results = self.execute(
            [65536] * 4,
            host=12288,
            loads=[None, None, None, 12288],
            device_resident=[True, True, True, False],
        )
        self.assertEqual(results, [["CONTINUE"]] * 4)
        self.assertEqual(self.loads, [0, 0, 0, 1])
        self.assertEqual([len(a.can_run_list) for a in self.adders], [1] * 4)
        self.assertEqual([a.can_run_list[0].extend_range.length for a in self.adders], [4096] * 4)

    def test_deferred_cache_tier_difference_keeps_running_decode_on_retry_failure(self):
        results = self.execute(
            [65536] * 4,
            host=12288,
            loads=[None, None, None, None],
            device_resident=[True, True, True, False],
        )
        self.assertEqual(results, [["OTHER"]] * 4)
        self.assertEqual(self.loads, [0, 0, 0, 1])
        self.assertEqual([len(a.can_run_list) for a in self.adders], [0] * 4)

    def test_budget_state_stops_all_after_same_first_candidate(self):
        results = self.execute([65536] * 4, count=2, after_commit=[65536, 65536, 0, 65536])
        self.assertEqual(results, [["NO_TOKEN"]] * 4)
        self.assertEqual([len(a.can_run_list) for a in self.adders], [1] * 4)

    def test_multiple_candidates_keep_order(self):
        results = self.execute([65536] * 4, count=3)
        self.assertEqual(results, [["CONTINUE"] * 3] * 4)
        self.assertEqual(
            [[r.rid for r in a.can_run_list] for a in self.adders], [["0", "1", "2"]] * 4
        )

    def test_chunk_continuation_uses_common_live_token_budget(self):
        results = self.execute([65536, 65536, 512, 65536], chunk=True)
        self.assertEqual(results, [[True]] * 4)
        self.assertEqual([a.can_run_list[0].extend_range.length for a in self.adders], [512] * 4)

    def test_property_error_is_propagated_to_all_ranks(self):
        results = self.execute([65536] * 4, budget_error=3)
        self.assertTrue(all((isinstance(r, coord.RankConsensusError) for r in results)), results)
        self.assertTrue(all(("live budget failure" in str(r) for r in results)))
        self.assertEqual(self.forwards, [0] * 4)


if __name__ == "__main__":
    unittest.main()
