# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for physical request-state admission and native row ownership."""

import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest
from test_sglang_dsv4_native_backing import Manager, SWABacking


def load_request_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "kvcached.integration.sglang.dsv4_backing",
                        SimpleNamespace(SWABacking=SWABacking))
    path = Path(__file__).parents[1] / "kvcached/integration/sglang/dsv4_request_state.py"
    spec = importlib.util.spec_from_file_location("request_state_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def request_module(monkeypatch):
    return load_request_module(monkeypatch)


class NativeRows:
    """The public 0.5.20 row API, including ordered tail allocation."""

    _on_alloc_rows: Any = None

    def __init__(self, size=8):
        self.size = size
        self.free_slots = list(range(1, size + 1))
        self.generation = [0] * (size + 1)
        self.freed = []

    def available_size(self):
        return len(self.free_slots)

    def alloc_rows(self, n):
        if n > len(self.free_slots):
            return None
        if not n:
            return []
        selected = self.free_slots[-n:]
        del self.free_slots[-n:]
        for row in selected:
            self.generation[row] += 1
        if self._on_alloc_rows:
            self._on_alloc_rows(selected)
        return selected

    def free_rows(self, rows):
        self.freed.append(list(rows))
        self.free_slots.extend(rows)

    def clear(self):
        self.free_slots = list(range(1, self.size + 1))
        self.generation = [0] * (self.size + 1)


def bind(module, *, banks=1, second=True):
    pool = NativeRows()
    groups = []
    for _ in range(2 if second else 1):
        backing = SWABacking(Manager(30), native_pages=32, native_page_bytes=2,
                             physical_page_bytes=8)
        groups.append(dict(backing=backing, bank_stride=10 if banks > 1 else 0,
                           bank_count=banks))
    owner = module.RequestStateBacking(pool, groups)
    owner.bind()
    return pool, owner, [g["backing"] for g in groups]


def test_admission_preserves_native_order_and_prevents_late_capacity_miss(request_module):
    pool, owner, backings = bind(request_module)
    before = list(pool.free_slots)
    assert owner.reserve(owner.admission_rows) == 1
    assert pool.free_slots == before and owner.standby == {8}
    assert pool.generation[8] == 1
    for backing in backings:
        backing.manager.budget = len(backing.manager.live)
    assert pool.alloc_rows(1) == [8]
    assert pool.generation[8] == 2
    assert owner.active == {8} and not owner.standby
    assert pool.alloc_rows(0) == []
    pool.free_rows([8])
    assert pool.free_slots == before and owner.standby == {8}
    assert owner.reserve(owner.admission_rows) == 1


@pytest.mark.parametrize("banks", [1, 3])
def test_multi_pool_and_bank_miss_rolls_back_without_consuming_rows(request_module, banks):
    pool, owner, backings = bind(request_module, banks=banks)
    backings[-1].manager.budget = 0
    before = list(pool.free_slots)
    assert owner.reserve(owner.admission_rows) == 0
    assert pool.free_slots == before and not owner.active and not owner.standby
    assert all(not b.live and not b.refs and not b.manager.live for b in backings)
    backings[-1].manager.budget = 30
    assert owner.reserve(owner.admission_rows) == 1
    assert backings[0].live == ({8, 18, 28} if banks == 3 else {8})


def test_free_vector_keeps_native_tail_and_reclaims_surplus(request_module):
    pool, owner, backings = bind(request_module)
    owner.admission_rows = 4
    assert owner.reserve(owner.admission_rows) == 4
    rows = pool.alloc_rows(4)
    assert rows == [5, 6, 7, 8]
    owner.admission_rows = 1
    pool.free_rows([8, 6, 5, 7])
    assert pool.free_slots == [1, 2, 3, 4, 8, 6, 5, 7]
    assert owner.standby == {7} and not owner.active
    assert all(b.live == {7} for b in backings)
    assert pool.alloc_rows(1) == [7]
    assert owner.active == {7}
    pool.clear()
    assert pool.free_slots == list(range(1, 9))
    assert not owner.active and not owner.standby
    assert all(not b.live and not b.refs for b in backings)


def test_failed_larger_admission_preserves_existing_standby(request_module):
    pool, owner, backings = bind(request_module)
    assert owner.reserve(owner.admission_rows) == 1
    for b in backings:
        b.manager.budget = len(b.manager.live)
    owner.admission_rows = 5
    assert owner.reserve(owner.admission_rows) == 1
    assert owner.standby == {8} and all(b.live == {8} for b in backings)
    owner.admission_rows = 1
    assert owner.reserve(owner.admission_rows) == 1
    assert pool.alloc_rows(1) == [8]


def test_direct_unadmitted_allocation_miss_restores_native_rows(request_module):
    pool, owner, backings = bind(request_module)
    backings[-1].manager.budget = 0
    assert pool.alloc_rows(2) is None
    assert pool.free_slots == list(range(1, 9))
    assert not owner.active and all(not b.live for b in backings)


def test_backend_exception_poisoning_preserves_native_rollback(request_module):
    pool, owner, backings = bind(request_module)
    backings[-1].manager.fault = RuntimeError("map failure")
    with pytest.raises(RuntimeError, match="map failure"):
        owner.reserve(owner.admission_rows)
    assert pool.free_slots == list(range(1, 9))
    assert not backings[0].live and owner.failed
    with pytest.raises(RuntimeError, match="after a backend failure"):
        pool.alloc_rows(1)


def test_preflight_skips_row_callback_registered_after_binding(request_module):
    # SGLang 1.0.0 registers its reset hook after building every target pool.
    pool, owner, _ = bind(request_module)
    calls: list[Any] = []
    pool._on_alloc_rows = calls.append
    assert owner.reserve(owner.admission_rows) == 1
    assert not calls and pool.free_slots == list(range(1, 9))
    assert pool._on_alloc_rows == calls.append
    rows = pool.alloc_rows(1)
    assert calls == [rows]


def test_preflight_restores_row_callback_on_error(request_module, monkeypatch):
    pool, owner, _ = bind(request_module)
    calls: list[Any] = []
    hook = pool._on_alloc_rows = calls.append

    def fail_preview(count):
        assert pool._on_alloc_rows is None
        raise RuntimeError("row preview failed")

    with monkeypatch.context() as patch:
        patch.setattr(owner, "_alloc_rows", fail_preview)
        with pytest.raises(RuntimeError, match="row preview failed"):
            owner.reserve(1)

    assert pool._on_alloc_rows is hook
    assert not calls
    rows = pool.alloc_rows(1)
    assert calls == [rows]


def single_rank_scheduler(module, pool, queue, *, pending=0, accept=lambda req: True):
    class Scheduler:
        req_to_token_pool = pool
        ps = SimpleNamespace(tp_size=1)
        running_batch = object()
        waiting_queue = queue
        chunked_req = None
        beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: pending)

        def get_num_allocatable_reqs(self, running_bs, beam_width=None, running_batch=None):
            available = max(0, self.req_to_token_pool.available_size() - pending)
            return min(8 - running_bs, available // (beam_width or 1))

        def _get_new_batch_prefill_raw(self, running, running_batch):
            adder = SimpleNamespace(can_run_list=[])
            for req in self.waiting_queue:
                width = getattr(req.beam_group, "beam_width", None)
                if len(adder.can_run_list) >= self.get_num_allocatable_reqs(running, width, running_batch):
                    break

                def admit():
                    if accept(req):
                        adder.can_run_list.append(req)
                        return True
                    return False

                if not module.admit_candidate(adder, req, admit, False):
                    break
            return adder.can_run_list

    assert module.install_request_admission(Scheduler)
    assert module.install_request_admission(Scheduler)
    return Scheduler()


def requests(count, width=1):
    beam = SimpleNamespace(beam_width=width) if width > 1 else None
    return [SimpleNamespace(rid=str(i), beam_group=beam, req_pool_idx=None) for i in range(count)]


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("style", ["held", "admitted", "positional"])
def test_prefill_forwards_row_budget_without_double_counting(request_module, monkeypatch, managed, style):
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(
        get_parallel=lambda: SimpleNamespace(tp_size=1, pp_size=1)))
    pool = NativeRows()
    if managed:
        pool, owner, _ = bind(request_module)
        owner.reserve(1)
    held, = pool.alloc_rows(1)
    chunk = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=held))
    admitted = [chunk]

    class Scheduler:
        req_to_token_pool = pool
        pp_group = object()  # 0.5.21+ publishes topology through get_parallel().
        running_batch = object()
        waiting_queue: list[Any] = []
        chunked_req = chunk
        beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)

        def get_num_allocatable_reqs(self, running_bs, beam_width=None, running_batch=None,
                                     num_held_rows=0, admitted_reqs=()):
            assert running_batch is self.running_batch and running_bs == 0 and beam_width is None
            if style != "held":
                assert admitted_reqs is admitted
            return self.req_to_token_pool.available_size() + num_held_rows

        def _get_new_batch_prefill_raw(self, delay, running_batch):
            if style == "positional":
                return self.get_num_allocatable_reqs(0, None, running_batch, 1, admitted)
            # 0.5.23 passes held rows. 1.0.0 also passes the admitted beam leaders.
            extra = {} if style == "held" else {"admitted_reqs": admitted}
            return self.get_num_allocatable_reqs(
                0, None, running_batch=running_batch, num_held_rows=1, **extra)

    assert request_module.install_request_admission(Scheduler)
    scheduler = Scheduler()
    assert scheduler._get_new_batch_prefill_raw(None, scheduler.running_batch) == pool.size
    assert request_module.request_admission_context.get() is None


def test_tp1_pipeline_preserves_distributed_row_reservation(request_module, monkeypatch):
    pool, owner, _ = bind(request_module)
    owner.reserve(2)
    standby = owner.standby.copy()
    queue = requests(1)
    scheduler = single_rank_scheduler(request_module, pool, queue)
    scheduler.ps.pp_size = 2
    monkeypatch.setattr(owner, "reserve", lambda n: pytest.fail("duplicate row reservation"))
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == queue
    assert owner.standby == standby


def test_beam_admission_reserves_pending_rows_before_native_gate(request_module):
    pool, owner, backings = bind(request_module)
    queue = requests(2, width=3)
    scheduler = single_rank_scheduler(request_module, pool, queue, pending=2)
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == queue
    assert owner.standby == set(range(1, 9))
    for backing in backings:
        backing.manager.budget = len(backing.manager.live)
    assert pool.alloc_rows(2) == [7, 8]
    assert pool.alloc_rows(2) == [5, 6]
    assert pool.alloc_rows(4) == [1, 2, 3, 4]
    assert owner.active == set(range(1, 9))


@pytest.mark.parametrize("running,expected", [(0, 8), (3, 5), (7, 1), (8, 0)])
def test_native_batch_limit_preserved_with_sufficient_backing(request_module, running, expected):
    pool, owner, _ = bind(request_module)
    queue = requests(pool.size)
    scheduler = single_rank_scheduler(request_module, pool, queue)
    before = list(pool.free_slots)
    assert scheduler._get_new_batch_prefill_raw(running, scheduler.running_batch) == queue[:expected]
    assert pool.free_slots == before and len(owner.standby) == expected
    assert request_module.request_admission_context.get() is None
    assert pool.alloc_rows(expected) == (before[-expected:] if expected else [])


def test_single_rank_leases_only_admitted_rows_and_releases_surplus(request_module):
    pool, owner, backings = bind(request_module)
    queue = requests(2)
    scheduler = single_rank_scheduler(request_module, pool, queue, accept=lambda req: req is queue[0])
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == queue[:1]
    assert owner.standby == {8}
    queue[0].req_pool_idx, = pool.alloc_rows(1)
    owner.reserve(3)
    for backing in backings:
        backing.manager.budget = 0
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == queue[:1]
    assert not owner.standby and owner.active == {8}


@pytest.mark.parametrize("banks", [1, 3])
@pytest.mark.parametrize("capacity", [0, 1, 3, 5, 8])
def test_admission_reports_largest_backed_native_tail(request_module, monkeypatch, banks, capacity):
    pool, owner, backings = bind(request_module, banks=banks)
    owner.admission_rows = pool.size
    original = backings[-1].acquire
    monkeypatch.setattr(backings[-1], "acquire", lambda ids: len(ids) <= capacity * banks and original(ids))
    before = list(pool.free_slots)
    assert owner.reserve(owner.admission_rows) == capacity
    selected = set(before[-capacity:]) if capacity else set()
    assert pool.free_slots == before and owner.standby == selected
    assert all(b.live == owner._ids(selected, 10 if banks > 1 else 0, banks) for b in backings)
    assert pool.alloc_rows(capacity) == (before[-capacity:] if capacity else [])


def test_native_admission_query_restores_context_after_error(request_module):
    pool, owner, _ = bind(request_module)

    def fail(req):
        raise ValueError("native gate failure")

    scheduler = single_rank_scheduler(request_module, pool, requests(1), accept=fail)
    with pytest.raises(ValueError, match="native gate failure"):
        scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch)
    assert not owner.standby
    assert request_module.request_admission_context.get() is None
    assert owner.reserve(1) == 1


def test_partial_preflight_exception_releases_earlier_probe_leases(request_module, monkeypatch):
    pool, owner, backings = bind(request_module)
    owner.admission_rows = pool.size
    original = backings[-1].acquire

    def acquire(ids):
        if len(ids) == 8:
            return False
        if len(ids) == 6:
            raise RuntimeError("partial probe failure")
        return original(ids)

    monkeypatch.setattr(backings[-1], "acquire", acquire)
    with pytest.raises(RuntimeError, match="partial probe failure"):
        owner.reserve(owner.admission_rows)
    assert owner.failed and not owner.active and not owner.standby
    assert pool.free_slots == list(range(1, 9))
    assert all(not b.live and not b.refs and not b.manager.live for b in backings)


def test_logical_request_capacity_is_independent_of_admission_pressure(request_module):
    pool, owner, backings = bind(request_module)

    queue = requests(3)
    scheduler = single_rank_scheduler(request_module, pool, queue)
    assert pool.available_size() == pool.size and not owner.standby
    backings[-1].manager.budget = 0
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == []
    assert pool.available_size() == pool.size and not owner.standby
    backings[-1].manager.budget = 30
    assert scheduler._get_new_batch_prefill_raw(0, scheduler.running_batch) == queue
    rows = pool.alloc_rows(3)
    assert pool.available_size() == pool.size - 3
    pool.free_rows(rows)
    pool.clear()
    assert pool.available_size() == pool.size
    assert all(not b.live and not b.refs for b in backings)


@pytest.mark.parametrize("operation", ["reserve", "idle"])
@pytest.mark.parametrize("waiting_index", [0, 1])
def test_request_state_waits_for_every_manager_before_resize(request_module, monkeypatch, operation, waiting_index):
    pool, owner, backings = bind(request_module)
    waiting, ready = Event(), Event()
    calls = []

    def wait_ready():
        waiting.set()
        assert ready.wait(3)

    monkeypatch.setattr(backings[waiting_index].manager, "wait_ready", wait_ready)
    for b in backings:
        b.manager.in_shrink = False
        monkeypatch.setattr(b.manager, "apply_resize_target", lambda: calls.append("resize"))
    before = list(pool.free_slots)
    call = (lambda: owner.reserve(owner.admission_rows)) if operation == "reserve" else lambda: owner.reclaim_on_idle(keep_standby=False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(call)
        try:
            assert waiting.wait(1) and not result.done()
            assert not calls and pool.free_slots == before
        finally:
            ready.set()
        result.result(timeout=1)
    assert calls == ["resize", "resize"]


def test_request_state_shrink_preserves_prefixes_and_active_or_promised_rows(request_module, monkeypatch):
    from test_sglang_dsv4_kv_pool_patch import _load_modules

    _interfaces, patches, _torch = _load_modules(monkeypatch)
    pool, owner, backings = bind(request_module)
    assert owner.reserve(owner.admission_rows) == 1
    active = pool.alloc_rows(1)
    assert owner.reserve(owner.admission_rows) == 1
    assert owner.active == {8} and owner.standby == {7}
    counters = {"limits": 0, "reclaim": 0, "prefix": 0}

    def apply():
        counters["limits"] += 1

    def reclaim():
        counters["reclaim"] += 1

    def evict(_):
        counters["prefix"] += 1
        raise AssertionError("Request-state pressure must not evict token prefixes")

    for backing in backings:
        manager = backing.manager
        manager.in_shrink = True
        manager.apply_resize_target = apply
        manager.reclaim_for_shrink = reclaim
        manager._register_shrink_reclaimer = lambda callback: None
        manager._register_cache_owner = lambda count, evict: None
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(_kvcached_dsv4_request_state=owner),
        req_to_token_pool=pool, running_batch=object(), tree_cache=SimpleNamespace(evict=evict),
        beam_coordinator=SimpleNamespace(pending_member_rows=lambda batch: 1),
    )
    assert patches._token_kv_managers(scheduler.token_to_kv_pool_allocator) == []
    assert patches._register_shrink_reclaimers(scheduler) == []
    patches._apply_kvcached_limits_on_idle(scheduler)
    assert owner.standby == {7} and all(b.live == {7, 8} for b in backings)
    scheduler.beam_coordinator.pending_member_rows = lambda batch: 0
    patches._apply_kvcached_limits_on_idle(scheduler)
    assert not owner.standby and owner.active == set(active)
    assert all(b.live == {8} for b in backings)
    assert counters == {"limits": 4, "reclaim": 4, "prefix": 0}
    assert len(pool.free_slots) == pool.size - 1


@pytest.mark.parametrize("unsupported", [None, "draft", "decode", "priority", "dllm", "callback"])
def test_factory_context_gates_unaudited_admission_paths(request_module, unsupported):
    pool = NativeRows()
    observed = []

    class Configurator:
        is_draft_worker = unsupported == "draft"

        def _build_token_to_kv_pool(self, *, req_to_token_pool):
            observed.append(request_module.request_pool_context.get())
            return SimpleNamespace()

    if unsupported == "callback":
        pool._on_alloc_rows = lambda rows: None
    module = SimpleNamespace(
        KVCacheConfigurator=Configurator, ReqToTokenPool=NativeRows,
        get_schedule=lambda: SimpleNamespace(enable_priority_scheduling=unsupported == "priority",
                                              disable_priority_preemption=False),
        get_disagg=lambda: SimpleNamespace(disaggregation_mode="decode" if unsupported == "decode" else "null"),
        get_exec=lambda: SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm="test" if unsupported == "dllm" else None)),
    )
    assert request_module.install_request_state_context(module)
    Configurator()._build_token_to_kv_pool(req_to_token_pool=pool)
    assert observed == [pool if unsupported is None else None]
    assert request_module.request_pool_context.get() is None


def test_coordinated_reservation_keeps_native_tail_and_previous_standby(request_module):
    pool, owner, backings = bind(request_module)
    assert owner.reserve(1) == 1
    previous = list(pool.free_slots)
    receipt = owner.prepare_admission(5)
    assert receipt.rows == (4, 5, 6, 7, 8)
    assert pool.free_slots == previous
    owner.finish_admission(receipt, 2)
    assert owner.standby == {7, 8}
    assert all(backing.live == {7, 8} for backing in backings)
    assert pool.available_size() == 2
    assert pool.alloc_rows(2) == [7, 8]
    assert pool.available_size() == 0
    assert pool.alloc_rows(1) is None
    owner.end_admission()
    assert pool.available_size() == 6


def test_peer_rejection_releases_only_new_standby(request_module):
    pool, owner, backings = bind(request_module)
    owner.reserve(1)
    receipt = owner.prepare_admission(5)
    owner.finish_admission(receipt, 0)
    assert owner.standby == {8}
    assert all(backing.live == {8} for backing in backings)
    assert pool.available_size() == 0
    owner.end_admission()
    assert pool.available_size() == 8


def test_logical_capacity_query_does_not_map_or_reserve(request_module):
    pool, owner, backings = bind(request_module)
    original = list(pool.free_slots)
    with owner.capacity_query(3):
        assert pool.available_size() == 3
    assert pool.available_size() == 8
    assert pool.free_slots == original
    assert not owner.standby
    assert all(not backing.live for backing in backings)


@pytest.mark.parametrize("accepted", [-1, 3])
def test_admission_cannot_publish_unbacked_rows(request_module, accepted):
    pool, owner, backings = bind(request_module)
    receipt = owner.prepare_admission(2)
    with pytest.raises(ValueError, match="locally backed"):
        owner.finish_admission(receipt, accepted)
    assert owner.standby == {7, 8}
    assert owner.admission_budget is None


@pytest.mark.parametrize("short_rank", [0, 3])
def test_four_ranks_admit_only_common_backed_rows(request_module, monkeypatch, short_rank):
    import test_sglang_rank_coordination as consensus
    world = consensus.ThreadWorld(4)
    dist = SimpleNamespace(all_gather_object=world.gather)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist))
    owners = [bind(request_module) for _ in range(4)]
    for backing in owners[short_rank][2]:
        # Row 8 lives on physical page 2; row 7 additionally needs page 1.
        backing.manager.budget = 1

    def worker(rank):
        pool, owner, backings = owners[rank]
        scheduler = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=4, rank_in_group=rank, ranks=list(range(4))),
            tp_cpu_group="instance", ps=SimpleNamespace(tp_size=4, pp_size=1),
            req_to_token_pool=pool,
        )
        runtime = consensus.coord.RankCoordinator(scheduler)
        try:
            budget = runtime.reserve_slots(lambda: min(4, pool.available_size()))
            rows = pool.alloc_rows(budget)
            runtime.agree("prepared", len(rows))
            return budget
        finally:
            runtime.release_slots()
    assert world.run(worker) == [1] * 4
    assert all(owner.active == {8} and not owner.standby for _, owner, _ in owners)
    assert all(backing.live == {8} for _, _, backings in owners for backing in backings)


def test_slot_exchange_uses_matched_session_and_refreshes_token_headroom(request_module):
    import test_sglang_rank_coordination as consensus

    pool, owner, _ = bind(request_module)
    held, = pool.alloc_rows(1)
    queue = requests(2)
    snapshots = {"requests": {queue[0].rid: SimpleNamespace(req_pool_idx=held)}}
    updates: list[tuple[int, int]] = []
    backing = SimpleNamespace(_kvcached_invalidate_token_capacity=lambda: None, _kvcached_budget_counts=lambda: (12 - len(owner.standby), 10),
                              _kvcached_update_budget=updates.append)
    scheduler = SimpleNamespace(tp_group=SimpleNamespace(world_size=1, rank_in_group=0, ranks=[0]),
                                tp_cpu_group=None, ps=SimpleNamespace(tp_size=1, pp_size=1),
                                waiting_queue=queue, chunked_req=None, req_to_token_pool=pool,
                                token_to_kv_pool_allocator=backing)
    coord = consensus.coord.RankCoordinator(scheduler)
    coord.token_budget = (12, 10)
    assert coord.reserve_slots(lambda: pool.available_size(), matches=snapshots,
                               demand_preview=lambda slots: {"p": {"rows": [{"rid": r.rid} for r in queue]}}) == 2
    assert owner.standby == {7} and updates == [(11, 10)]
    coord.release_slots(refresh=True)
    assert updates == [(11, 10), (12, 10)]
    assert not owner.standby and owner.active == {held}
    coord.row_retry_cap = 0
    assert coord.reserve_slots(lambda: pool.available_size(), matches=snapshots,
                               demand_preview=lambda slots: {"p": {"rows": [{"rid": r.rid} for r in queue]}}) == 1
    assert coord.leading_row_reused and coord.new_slot_budget == 0
    assert not owner.standby
    before = list(updates)
    coord.release_slots(refresh=True)
    assert updates == before


def test_post_reservation_transport_failure_stops_collectives(request_module, monkeypatch):
    import test_sglang_rank_coordination as consensus

    pool, owner, _ = bind(request_module)
    backing = SimpleNamespace(_kvcached_invalidate_token_capacity=lambda: None,
                              _kvcached_budget_counts=lambda: (10, 10))
    scheduler = SimpleNamespace(tp_group=SimpleNamespace(world_size=1, rank_in_group=0, ranks=[0]),
                                tp_cpu_group=None, ps=SimpleNamespace(tp_size=1, pp_size=1),
                                req_to_token_pool=pool, token_to_kv_pool_allocator=backing)
    coord = consensus.coord.RankCoordinator(scheduler)
    coord.token_budget = (12, 12)
    stages = []

    def exchange(stage, value, **kwargs):
        stages.append(stage)
        if stage == "slots":
            return [value]
        raise RuntimeError("transport closed")

    monkeypatch.setattr(coord, "exchange", exchange)
    with pytest.raises(consensus.coord.RankConsensusError, match="exchange failed"):
        coord.reserve_slots(lambda: 1)
    coord.release_slots()
    assert stages == ["slots", "token_capacity_after_rows"]
    assert not owner.standby


def test_slot_exchange_failure_releases_once_and_preserves_consensus_error(request_module, monkeypatch):
    import test_sglang_rank_coordination as consensus

    pool, owner, _ = bind(request_module)
    scheduler = SimpleNamespace(tp_group=SimpleNamespace(world_size=1, rank_in_group=0, ranks=[0]),
                                tp_cpu_group=None, ps=SimpleNamespace(tp_size=1, pp_size=1),
                                req_to_token_pool=pool)
    coord = consensus.coord.RankCoordinator(scheduler)
    releases = []

    def fail_exchange(*args, **kwargs):
        raise consensus.coord.RankConsensusError("peer failed")

    def fail_cleanup(*args):
        releases.append(args)
        raise RuntimeError("unmap failed")

    monkeypatch.setattr(coord, "exchange", fail_exchange)
    monkeypatch.setattr(owner, "finish_admission", fail_cleanup)
    with pytest.raises(consensus.coord.RankConsensusError, match="peer failed"):
        coord.reserve_slots(lambda: 1)
    coord.release_slots()
    assert len(releases) == 1 and owner.admission_budget is None


def test_deferred_prefill_releases_new_rows_and_smaller_retry_recovers(request_module, monkeypatch):
    import test_sglang_rank_coordination as consensus

    world = consensus.ThreadWorld(4)
    dist = SimpleNamespace(all_gather_object=world.gather)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist))
    owners = [bind(request_module, banks=2) for _ in range(4)]

    def worker(rank):
        pool, owner, backings = owners[rank]
        assert owner.reserve(1) == 1
        active = pool.alloc_rows(1)
        assert owner.reserve(1) == 1
        previous = set(owner.standby)
        held = [set(backing.live) for backing in backings]
        physical = [set(backing.manager.live) for backing in backings]
        scheduler = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=4, rank_in_group=rank, ranks=list(range(4))),
            tp_cpu_group="instance", ps=SimpleNamespace(tp_size=4, pp_size=1),
            req_to_token_pool=pool,
        )
        runtime = consensus.coord.RankCoordinator(scheduler)
        budget = runtime.reserve_slots(lambda: min(6, pool.available_size()))
        rows = pool.alloc_rows(budget)
        assert any(set(backing.manager.live) > before for backing, before in zip(backings, physical))
        # Native rollback returns newly bound rows while admission is active.
        pool.free_rows(rows)
        runtime.release_slots()
        assert owner.active == set(active) and owner.standby == previous
        assert owner.admission_budget is None
        assert [set(backing.live) for backing in backings] == held
        assert [set(backing.manager.live) for backing in backings] == physical
        assert runtime.reserve_slots(lambda: 0) == 0
        runtime.release_slots()
        assert owner.standby == previous
        budget = runtime.reserve_slots(lambda: min(1, pool.available_size()))
        admitted = pool.alloc_rows(budget)
        runtime.release_slots()
        assert owner.active == set(active + admitted) and not owner.standby
        return budget

    assert world.run(worker) == [1] * 4


def test_row_miss_reports_exact_bank_demand_until_recovery(request_module):
    _, owner, backings = bind(request_module, banks=2)
    for backing in backings:
        backing.manager.budget = 0
    assert owner.reserve(2) == 0
    assert owner.backing_demand(2) == [(backing.manager, 3) for backing in backings]
    for backing in backings:
        backing.manager.budget = 3
    assert owner.reserve(2) == 2
    assert owner.backing_demand(2) == [(backing.manager, 0) for backing in backings]
    owner.demand_rows = [1, 8]
    owner.backing_demand(0)
    assert not owner.demand_rows


def test_row_reclaimers_keep_active_and_promised_rows(request_module):
    pool, owner, backings = bind(request_module, banks=2)
    assert owner.reserve(1) == 1
    active = pool.alloc_rows(1)
    assert owner.reserve(4) == 4
    shrink: list[Any] = []
    cache: list[Any] = []
    for backing in backings:
        backing.manager._register_shrink_reclaimer = shrink.append
        backing.manager._register_cache_owner = lambda count, evict: cache.append((count, evict))
    owner.register_reclaimers()
    owner.register_reclaimers()
    assert len(shrink) == len(cache) == 2
    assert [count() for count, _ in cache] == [2, 2]
    owner.admission_budget = 1
    shrink[0]()
    assert owner.standby == {4, 5, 6, 7}
    assert [count() for count, _ in cache] == [0, 0]
    owner.end_admission()
    owner.standby_reclaimable = lambda: False
    assert cache[0][1](1) == 0 and owner.standby
    owner.standby_reclaimable = lambda: True
    assert cache[0][1](1) == 2
    assert owner.active == set(active) and not owner.standby
    assert all(backing.live == {8, 18} for backing in backings)


@pytest.mark.parametrize("beam_width,pending,expected", [(1, 0, 8), (3, 2, 40)])
def test_scheduler_posts_row_pressure_when_token_backing_fits(
        request_module, monkeypatch, beam_width, pending, expected):
    from test_sglang_dsv4_native_backing import MODULE, Composite
    from test_sglang_dsv4_priority import PriorityManager
    from test_sglang_dsv4_runtime_reservation_patch import _load_sglang_modules

    _, patches, _ = _load_sglang_modules(monkeypatch)
    token_manager, row_manager = PriorityManager(), PriorityManager()
    token_backing = MODULE.SWABacking(token_manager, native_pages=13, native_page_bytes=1,
                                     physical_page_bytes=32)
    row_backing = MODULE.SWABacking(row_manager, native_pages=32, native_page_bytes=8,
                                   physical_page_bytes=8)
    pool = NativeRows()
    owner = request_module.RequestStateBacking(pool, [dict(backing=row_backing, bank_stride=0, bank_count=1)])
    owner.bind()
    row_manager.budget = 0
    allocator = Composite(4)
    MODULE.bind_native_swa(allocator, token_backing)
    request = SimpleNamespace(origin_input_ids=[1, 2, 3, 4], prefix_indices=[], output_ids=[],
                              sampling_params=SimpleNamespace(max_new_tokens=0),
                              beam_group=SimpleNamespace(beam_width=beam_width))
    scheduler = SimpleNamespace(token_to_kv_pool_allocator=allocator, req_to_token_pool=pool,
                                waiting_queue=[request], chunked_req=None,
                                beam_coordinator=SimpleNamespace(pending_member_rows=lambda _: pending))
    row_manager.step = 5
    with patches._sglang_demand_round(scheduler):
        assert row_manager.step == 0
        assert owner.reserve(pool.size) == 0
    post = getattr(sys.modules["kvcached.vmm_ops"], "set_kv_demand")
    post.assert_called_once_with(expected, 0)
    # A chunk already holding a request row adds no new C128 pressure.
    scheduler.waiting_queue.clear()
    request.kv = SimpleNamespace(req_pool_idx=8)
    scheduler.chunked_req = request
    pending = 0
    patches._sglang_post_demand(scheduler, 0)
    assert post.call_args.args == (0, 0)


def test_busy_round_drives_real_c128_shrink_without_freeing_active_rows(request_module, monkeypatch):
    import test_prefix_cache_shrink as fixture
    from test_sglang_dsv4_native_backing import MODULE, Composite
    from test_sglang_dsv4_priority import PriorityManager
    from test_sglang_dsv4_runtime_reservation_patch import _load_sglang_modules

    _, patches, _ = _load_sglang_modules(monkeypatch)
    monkeypatch.setattr(fixture, "BLOCKS_PER_PAGE", 1)
    monkeypatch.setattr(fixture.kcm, "InternalPage", fixture.FakePage)

    def exact(page, ids):
        if not set(ids) <= set(page.free_list):
            return False
        page.free_list = [value for value in page.free_list if value not in ids]
        return True

    def at(allocator, page_id):
        if len(allocator.inuse) >= allocator.total_pages:
            return None
        assert page_id not in allocator.inuse
        allocator.inuse.add(page_id)
        return fixture.FakePage(page_id)

    monkeypatch.setattr(fixture.FakePage, "get_free_blocks", lambda page: list(page.free_list), raising=False)
    monkeypatch.setattr(fixture.FakePage, "alloc_exact", exact, raising=False)
    monkeypatch.setattr(fixture.ShrinkablePageAllocator, "try_alloc_page_at", at, raising=False)
    manager = fixture._make_manager(False)
    manager._virtual_num_blocks = 16
    manager.reserve_null_block = True
    pool = NativeRows()
    backing = SWABacking(manager, native_pages=9, native_page_bytes=1, physical_page_bytes=1)
    owner = request_module.RequestStateBacking(pool, [dict(backing=backing, bank_stride=0, bank_count=1)])
    owner.bind()
    owner.register_reclaimers()
    assert owner.reserve(8) == 8
    assert pool.alloc_rows(1) == [8]
    manager.resize(3)
    assert manager.in_shrink and len(manager.page_allocator.inuse) == 9
    token_backing = SWABacking(PriorityManager(), native_pages=13, native_page_bytes=1,
                               physical_page_bytes=32)
    allocator = Composite(4)
    MODULE.bind_native_swa(allocator, token_backing)
    scheduler = SimpleNamespace(token_to_kv_pool_allocator=allocator, req_to_token_pool=pool,
                                waiting_queue=[], chunked_req=None)
    # A promised lease remains protected even at the scheduling boundary.
    owner.admission_budget = 1
    with patches._sglang_demand_round(scheduler):
        assert manager.in_shrink and len(owner.standby) == 7
    owner.end_admission()
    with patches._sglang_demand_round(scheduler):
        assert not manager.in_shrink
        assert owner.active == {8} and not owner.standby
        assert manager.page_allocator.inuse == {0, 8}

    def failed_resize():
        raise RuntimeError("native resize failed")

    monkeypatch.setattr(manager, "apply_resize_target", failed_resize)
    with pytest.raises(RuntimeError, match="native resize failed"):
        with patches._sglang_demand_round(scheduler):
            pytest.fail("failed backing must stop before forward")
    assert not patches._SGLANG_DEMAND.open


def test_scheduler_registers_state_shrink_and_shared_allowance(request_module, monkeypatch):
    from test_sglang_dsv4_kv_pool_patch import _load_modules
    from test_sglang_dsv4_native_backing import MODULE, Composite

    _, patches, _ = _load_modules(monkeypatch)
    pool, owner, backings = bind(request_module)
    token_manager = Manager()
    allocator = Composite(4)
    MODULE.bind_native_swa(allocator, SWABacking(token_manager, native_pages=13,
                                               native_page_bytes=2, physical_page_bytes=8))
    managers = [token_manager, *owner.managers()]
    callbacks: list[Any] = []
    for backing in backings:
        backing.manager._register_shrink_reclaimer = callbacks.append
        backing.manager._register_cache_owner = lambda count, evict: None

    def initialize(integration, *, ranks, can_shrink):
        assert integration == "sglang" and ranks == 1
        assert all(can_shrink(manager) for manager in managers)
        assert not can_shrink(object())
        return tuple(managers)

    groups: list[Any] = []
    monkeypatch.setattr("kvcached.runtime_control.initialize_runtime_controls", initialize)
    monkeypatch.setattr("kvcached.priority_reclaim.PriorityReclaimGroup",
                        lambda members, *, report_only: groups.append((members, report_only)))

    class Scheduler:
        def __init__(self):
            self.token_to_kv_pool_allocator = allocator
            self.req_to_token_pool = pool
            self.running_batch = None
            self.ps = SimpleNamespace(tp_size=1, pp_size=1)

        def on_idle(self):
            pass

    scheduler_module = SimpleNamespace(Scheduler=Scheduler, SchedulerRequestReceiver=type("Receiver", (), {}))
    assert patches.SchedulerIdleLimitPatch().patch_idle_hook(scheduler_module)
    scheduler: Any = Scheduler()
    assert scheduler._kvcached_control_managers == tuple(managers)
    assert groups == [(tuple(managers), False)]
    assert len(callbacks) == 2 and all(callback.__self__ is owner for callback in callbacks)
