# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Global rank 0 decides the KV capacity of an SGLang pipeline."""

import pickle
import shutil
import sys
import tempfile
import threading
import types
from typing import Any, List

import pytest
import torch
from test_sglang_mamba_slot_allocator import FakePool, allocator_cls  # noqa: F401
from test_sglang_native_allocator import PAGE, extend, make, sglang_utils  # noqa: F401
from test_tp_ipc_pp_fanout import _import_tp_ipc_util

from kvcached.integration.sglang.native import allocator as native_allocator
from kvcached.integration.sglang.native.allocator import PipelineNativeAllocatorMixin
from kvcached.integration.sglang.scheduler import pipeline_capacity as pc
from kvcached.integration.sglang.scheduler.pipeline_capacity import (
    CapacityMarker,
    PipelineCapacity,
)


def _parallel(pp_rank=0, tp_rank=0, pp_size=2, tp_size=1):
    return types.SimpleNamespace(pp_rank=pp_rank, tp_rank=tp_rank, pp_size=pp_size, tp_size=tp_size)


WAITING = types.SimpleNamespace(waiting_queue=["req"], chunked_req=None)


def _clip(monkeypatch, tokens=4096):
    module = types.ModuleType("sglang.srt.managers.schedule_policy")
    module.CLIP_MAX_NEW_TOKENS = tokens  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _quiet():
    return types.SimpleNamespace(waiting_queue=[], chunked_req=None)


def _capacity(budget=1000, scheduler=None, **parallel):
    allocator, manager = make(budget=budget, size=256 * PAGE, mixin=PipelineNativeAllocatorMixin)
    capacity = PipelineCapacity(scheduler or types.SimpleNamespace(), allocator,
                                _parallel(**parallel))
    allocator._kvcached_capacity = capacity
    return capacity, allocator, manager


def test_every_rank_reports_capacity_minus_used():
    capacity, allocator, manager = _capacity(pp_rank=1)
    assert allocator.available_size() == 0  # no capacity before rank 0 decides

    assert capacity.grow([8], seq=1) == [8]
    capacity.apply(CapacityMarker((6,), seq=1))
    # The pages a grow took go on the native list; those beyond K go back.
    assert len(manager.live) == 6
    assert allocator.available_size() == 6 * PAGE

    pages = extend(allocator, [0, 0], [2 * PAGE, PAGE])
    assert allocator.available_size() == 3 * PAGE
    allocator.free_page_ids(pages)
    # Freed pages stay on the list: K stays backed without asking kvcached.
    assert len(manager.live) == 6
    assert allocator.available_size() == 6 * PAGE


def test_decode_gate_is_sglangs_own_under_the_capacity(monkeypatch):
    # A stage that retracted alone would desync the pipeline: every rank
    # reads the same K - used, so no group verdict is reduced.
    import kvcached.integration.sglang.native.allocator as native_allocator

    def no_verdict(local):
        raise AssertionError("a pipeline stage reduced a decode verdict")

    monkeypatch.setattr(native_allocator, "_sglang_group_capacity_miss", no_verdict)
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([6], seq=1)
    capacity.apply(CapacityMarker((6,), seq=1))
    extend(allocator, [0, 0, 0, 0], [PAGE] * 4)
    assert allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    lens = [PAGE + 1] * 2
    assert len(allocator.alloc_decode(lens, lens, None)) == 2
    assert len(manager.live) == 6  # the native list backed it
    assert not allocator.check_decode_capacity(num_tokens=PAGE, tree_cache=None)


def test_a_rank_keeps_what_it_reported_until_the_marker_covers_it():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([6], seq=1)
    capacity.apply(CapacityMarker((6,), seq=1))
    # Rank 0 asked for 10 pages for a later round; an older marker arrives.
    assert capacity.grow([10], seq=2) == [10]
    capacity.apply(CapacityMarker((6,), seq=1))
    assert len(manager.live) == 10
    capacity.apply(CapacityMarker((10,), seq=2))
    assert allocator.available_size() == 10 * PAGE
    # A lower K releases the pages above it and above what is in use.
    extend(allocator, [0], [3 * PAGE])
    capacity.apply(CapacityMarker((4,), seq=3))
    assert len(manager.live) == 4
    assert allocator.available_size() == PAGE


def test_clear_drops_capacity_on_every_rank():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([6], seq=1)
    capacity.apply(CapacityMarker((6,), seq=1))
    allocator.clear()
    assert capacity.k == 0
    assert manager.live == set()  # the idle pool returns every page
    assert allocator.available_size() == 0


def test_a_grow_waits_for_a_clear_in_progress():
    # A lagging stage may still flush when rank 0 grows for the next round.
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([6], seq=1)
    capacity.apply(CapacityMarker((6,), seq=1))
    replies: List[List[int]] = []
    grower = threading.Thread(target=lambda: replies.append(capacity.grow([8], seq=2)))
    clear = manager.clear

    def clear_while_rank_zero_grows():
        clear()
        grower.start()
        grower.join(timeout=0.2)
        assert grower.is_alive()  # blocked until clear() is done

    manager.clear = clear_while_rank_zero_grows
    allocator.clear()
    grower.join()
    # The grow saw the cleared pool: it reports and keeps 8 fresh pages.
    assert replies == [[8]]
    assert len(manager.live) == 8
    capacity.apply(CapacityMarker((8,), seq=2))
    assert allocator.available_size() == 8 * PAGE


def test_rank_zero_takes_the_smallest_count_any_rank_reached(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    sent: List[Any] = []

    def request_workers(targets, message):
        sent.append((targets, message))
        return [{"status": "success", "held": [20]}, {"status": "success", "held": [50]}]

    monkeypatch.setattr(tp_ipc_util, "request_workers", request_workers)
    capacity, allocator, manager = _capacity(tp_size=2, scheduler=WAITING)
    monkeypatch.setattr(capacity, "_need", lambda reqs: [40])
    marker = capacity.decide([])
    goal = 40 + capacity.pages.slack(40)
    assert sent == [([(0, 1), (1, 0), (1, 1)], {"cmd": pc.GROW_CMD, "targets": [goal], "seq": 1})]
    assert len(manager.live) == goal
    assert (marker.k, marker.seq) == (20, 1)

    # A rank is out of memory: rank 0 does not ask again every round.
    assert capacity.decide([]) is None
    assert len(sent) == 1
    capacity.short_until = 0.0
    assert capacity.decide([]) is not None
    assert len(sent) == 2


def test_rank_zero_lowers_capacity_once_well_above_the_need(monkeypatch):
    capacity, allocator, _ = _capacity(tp_size=1, pp_size=1, scheduler=_quiet())
    capacity.grow([200], seq=1)
    capacity.apply(CapacityMarker((200,), seq=1))
    need = 200 - 2 * capacity.pages.slack(200)
    monkeypatch.setattr(capacity, "_need", lambda reqs: [need])
    assert capacity.decide([]) is None  # within the gap: K stays
    need = 10
    assert capacity.decide([]).k == 10 + capacity.pages.slack(10)


def _shrinking(capacity, manager, excess_pages, blocks_per_page=2):
    manager.page_size, manager.block_mem_size = blocks_per_page, 1
    manager.shrink_excess_pages = lambda: excess_pages


def test_a_shrink_returns_the_surplus_before_it_evicts():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([20], seq=1)
    capacity.apply(CapacityMarker((20,), seq=1))
    extend(allocator, [0], [6 * PAGE])
    _shrinking(capacity, manager, excess_pages=4)  # 8 pages must go
    # 14 free pages on the list cover it: no rank evicts for this one.
    assert capacity.shrink_evict_tokens() == 0
    assert capacity.shrink_cap() == 12
    capacity.lower_to(12)
    assert capacity.k == 12
    assert len(manager.live) == 12
    assert allocator.available_size() == 6 * PAGE


def test_a_shrink_past_the_surplus_evicts_the_rest():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow([10], seq=1)
    capacity.apply(CapacityMarker((10,), seq=1))
    extend(allocator, [0], [8 * PAGE])
    _shrinking(capacity, manager, excess_pages=3)  # 6 pages, 2 of them free
    assert capacity.shrink_evict_tokens() == 4 * PAGE
    capacity.lower_to(capacity.shrink_cap())
    # K drops below what is in use; eviction frees the rest, then a trim.
    assert (capacity.k, len(manager.live)) == (4, 8)
    assert allocator.available_size() == 0
    allocator.free_page_ids([1, 2, 3, 4])
    capacity.trim()
    assert len(manager.live) == 4


def test_every_rank_votes_its_shrink_cap(monkeypatch):
    from kvcached.integration.sglang import patches

    capacity, allocator, manager = _capacity(pp_rank=1)
    reclaimer: Any = types.SimpleNamespace(swa=False, manager=manager, shrink_tokens=lambda: 50,
                                           take_priority_tokens=lambda: 0)
    monkeypatch.setattr(capacity, "shrink_evict_tokens", lambda: 8)
    monkeypatch.setattr(capacity, "shrink_cap", lambda: 30)
    # Without a group the local vote stands.
    assert patches._agreed_shrink_tokens([reclaimer], [], None, capacity) == [8, 0, 0, 0, -30]
    assert patches._agreed_shrink_tokens([reclaimer], []) == [50, 0, 0, 0]


def test_capacity_needs_the_request_stream_it_rides(request_stream, monkeypatch):
    assert pc.request_stream_blocker() is None
    Receiver, _ = request_stream
    monkeypatch.delattr(Receiver, "_recv_and_broadcast")
    assert "._recv_and_broadcast" in (pc.request_stream_blocker() or "")


def _req(input_len, max_new, output=0, ignore_eos=False):
    return types.SimpleNamespace(
        origin_input_ids=[0] * input_len, fill_ids=[0] * input_len, prefix_len=0,
        output_ids=[0] * output,
        sampling_params=types.SimpleNamespace(max_new_tokens=max_new, ignore_eos=ignore_eos))


def _need_scheduler(running, waiting=(), ratio=1.0, max_running=3):
    return types.SimpleNamespace(
        running_mbs=[types.SimpleNamespace(reqs=running)], mbs=[None, types.SimpleNamespace(reqs=running)],
        waiting_queue=list(waiting), chunked_req=None, max_running_requests=max_running,
        new_token_ratio_tracker=types.SimpleNamespace(current=ratio))


def test_need_counts_running_waiting_and_arriving_requests(monkeypatch):
    _clip(monkeypatch)
    scheduler = _need_scheduler([_req(8, 4 * PAGE, output=PAGE)], [_req(2 * PAGE, PAGE)])
    capacity, _, _ = _capacity(scheduler=scheduler)
    arriving = types.SimpleNamespace(input_ids=[0] * PAGE, sampling_params=types.SimpleNamespace(max_new_tokens=PAGE))
    # Running: 3 pages left plus one; waiting: 3 plus one; arriving: 2 plus one.
    assert capacity._need([arriving, arriving]) == [4 + 4 + 3]  # the second has no slot


@pytest.mark.parametrize("ignore_eos,pages", [(False, 2 + 1), (True, 3 + 1)])
def test_running_requests_reserve_what_sglangs_admission_does(monkeypatch, ignore_eos, pages):
    # PrefillAdder reserves a running request's remaining output times
    # new_token_ratio, or all of it when the request ignores EOS.
    _clip(monkeypatch)
    running = _req(8, 4 * PAGE, output=PAGE, ignore_eos=ignore_eos)  # 3 pages left
    capacity, _, _ = _capacity(scheduler=_need_scheduler([running], ratio=0.5))
    assert capacity._need([]) == [pages]


def test_marker_survives_the_pickled_request_stream():
    marker = pickle.loads(pickle.dumps(CapacityMarker((7,), 3)))
    assert (marker.caps, marker.seq) == ((7,), 3)


@pytest.fixture
def request_stream(monkeypatch):
    class Receiver:
        stream: List[Any] = []

        def _pull_raw_reqs(self):
            return ["req"]

        def _recv_and_broadcast(self, local_reqs):
            return self.stream

    class Scheduler:
        def process_input_requests(self, recv_reqs):
            self.processed = recv_reqs

    for name, attrs in (("sglang.srt.managers.scheduler", {"Scheduler": Scheduler}),
                        ("sglang.srt.managers.scheduler_components.request_receiver",
                         {"SchedulerRequestReceiver": Receiver}),
                        ("sglang.srt.managers.scheduler_components.new_token_ratio_tracker",
                         {"NewTokenRatioTracker": object})):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    _clip(monkeypatch)
    return Receiver, Scheduler


def test_markers_ride_the_requests_to_every_rank(request_stream, monkeypatch):
    Receiver, Scheduler = request_stream
    capacity, allocator, _ = _capacity()
    marker = CapacityMarker((5,), 1)
    monkeypatch.setattr(capacity, "decide", lambda reqs: marker)
    pc._patch_request_stream(capacity)
    # Rank 0 appends the marker to the requests it pulls ...
    assert Receiver()._pull_raw_reqs() == ["req", marker]
    # ... every rank applies it when the requests arrive ...
    capacity.grow([5], seq=1)
    receiver = Receiver()
    receiver.stream = ["req", marker]
    assert receiver._recv_and_broadcast(None) == ["req", marker]  # relayed as received
    assert allocator.available_size() == 5 * PAGE
    # ... and no rank dispatches it as a request.
    scheduler = Scheduler()
    scheduler.process_input_requests(["req", marker])
    assert scheduler.processed == ["req"]


def test_peer_ranks_do_not_decide(request_stream, monkeypatch):
    Receiver, _ = request_stream
    capacity, _, _ = _capacity(pp_rank=0, tp_rank=1, tp_size=2)
    monkeypatch.setattr(capacity, "decide", lambda reqs: pytest.fail("a peer decided"))
    pc._patch_request_stream(capacity)
    assert Receiver()._pull_raw_reqs() == ["req"]


def test_listener_serves_a_registered_command(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    # Unix socket paths are short; pytest's tmp_path may not be.
    root = tempfile.mkdtemp(prefix="kvc", dir="/tmp")
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", root)
    tp_ipc_util.register_listener_command("echo", lambda msg: {"status": "success", "got": msg["x"]})
    try:
        tp_ipc_util.start_worker_listener_thread(1, 1)
        assert tp_ipc_util.listener_running(1, 1)
        assert tp_ipc_util.request_workers([(1, 1)], {"cmd": "echo", "x": 3}) == [
            {"status": "success", "got": 3}]
    finally:
        tp_ipc_util.stop_worker_listener_threads()
        tp_ipc_util._extra_commands.pop("echo", None)
        shutil.rmtree(root, ignore_errors=True)


# Mamba state slots ------------------------------------------------------------

TRACKING = 2  # ping-pong slots a new request takes besides its working slot


class _State:
    """SGLang 1.0's StateStorage pricing, with extra buffers on."""

    def fresh_request_slots(self, table):
        return 1 + TRACKING

    def pending_request_slots(self, table, req):
        return int(not req.kv.holds_mamba) + (TRACKING if req.kv.track is None else 0)


class MambaSlotAllocator:
    """SGLang 1.0.0's MambaSlotAllocator, as sglang/srt/mem_cache/allocator/mamba.py has it."""

    free_slots: Any

    def __init__(self, size, device):
        self.size = size
        self.device = device
        self._alloc_iter = None
        self.clear()

    def translate(self, slot_ids):
        return slot_ids

    def available_size(self):
        return len(self.free_slots)

    def schedulable_available_size(self):
        return self.available_size()

    def slots_fit(self, count):
        return self.schedulable_available_size() >= count

    def alloc_group_begin(self, num_reqs):
        self._alloc_iter = None
        if num_reqs > 0:
            result = self._do_alloc(num_reqs)
            if result is not None:
                self._alloc_iter = iter(result.split(1))

    def alloc_group_end(self):
        if self._alloc_iter is not None:
            remaining = list(self._alloc_iter)
            if remaining:
                self.free(torch.cat(remaining))
        self._alloc_iter = None

    def alloc(self, need_size):
        if self._alloc_iter is not None and need_size == 1:
            slot = next(self._alloc_iter, None)
            if slot is not None:
                return slot
        return self._do_alloc(need_size)

    def _do_alloc(self, need_size):
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    def free(self, free_index, *, owned=False):
        if free_index.numel() == 0:
            return
        self.free_slots = torch.cat((self.free_slots, free_index))

    def clear(self):
        self.free_slots = torch.arange(1, self.size + 1, dtype=torch.int64, device=self.device)


@pytest.fixture
def hybrid(allocator_cls, monkeypatch):  # noqa: F811
    """A started pipeline capacity over a hybrid pool's pages and Mamba slots."""
    module = types.ModuleType("sglang.srt.mem_cache.allocator.mamba")
    module.MambaSlotAllocator = MambaSlotAllocator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(native_allocator, "_page_ids_tensor",
                        lambda ids, device: torch.tensor(ids, dtype=torch.int64))

    def build(scheduler=None, slots=32, **parallel):
        elastic = allocator_cls(slots, "cpu", FakePool(slots))
        scheduler = scheduler or types.SimpleNamespace()
        scheduler.req_to_token_pool = types.SimpleNamespace(mamba_allocator=elastic, state=_State())
        allocator, _ = make(budget=1000, size=256 * PAGE, mixin=PipelineNativeAllocatorMixin)
        capacity = PipelineCapacity(scheduler, allocator, _parallel(**parallel),
                                    pc._slot_allocator(scheduler))
        monkeypatch.setattr(pc, "_patch_request_stream", lambda capacity: None)
        pc.activate(capacity)
        slot_allocator = scheduler.req_to_token_pool.mamba_allocator
        assert slot_allocator is capacity.slot_allocator
        return capacity, slot_allocator, elastic.mamba_pool.kvcached_allocator

    return build


def _live(manager):
    return manager.size - len(manager.free_ids)


def test_every_rank_reports_mamba_slots_under_s(hybrid):
    capacity, slots, manager = hybrid(pp_rank=1)
    assert slots.available_size() == 0  # no S before rank 0 decides

    assert capacity.grow([0, 6], seq=1) == [0, 6]
    capacity.apply(CapacityMarker((0, 4), 1))
    # The slots above S go back to kvcached.
    assert _live(manager) == 4
    assert slots.available_size() == 4

    taken = slots.alloc(3)
    assert slots.available_size() == 1
    slots.free(taken)
    # Freed slots stay held: S stays backed without asking kvcached.
    assert _live(manager) == 4
    assert slots.available_size() == 4


def test_a_rank_holding_more_still_stops_at_s(hybrid):
    # A rank keeps what it reported to a newer grow. If it handed those
    # slots out, it would admit or evict differently from its peers.
    capacity, slots, manager = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    capacity.grow([0, 8], seq=2)
    capacity.apply(CapacityMarker((0, 4), 1))
    assert _live(manager) == 8
    assert slots.alloc(5) is None
    assert not slots.slots_fit(5)
    assert len(slots.alloc(4)) == 4


def test_the_capacity_replaces_the_elastic_slot_allocator_only_while_idle(hybrid, allocator_cls):  # noqa: F811
    capacity, slots, _ = hybrid(pp_rank=1)
    assert type(slots).__name__ == "KVCachedPipelineMambaSlotAllocator"
    elastic = allocator_cls(4, "cpu", FakePool(4))
    elastic.alloc(1)
    table = types.SimpleNamespace(mamba_allocator=elastic, state=_State())
    busy = PipelineCapacity(types.SimpleNamespace(req_to_token_pool=table), capacity.allocator,
                            _parallel(pp_rank=1), pc._slot_allocator(types.SimpleNamespace(
                                req_to_token_pool=table)))
    with pytest.raises(RuntimeError, match="in use"):
        pc.activate(busy)


def test_slots_are_not_set_aside_for_the_waiting_queue(hybrid):
    # As SGLang's unified slot allocator: slots set aside would count as
    # used while admission prices the same slots again.
    capacity, slots, manager = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    slots.alloc_group_begin(3)
    assert slots.available_size() == 4
    slots.alloc(1)
    slots.alloc_group_end()
    assert slots.available_size() == 3
    assert manager.free_calls == []


def test_clear_drops_s_on_every_rank(hybrid):
    capacity, slots, manager = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    slots.alloc(2)
    slots.clear()
    assert manager.clear_calls == 1
    assert (capacity.slots.cap, capacity.slots.held()) == (0, 0)
    assert slots.available_size() == 0
    assert len(slots.free_slots) == 0


def test_rank_zero_takes_the_smallest_slot_count_any_rank_reached(monkeypatch, hybrid):
    capacity, slots, manager = hybrid(scheduler=types.SimpleNamespace(waiting_queue=["req"], chunked_req=None))
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)  # stubs torch out
    sent: List[Any] = []

    def request_workers(targets, message):
        sent.append(message)
        return [{"status": "success", "held": [500, 9]}]

    monkeypatch.setattr(tp_ipc_util, "request_workers", request_workers)
    monkeypatch.setattr(capacity, "_need", lambda reqs: [40, 12])
    marker = capacity.decide([])
    monkeypatch.setitem(sys.modules, "torch", torch)
    slot_goal = 12 + capacity.slots.slack(12)
    assert sent[0]["targets"] == [40 + capacity.pages.slack(40), slot_goal]
    assert _live(manager) == slot_goal
    assert marker.caps == (40 + capacity.pages.slack(40), 9)
    capacity.apply(marker)
    assert slots.available_size() == 9


def test_rank_zero_lowers_s_once_well_above_the_need(monkeypatch, hybrid):
    capacity, _, manager = hybrid(scheduler=_quiet(), pp_size=1)
    capacity.grow([0, 30], seq=1)
    capacity.apply(CapacityMarker((0, 30), 1))
    monkeypatch.setattr(capacity, "_need", lambda reqs: [0, 2])
    marker = capacity.decide([])
    assert marker.caps == (0, 2 + capacity.slots.slack(2))
    capacity.apply(marker)
    assert _live(manager) == 2 + capacity.slots.slack(2)


@pytest.mark.parametrize("dynamic_limit", [False, True])
def test_need_counts_the_slots_waiting_and_arriving_requests_take(monkeypatch, hybrid, dynamic_limit):
    _clip(monkeypatch)
    fresh = _req(PAGE, PAGE)
    fresh.kv = types.SimpleNamespace(holds_mamba=False, track=None)
    resumed = _req(PAGE, PAGE)  # a retracted request keeps its working slot
    resumed.kv = types.SimpleNamespace(holds_mamba=True, track=None)
    scheduler = _need_scheduler([], [fresh, resumed], max_running=3)
    if dynamic_limit:
        # SGLang 1.0.1 can lower the running limit below the configured maximum.
        scheduler.max_running_requests = 4
        scheduler.get_max_running_requests = lambda: 3
    capacity, _, _ = hybrid(scheduler=scheduler)
    arriving = types.SimpleNamespace(input_ids=[0] * PAGE,
                                     sampling_params=types.SimpleNamespace(max_new_tokens=PAGE))
    pages, slots = capacity._need([arriving, arriving])  # the second has no request slot
    assert pages == 3 * 3  # input, output and one extra page per admitted request
    assert slots == (1 + TRACKING) + TRACKING + (1 + TRACKING)


@pytest.mark.parametrize("cache,spare", [(None, 0), ("radix", 1), ("disabled", 0)])
def test_need_counts_the_slot_admission_keeps_spare(monkeypatch, hybrid, cache, spare):
    _clip(monkeypatch)
    fresh = _req(PAGE, PAGE)
    fresh.kv = types.SimpleNamespace(holds_mamba=False, track=None)
    scheduler = _need_scheduler([], [fresh])
    if cache is not None:
        scheduler.tree_cache = _Cache(evictable=0, disable=cache == "disabled")
    capacity, _, _ = hybrid(scheduler=scheduler)
    assert capacity._need([])[1] == 1 + TRACKING + spare
    # No request to admit, no spare to keep.
    scheduler.waiting_queue.clear()
    assert capacity._need([])[1] == 0


@pytest.fixture(params=["1.0.0", "1.0.1"])
def prefill_budget(monkeypatch, request):
    native_accounting = request.param == "1.0.1"

    class PrefillBudget:
        def __init__(self, allocator, tree_cache, *, num_mixed_decode_tokens=0):
            self.allocator, self.tree_cache = allocator, tree_cache
            if native_accounting:
                self.has_state_slots = False  # No pinned device slots.
                self.pending_state_slots = 0

        def check_prefill(self, **kwargs):
            return True, kwargs.get("chunk_limit")

        def can_allocate_prefill(self, **kwargs):
            return True

        def reserve(self, extend_input_len, max_new_tokens, *, state_slots=0, **kwargs):
            if native_accounting:
                self.pending_state_slots += state_slots

    module = types.ModuleType("sglang.srt.mem_cache.prefill_budget")
    module.PrefillBudget = PrefillBudget  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    native_allocator._slot_budget_cls.cache_clear()
    yield
    native_allocator._slot_budget_cls.cache_clear()


class _Cache:
    request_mamba_only = False

    def __init__(self, evictable, disable=False):
        self.evictable = evictable
        self.disable = disable

    def supports_mamba(self):
        return True

    def mamba_evictable_size(self):
        return self.evictable


def test_admission_prices_mamba_slots_against_s(prefill_budget, hybrid):
    # A request admitted past S would fail alloc_req_slots, which a pipeline
    # cannot roll back.
    capacity, slots, _ = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    slots.alloc(1)
    budget = capacity.allocator.create_prefill_budget(_Cache(evictable=2))
    assert budget.has_state_slots
    # 3 free under S, plus 2 the prefix cache can give up, less 1 spare.
    assert budget.state_slots_fit(4)
    assert not budget.state_slots_fit(5)
    budget.reserve(PAGE, PAGE, state_slots=3)
    assert budget.pending_state_slots == 3
    assert budget.check_prefill(state_slots=1, chunk_limit=None) == (True, None)
    assert budget.check_prefill(state_slots=2, chunk_limit=None) == (False, None)
    assert not budget.state_slots_exhausted()
    budget.reserve(PAGE, PAGE, state_slots=1)
    assert budget.state_slots_exhausted()


def test_ignore_eos_admission_prices_mamba_slots_against_s(prefill_budget, hybrid):
    # Without a radix cache, an ignore_eos request is admitted through
    # can_allocate_prefill alone.
    capacity, slots, _ = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    slots.alloc(2)
    budget = capacity.allocator.create_prefill_budget(_Cache(evictable=0, disable=True))
    # 2 free under S.
    assert budget.can_allocate_prefill(paged_input=PAGE, state_slots=2)
    assert not budget.can_allocate_prefill(paged_input=PAGE, state_slots=1 + TRACKING)
    # A continuing chunk takes no new slot.
    slots.alloc(2)
    assert budget.can_allocate_prefill(paged_input=PAGE, state_slots=0)


def test_admission_keeps_a_slot_for_the_next_prefix_match(prefill_budget, hybrid):
    # init_next_round_input takes a matched request's copy-on-write slot
    # before admission prices it; SGLang asserts if none is free then.
    capacity, slots, _ = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    budget = capacity.allocator.create_prefill_budget(_Cache(evictable=0))
    budget.reserve(PAGE, PAGE, state_slots=3)
    assert budget.state_slots_exhausted()
    for _ in range(3):  # alloc_req_slots
        slots.alloc(1)
    assert slots.alloc(1) is not None  # the next round's match


def test_admission_keeps_no_spare_slot_without_a_radix_cache(prefill_budget, hybrid):
    # A disabled cache makes no copy-on-write slot; a spare would leave one
    # request waiting when S is the pool's whole size.
    capacity, slots, _ = hybrid(pp_rank=1)
    capacity.grow([0, 4], seq=1)
    capacity.apply(CapacityMarker((0, 4), 1))
    budget = capacity.allocator.create_prefill_budget(_Cache(evictable=0, disable=True))
    for _ in range(4):
        assert budget.check_prefill(state_slots=1, chunk_limit=None) == (True, None)
        budget.reserve(PAGE, PAGE, state_slots=1)
    assert budget.state_slots_exhausted()


def test_admission_counts_the_slots_set_aside_for_the_waiting_queue(prefill_budget, hybrid):
    # SGLang's group pre-allocation must not count as used while admission
    # prices the same slots.
    capacity, slots, _ = hybrid(pp_rank=1)
    capacity.grow([0, 7], seq=1)
    capacity.apply(CapacityMarker((0, 7), 1))
    slots.alloc_group_begin(3)
    budget = capacity.allocator.create_prefill_budget(_Cache(evictable=0))
    # Three requests, each a working and a tracking slot: 6 of S, 1 spare.
    for _ in range(3):
        assert budget.check_prefill(state_slots=2, chunk_limit=None) == (True, None)
        budget.reserve(PAGE, PAGE, state_slots=2)
    assert not budget.state_slots_fit(1)
    # alloc_req_slots then takes them.
    for _ in range(3):
        slots.alloc(1)
    assert len(slots.alloc(3)) == 3
    slots.alloc_group_end()


def test_a_waiting_request_grows_s_past_an_exact_fit(monkeypatch, prefill_budget, hybrid):
    # A stage that gave exactly the request's slots leaves admission one
    # short of its spare. Once that stage has slots again, the next round
    # must grow S with no new request to prompt it.
    _clip(monkeypatch)
    fresh = _req(PAGE, PAGE)
    fresh.kv = types.SimpleNamespace(holds_mamba=False, track=None)
    scheduler = _need_scheduler([], [fresh])
    scheduler.tree_cache = _Cache(evictable=0)
    capacity, _, _ = hybrid(scheduler=scheduler)
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", torch)  # the import stubbed it out
    supply = [1 + TRACKING]

    def request_workers(targets, message):
        return [{"status": "success", "held": [500, supply[0]]}]

    monkeypatch.setattr(tp_ipc_util, "request_workers", request_workers)
    capacity.apply(capacity.decide([]))
    budget = capacity.allocator.create_prefill_budget(scheduler.tree_cache)
    assert not budget.state_slots_fit(1 + TRACKING)

    supply[0] = 32
    capacity.short_until = 0.0  # the backoff ran out
    marker = capacity.decide([])
    assert marker is not None
    capacity.apply(marker)
    budget = capacity.allocator.create_prefill_budget(scheduler.tree_cache)
    assert budget.state_slots_fit(1 + TRACKING)
