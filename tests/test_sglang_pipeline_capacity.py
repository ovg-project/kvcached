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
from test_sglang_native_allocator import PAGE, extend, make, sglang_utils  # noqa: F401
from test_tp_ipc_pp_fanout import _import_tp_ipc_util

from kvcached.integration.sglang.native_allocator import PipelineNativeAllocatorMixin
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

    assert capacity.grow(8, seq=1) == 8
    capacity.apply(CapacityMarker(6, seq=1))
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
    import kvcached.integration.sglang.native_allocator as native_allocator

    def no_verdict(local):
        raise AssertionError("a pipeline stage reduced a decode verdict")

    monkeypatch.setattr(native_allocator, "_sglang_group_capacity_miss", no_verdict)
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow(6, seq=1)
    capacity.apply(CapacityMarker(6, seq=1))
    extend(allocator, [0, 0, 0, 0], [PAGE] * 4)
    assert allocator.check_decode_capacity(num_tokens=2 * PAGE, tree_cache=None)
    lens = [PAGE + 1] * 2
    assert len(allocator.alloc_decode(lens, lens, None)) == 2
    assert len(manager.live) == 6  # the native list backed it
    assert not allocator.check_decode_capacity(num_tokens=PAGE, tree_cache=None)


def test_a_rank_keeps_what_it_reported_until_the_marker_covers_it():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow(6, seq=1)
    capacity.apply(CapacityMarker(6, seq=1))
    # Rank 0 asked for 10 pages for a later round; an older marker arrives.
    assert capacity.grow(10, seq=2) == 10
    capacity.apply(CapacityMarker(6, seq=1))
    assert len(manager.live) == 10
    capacity.apply(CapacityMarker(10, seq=2))
    assert allocator.available_size() == 10 * PAGE
    # A lower K releases the pages above it and above what is in use.
    extend(allocator, [0], [3 * PAGE])
    capacity.apply(CapacityMarker(4, seq=3))
    assert len(manager.live) == 4
    assert allocator.available_size() == PAGE


def test_clear_drops_capacity_on_every_rank():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow(6, seq=1)
    capacity.apply(CapacityMarker(6, seq=1))
    allocator.clear()
    assert capacity.k == 0
    assert manager.live == set()  # the idle pool returns every page
    assert allocator.available_size() == 0


def test_a_grow_waits_for_a_clear_in_progress():
    # A lagging stage may still flush when rank 0 grows for the next round.
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow(6, seq=1)
    capacity.apply(CapacityMarker(6, seq=1))
    replies: List[int] = []
    grower = threading.Thread(target=lambda: replies.append(capacity.grow(8, seq=2)))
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
    assert replies == [8]
    assert len(manager.live) == 8
    capacity.apply(CapacityMarker(8, seq=2))
    assert allocator.available_size() == 8 * PAGE


def test_rank_zero_takes_the_smallest_count_any_rank_reached(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    sent: List[Any] = []

    def request_workers(targets, message):
        sent.append((targets, message))
        return [{"status": "success", "held": 20}, {"status": "success", "held": 50}]

    monkeypatch.setattr(tp_ipc_util, "request_workers", request_workers)
    capacity, allocator, manager = _capacity(tp_size=2, scheduler=WAITING)
    monkeypatch.setattr(capacity, "_need_pages", lambda reqs: 40)
    marker = capacity.decide([])
    goal = 40 + pc._slack(40)
    assert sent == [([(0, 1), (1, 0), (1, 1)], {"cmd": pc.GROW_CMD, "target": goal, "seq": 1})]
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
    capacity.grow(200, seq=1)
    capacity.apply(CapacityMarker(200, seq=1))
    need = 200 - 2 * pc._slack(200)
    monkeypatch.setattr(capacity, "_need_pages", lambda reqs: need)
    assert capacity.decide([]) is None  # within the gap: K stays
    need = 10
    assert capacity.decide([]).k == 10 + pc._slack(10)


def _shrinking(capacity, manager, excess_pages, blocks_per_page=2):
    manager.page_size, manager.block_mem_size = blocks_per_page, 1
    manager.shrink_excess_pages = lambda: excess_pages


def test_a_shrink_returns_the_surplus_before_it_evicts():
    capacity, allocator, manager = _capacity(pp_rank=1)
    capacity.grow(20, seq=1)
    capacity.apply(CapacityMarker(20, seq=1))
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
    capacity.grow(10, seq=1)
    capacity.apply(CapacityMarker(10, seq=1))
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
    reclaimer: Any = types.SimpleNamespace(swa=False, manager=manager, shrink_tokens=lambda: 50)
    monkeypatch.setattr(capacity, "shrink_evict_tokens", lambda: 8)
    monkeypatch.setattr(capacity, "shrink_cap", lambda: 30)
    # Without a group the local vote stands.
    assert patches._agreed_shrink_tokens([reclaimer], [], None, capacity) == [8, 0, 0, -30]
    assert patches._agreed_shrink_tokens([reclaimer], []) == [50, 0, 0]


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
    assert capacity._need_pages([arriving, arriving]) == 4 + 4 + 3  # the second has no slot


@pytest.mark.parametrize("ignore_eos,pages", [(False, 2 + 1), (True, 3 + 1)])
def test_running_requests_reserve_what_sglangs_admission_does(monkeypatch, ignore_eos, pages):
    # PrefillAdder reserves a running request's remaining output times
    # new_token_ratio, or all of it when the request ignores EOS.
    _clip(monkeypatch)
    running = _req(8, 4 * PAGE, output=PAGE, ignore_eos=ignore_eos)  # 3 pages left
    capacity, _, _ = _capacity(scheduler=_need_scheduler([running], ratio=0.5))
    assert capacity._need_pages([]) == pages


def test_marker_survives_the_pickled_request_stream():
    marker = pickle.loads(pickle.dumps(CapacityMarker(7, 3)))
    assert (marker.k, marker.seq) == (7, 3)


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
    marker = CapacityMarker(5, 1)
    monkeypatch.setattr(capacity, "decide", lambda reqs: marker)
    pc._patch_request_stream(capacity)
    # Rank 0 appends the marker to the requests it pulls ...
    assert Receiver()._pull_raw_reqs() == ["req", marker]
    # ... every rank applies it when the requests arrive ...
    capacity.grow(5, seq=1)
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
