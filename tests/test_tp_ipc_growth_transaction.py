# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import asyncio
import atexit
import importlib.util
import pickle
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def ipc(monkeypatch):
    import kvcached

    vmm: Any = types.ModuleType("kvcached.vmm_ops")
    vmm.kv_tensors_created = lambda *args, **kwargs: True
    vmm.prepare_map_to_kv_tensors = lambda *args, **kwargs: {"success": True}
    vmm.commit_prepared_map = lambda *args, **kwargs: {"success": True}
    vmm.abort_prepared_map = lambda *args, **kwargs: True
    vmm.has_prepared_map = lambda *args, **kwargs: False
    vmm.current_device_pci_bus_id = lambda: "0000:00:00.0"
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, vmm.__name__, vmm)
    monkeypatch.setattr(kvcached, "vmm_ops", vmm, raising=False)

    # Load fresh transaction state without replacing the module used by other tests.
    path = Path(kvcached.__file__).with_name("tp_ipc_util.py")
    spec = importlib.util.spec_from_file_location("kvcached.tp_ipc_util", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    if module._atexit_registered:
        atexit.unregister(module.stop_worker_listener_threads)
    module._listeners.clear()


def _success_response(command: str) -> dict[str, Any]:
    states = {
        "prepare_map_to_kv_tensors": "reserved",
        "commit_prepared_map": "prepared",
        "finalize_map_to_kv_tensors": "committed",
        "abort_prepared_map": "aborted",
        "orphan_map_transaction": "orphaned",
    }
    response: dict[str, Any] = {"status": "success"}
    if command in states:
        response["transaction_state"] = states[command]
    return response


@pytest.fixture
def worker_replies(ipc, monkeypatch):
    """Record the wire commands. Each case overrides just the replies it needs."""
    def install(reply=None, *, cached=True):
        if cached:
            ipc._PHYSICAL_DEVICE_ID_CACHE.update({(0, 0): "gpu-0", (0, 1): "gpu-1"})
        events: list[tuple[str, int]] = []

        async def exchange(rank, message, pp_rank=0):
            command = message["cmd"]
            events.append((command, rank))
            if reply is not None:
                response = reply(rank, command)
                if response is not None:
                    return response
            if command == "get_physical_device_id":
                return {"status": "success", "physical_device_id": f"gpu-{rank}"}
            return _success_response(command)

        monkeypatch.setattr(ipc, "_send_and_receive_message", exchange)
        return events

    return install


def test_distributed_map_reserves_per_device_and_caches_its_identity(ipc, worker_replies):
    events = worker_replies(cached=False)
    ipc.broadcast_map_to_kv_tensors(2, [0], group_id=7)
    phases = [(cmd, rank) for cmd in ("prepare_map_to_kv_tensors", "commit_prepared_map",
                                      "finalize_map_to_kv_tensors") for rank in (0, 1)]
    assert events == [("get_physical_device_id", 0), ("get_physical_device_id", 1)] + phases
    events.clear()
    ipc.broadcast_map_to_kv_tensors(2, [16], group_id=7)
    assert events == phases


def test_prepare_failure_aborts_unmapped_reservations_without_commit(ipc, worker_replies):
    def reply(rank, command):
        if command == "prepare_map_to_kv_tensors" and rank == 1:
            return {
                "status": "error",
                "message": "capacity_exhausted",
                "transaction_state": "not_prepared",
            }

    events = worker_replies(reply)
    with pytest.raises(RuntimeError, match="capacity_exhausted"):
        ipc.broadcast_map_to_kv_tensors(2, [0], group_id=7)
    assert events == [
        ("prepare_map_to_kv_tensors", 0),
        ("prepare_map_to_kv_tensors", 1),
        ("abort_prepared_map", 0),
    ]


@pytest.mark.parametrize("phase", ["prepare_map_to_kv_tensors", "commit_prepared_map"])
def test_fatal_native_state_never_becomes_recoverable_or_committed(ipc, worker_replies, phase):
    def reply(rank, command):
        if rank == 1 and command == phase:
            # A stale registry state must not overrule the native safety error.
            return {
                "status": "error", "error_type": "state_consistency",
                "transaction_state": "reserved", "message": "cleanup failed",
            }

    events = worker_replies(reply)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="cleanup failed"):
        ipc.broadcast_map_to_kv_tensors(2, [0])
    assert not {"finalize_map_to_kv_tensors", "abort_prepared_map", "orphan_map_transaction"}.intersection(
        command for command, _ in events)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError):
        ipc.raise_if_physical_growth_unresolved()


@pytest.mark.parametrize("state", ["prepared", "reserved", "orphaned"])
@pytest.mark.parametrize("quota,impossible", [(False, False), (True, False), (True, True)])
def test_prepare_failure_retains_adopted_orphan(ipc, worker_replies, state, quota, impossible):
    def reply(rank, command):
        if command == "prepare_map_to_kv_tensors":
            if rank == 0:
                return {"status": "success", "transaction_state": state}
            return {
                "status": "error",
                "message": "capacity_exhausted",
                "transaction_state": "not_prepared",
                "physical_growth": {"capacity_rejections": 1, "quota_rejections": int(quota),
                                    "quota_recovery_impossible": int(impossible)},
            }
        if command == "abort_prepared_map":
            return {"status": "success", "transaction_state": "orphaned"}

    events = worker_replies(reply)
    with pytest.raises(ipc.MapRetainedError, match="capacity_exhausted") as caught:
        ipc.broadcast_map_to_kv_tensors(2, [0], group_id=7)
    assert isinstance(caught.value, ipc.MapRetainedQuotaError) == impossible
    assert events[-1] == ("orphan_map_transaction", 0)
    assert not ipc._UNRESOLVED_PHYSICAL_GROWTH_TRANSACTIONS
    assert not any("unmap" in command for command, _ in events)


def test_unknown_prepare_blocks_later_local_growth_fail_closed(ipc, worker_replies):
    def reply(rank, command):
        if command == "prepare_map_to_kv_tensors":
            return RuntimeError("response lost")
        return {"status": "error", "message": "listener unavailable"}

    events = worker_replies(reply)
    with pytest.raises(
        ipc.MapTransactionOutcomeUnknownError,
        match="physical growth is blocked fail-closed",
    ):
        ipc.broadcast_map_to_kv_tensors(1, [0])
    assert len(ipc._UNRESOLVED_PHYSICAL_GROWTH_TRANSACTIONS) == 1
    with pytest.raises(
        ipc.MapTransactionOutcomeUnknownError,
        match="unresolved KV map transaction",
    ):
        ipc.broadcast_map_to_kv_tensors(1, [16])
    assert events.count(("prepare_map_to_kv_tensors", 0)) == 1


def test_commit_failure_retains_mapped_pages_without_online_unmap(ipc, worker_replies):
    def reply(rank, command):
        if command == "commit_prepared_map" and rank == 1:
            return {
                "status": "error",
                "message": "map failed after partial commit",
                "transaction_state": "mapped",
            }

    events = worker_replies(reply)
    with pytest.raises(ipc.MapRetainedError, match="map failed after partial commit"):
        ipc.broadcast_map_to_kv_tensors(2, [0])
    assert ("orphan_map_transaction", 0) in events
    assert ("orphan_map_transaction", 1) in events
    assert not any("unmap" in command for command, _ in events)


def test_commit_response_loss_reconciles_before_finalize(ipc, worker_replies):
    def reply(rank, command):
        if command == "commit_prepared_map" and rank == 1:
            return {"status": "error", "message": "success response lost"}
        if command == "get_map_transaction_state":
            return {"status": "success", "transaction_state": "prepared"}

    events = worker_replies(reply)
    ipc.broadcast_map_to_kv_tensors(2, [0])
    assert ("get_map_transaction_state", 1) in events
    assert events[-2:] == [
        ("finalize_map_to_kv_tensors", 0),
        ("finalize_map_to_kv_tensors", 1),
    ]


def test_physical_growth_stats_include_worker_wait_and_both_phases(ipc):
    reservation = {"targets_count": 24, "capacity_checks": 1, "required_bytes": 1024}
    rejected = {"capacity_rejections": 1, "free_bytes": 900, "headroom_bytes": 100,
                "usable_bytes": 800, "shortfall_bytes": 224}
    workers = [
        {**reservation, "reserve_us": 30, "ticket_wait_us": 4},
        {**reservation, **rejected, "reserve_us": 40, "ticket_wait_us": 6},
        {"map_us": 50, "targets_count": 24},
        {"map_us": 60, "targets_count": 24},
    ]
    counters = ipc._build_physical_growth_operation_counters(
        [0, 64], [{"physical_growth": stats} for stats in workers])
    assert counters["physical_growth_transactions_total"] == 1
    assert counters["physical_growth_worker_operations_total"] == 4
    assert counters["physical_growth_ticket_wait_us_total"] == 10
    assert counters["physical_growth_reserve_us_total"] == 70
    assert counters["physical_growth_map_us_total"] == 110
    assert counters["physical_growth_worker_targets_total"] == 96
    assert counters["physical_growth_capacity_checks_total"] == 2
    assert counters["physical_growth_capacity_rejections_total"] == 1
    assert counters["physical_growth_required_bytes_total"] == 2048
    assert counters["physical_growth_required_bytes_max"] == 1024
    assert counters["physical_growth_rejected_free_bytes_total"] == 900
    assert counters["physical_growth_rejected_headroom_bytes_max"] == 100
    assert counters["physical_growth_rejected_usable_bytes_total"] == 800
    assert counters["physical_growth_rejected_shortfall_bytes_max"] == 224


def test_orphan_can_be_adopted_across_repeated_same_payload_retries(ipc):
    registry = ipc._MapTransactionRegistry()
    registry.record_reserved("failed", 7, [64, 0])
    registry.mark_mapped("failed", 7, [64, 0])
    registry.mark_prepared("failed", 7, [64, 0])
    assert registry.mark_orphan("failed", 7, [64, 0]) == "orphaned"
    assert registry.adopt_orphan("retry", 7, [0, 64]) == "failed"
    registry.mark_prepared("retry", 7, [0, 64])
    assert registry.finalize("retry", 7, [0, 64]) == "committed"


def test_reserved_transaction_can_only_abort(ipc):
    registry = ipc._MapTransactionRegistry()
    registry.record_reserved("reserved", 7, [0])
    with pytest.raises(RuntimeError, match="cannot be orphaned"):
        registry.mark_orphan("reserved", 7, [0])
    assert registry.abort_reserved("reserved", 7, [0]) == "aborted"


def test_aborted_adopted_reservation_retains_mapping_for_another_retry(ipc):
    registry = ipc._MapTransactionRegistry(max_terminal=1)
    registry.record_reserved("original", 7, [64, 0])
    registry.mark_mapped("original", 7, [64, 0])
    registry.mark_partial("original", 7, [64, 0])
    registry.mark_prepared("original", 7, [64, 0])
    registry.mark_orphan("original", 7, [64, 0])
    owner = "original"
    for retry in ("retry-1", "retry-2"):
        assert registry.adopt_orphan(retry, 7, [0, 64]) == owner
        registry.mark_reserved_after_orphan_adoption(retry, 7, [0, 64])
        assert registry.abort_reserved(retry, 7, [0, 64]) == "orphaned"
        assert registry.abort_reserved(retry, 7, [0, 64]) == "orphaned"
        assert registry.has_live_transactions()
        owner = retry
    assert registry.adopt_orphan("complete", 7, [0, 64]) == owner
    registry.mark_reserved_after_orphan_adoption("complete", 7, [0, 64])
    registry.mark_mapped("complete", 7, [0, 64])
    registry.mark_prepared("complete", 7, [0, 64])
    assert registry.finalize("complete", 7, [0, 64]) == "committed"
    assert not registry.has_live_transactions()
    assert not registry._adopted_reservations


def test_commit_failure_preserves_adopted_mapping_after_aborting_reservation(ipc, worker_replies):
    def reply(rank, command):
        if command == "commit_prepared_map":
            return {"status": "error", "transaction_state": "reserved"}
        if command == "abort_prepared_map" and rank == 0:
            return {"status": "success", "transaction_state": "orphaned"}

    worker_replies(reply)
    with pytest.raises(ipc.MapRetainedError):
        ipc.broadcast_map_to_kv_tensors(2, [0])
    assert not ipc._UNRESOLVED_PHYSICAL_GROWTH_TRANSACTIONS


@pytest.mark.parametrize("lost", ["request", "response"])
def test_finalize_loss_reconciles_worker_bookkeeping(ipc, monkeypatch, lost):
    ipc._PHYSICAL_DEVICE_ID_CACHE.update({(0, 0): "gpu-0", (0, 1): "gpu-1"})
    registries = [ipc._MapTransactionRegistry(), ipc._MapTransactionRegistry()]
    events = []

    async def exchange(rank, message, pp_rank=0):
        command = message["cmd"]
        events.append((command, rank))
        registry = registries[rank]
        args = (message["transaction_id"], message["group_id"], message["offsets"])
        if command == "prepare_map_to_kv_tensors":
            registry.record_reserved(*args)
        elif command == "commit_prepared_map":
            registry.mark_mapped(*args)
            registry.mark_prepared(*args)
        elif command == "finalize_map_to_kv_tensors":
            if rank == 1 and events.count((command, rank)) == 1:
                if lost == "response":
                    registry.finalize(*args)
                raise ConnectionError("finalize lost")
            registry.finalize(*args)
        return {"status": "success", "transaction_state": registry.state(*args)}

    monkeypatch.setattr(ipc, "_send_and_receive_message", exchange)
    ipc.broadcast_map_to_kv_tensors(2, [0])
    assert events.count(("finalize_map_to_kv_tensors", 1)) == (2 if lost == "request" else 1)
    assert events.count(("get_map_transaction_state", 1)) == 1
    assert events.count(("finalize_map_to_kv_tensors", 0)) == 1
    assert all(not registry.has_live_transactions() for registry in registries)
    assert not ipc._UNRESOLVED_PHYSICAL_GROWTH_TRANSACTIONS


@pytest.mark.parametrize("state", ["prepared", "not_prepared", "unreachable"])
def test_unconfirmed_finalize_blocks_growth_instead_of_leaking_live_state(ipc, worker_replies, state):
    def reply(rank, command):
        if command == "finalize_map_to_kv_tensors":
            raise ConnectionError("finalize lost")
        if command == "get_map_transaction_state":
            if state == "unreachable":
                raise ConnectionError("worker unreachable")
            return {"status": "success", "transaction_state": state}

    events = worker_replies(reply)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="finalize"):
        ipc.broadcast_map_to_kv_tensors(1, [0])
    assert events.count(("finalize_map_to_kv_tensors", 0)) == (2 if state == "prepared" else 1)
    assert events.count(("prepare_map_to_kv_tensors", 0)) == 1
    assert events.count(("commit_prepared_map", 0)) == 1
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError):
        ipc.raise_if_physical_growth_unresolved()


@pytest.mark.parametrize("phase", ["prepare_map_to_kv_tensors", "commit_prepared_map"])
def test_transient_state_query_failure_retries_only_unknown_rank(ipc, worker_replies, phase):
    def reply(rank, command):
        if command == phase and rank == 1:
            raise ConnectionError("response lost")
        if command == "get_map_transaction_state":
            if events.count((command, rank)) == 1:
                raise ConnectionError("query response lost")
            return _success_response(phase)

    events = worker_replies(reply)
    ipc.broadcast_map_to_kv_tensors(2, [0])
    assert events.count(("get_map_transaction_state", 1)) == 2
    assert ("get_map_transaction_state", 0) not in events
    assert events.count((phase, 1)) == 1
    assert not ipc._UNRESOLVED_PHYSICAL_GROWTH_TRANSACTIONS
    assert events[-1] == ("finalize_map_to_kv_tensors", 1)


@pytest.mark.parametrize("phase", ["prepare_map_to_kv_tensors", "commit_prepared_map"])
def test_unreconciled_outcome_is_terminal_without_cleanup_or_retry(ipc, worker_replies, phase):
    def reply(rank, command):
        if (command == phase and rank == 1) or command == "get_map_transaction_state":
            raise ConnectionError("listener unavailable")

    events = worker_replies(reply)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="restart"):
        ipc.broadcast_map_to_kv_tensors(2, [0], group_id=7)
    assert events.count(("get_map_transaction_state", 1)) == 2
    assert not any(
        "unmap" in cmd or cmd in {"abort_prepared_map", "orphan_map_transaction"}
        for cmd, _ in events
    )
    calls = len(events)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError):
        ipc.broadcast_map_to_kv_tensors(2, [16], group_id=8)
    assert len(events) == calls
    assert issubclass(ipc.MapTransactionOutcomeUnknownError, ipc.StateConsistencyError)


@pytest.mark.parametrize("cleanup", ["abort_prepared_map", "orphan_map_transaction"])
def test_unconfirmed_cleanup_latches_terminal_failure(ipc, worker_replies, cleanup):
    def reply(rank, command):
        if command == "prepare_map_to_kv_tensors" and rank == 1:
            return {"status": "error", "transaction_state": "not_prepared"}
        if command == "prepare_map_to_kv_tensors" and cleanup == "orphan_map_transaction":
            return {"status": "success", "transaction_state": "prepared"}
        if command == cleanup:
            raise ConnectionError("cleanup response lost")

    worker_replies(reply)
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="cleanup"):
        ipc.broadcast_map_to_kv_tensors(2, [0])
    with pytest.raises(ipc.MapTransactionOutcomeUnknownError, match="cleanup"):
        ipc.raise_if_physical_growth_unresolved()


def test_state_queries_have_a_deadline_and_cancel_stalled_reads(ipc, monkeypatch):
    cancelled = []

    async def exchange(rank, message, pp_rank=0):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(rank)

    monkeypatch.setattr(ipc, "_send_and_receive_message", exchange)
    monkeypatch.setattr(ipc, "IPC_TIMEOUT_S", 0.01)
    states, failures = asyncio.run(ipc._reconcile_map_transaction_states(
        [(0, 0)], [ConnectionError("lost")], [0], 0, "stalled"
    ))
    assert states == {}
    assert len(failures) == 1
    assert cancelled == [0, 0]


def test_readiness_timeout_cancels_stalled_exchange(ipc, monkeypatch):
    cancelled = []

    async def stalled(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(ipc, "_broadcast_kv_tensors_created", stalled)
    with pytest.raises(asyncio.TimeoutError):
        ipc.broadcast_kv_tensors_created(2, timeout_s=0.01)
    assert cancelled == [True]


@pytest.mark.parametrize("bad_payload", [b"", b"\x00", b"\x00" * 4, None])
def test_listener_survives_malformed_first_message(ipc, monkeypatch, tmp_path, bad_payload):
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch, "cuda", types.SimpleNamespace(
        current_device=lambda: 0, set_device=lambda device: None,
    ), raising=False)

    def wire(message):
        payload = pickle.dumps(message)
        return len(payload).to_bytes(4, "big") + payload

    class Connection:
        def __init__(self, data):
            self.data = data
            self.response = None
            self.closed = False

        def recv(self, size):
            chunk, self.data = self.data[:size], self.data[size:]
            return chunk

        def sendall(self, data):
            self.response = pickle.loads(data[4:])

        def close(self):
            self.closed = True

    bad = Connection(wire([]) if bad_payload is None else bad_payload)
    good = Connection(wire({"cmd": "get_physical_device_id"}))
    server = Mock(spec=["bind", "listen", "accept"])
    server.accept.side_effect = [(bad, None), (good, None)]
    thread_factory = Mock()

    monkeypatch.setattr(ipc, "SOCKET_DIR", str(tmp_path))
    monkeypatch.setattr(ipc.socket, "AF_UNIX", 1, raising=False)
    monkeypatch.setattr(ipc.socket, "socket", lambda *args: server)
    monkeypatch.setattr(ipc.threading, "Thread", thread_factory)
    ipc.start_worker_listener_thread(0)
    with pytest.raises(StopIteration):
        thread_factory.call_args.kwargs["target"]()
    assert bad.response is not None
    assert bad.response["status"] == "error"
    assert "transaction_state" not in bad.response
    assert good.response == {
        "status": "success", "physical_device_id": "0000:00:00.0",
    }
    assert bad.closed and good.closed
