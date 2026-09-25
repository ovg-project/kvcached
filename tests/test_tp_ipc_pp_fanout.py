# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib
import sys
import types
from importlib.machinery import ModuleSpec
from typing import Any

import pytest


def _import_tp_ipc_util(monkeypatch):
    torch = types.ModuleType("torch")
    torch.__spec__ = ModuleSpec("torch", loader=None)
    monkeypatch.setitem(sys.modules, "torch", torch)

    vmm_ops: Any = types.ModuleType("kvcached.vmm_ops")
    vmm_ops.__spec__ = ModuleSpec(vmm_ops.__name__, loader=None)
    vmm_ops.kv_tensors_created = lambda group_id=0: True
    vmm_ops.map_to_kv_tensors = lambda offsets, group_id=0: True
    vmm_ops.unmap_from_kv_tensors = lambda offsets, group_id=0: True
    monkeypatch.setitem(sys.modules, vmm_ops.__name__, vmm_ops)

    import kvcached

    monkeypatch.setattr(kvcached, "vmm_ops", vmm_ops, raising=False)
    return importlib.reload(importlib.import_module("kvcached.tp_ipc_util"))


def test_target_pp_ranks_uses_single_explicit_stage(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PP_SIZE", "4")

    assert list(tp_ipc_util._target_pp_ranks(2)) == [2]


def test_target_pp_ranks_expands_coordinator_marker(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PP_SIZE", "3")

    assert list(tp_ipc_util._target_pp_ranks(-1)) == [0, 1, 2]


def test_broadcast_map_fans_out_to_all_pp_stages(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)
    calls = []

    async def fake_send(rank, message, pp_rank=0):
        calls.append((pp_rank, rank, message))
        status = "reserved" if message["cmd"] == "prepare_map_to_kv_tensors" else "committed"
        return {"status": status, "transaction_id": message["transaction_id"]}

    monkeypatch.setenv("KVCACHED_PP_SIZE", "2")
    monkeypatch.setattr(tp_ipc_util, "_send_and_receive_message", fake_send)
    tp_ipc_util.broadcast_map_to_kv_tensors(3, [7, 11], pp_rank=-1)
    assert [(msg["cmd"], pp, rank) for pp, rank, msg in calls] == [
        (cmd, pp, rank) for cmd in ("prepare_map_to_kv_tensors", "commit_prepared_map")
        for pp in range(2) for rank in range(3)
    ]
    assert len({msg["transaction_id"] for _, _, msg in calls}) == 1


def test_broadcast_error_reports_pp_and_rank(monkeypatch):
    tp_ipc_util = _import_tp_ipc_util(monkeypatch)

    async def fake_send(rank, message, pp_rank=0):
        if pp_rank == 1 and rank == 0:
            return {"status": "error", "message": "boom"}
        return {"status": "success", "created": True}

    monkeypatch.setenv("KVCACHED_PP_SIZE", "2")
    monkeypatch.setattr(tp_ipc_util, "_send_and_receive_message", fake_send)

    with pytest.raises(RuntimeError, match="pp1/rank0"):
        asyncio.run(
            tp_ipc_util._broadcast_kv_tensors_created(2, pp_rank=-1)
        )


@pytest.mark.parametrize("layers", [(8, 16), (16, 8)])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("buffers", [1, 2])
def test_uneven_pp_maps_and_retires_the_same_logical_pages(
    monkeypatch, layers, contiguous, buffers
):
    ipc = _import_tp_ipc_util(monkeypatch)
    page = 2 * 1024 * 1024
    strides = [page * n * buffers if contiguous else page for n in layers]
    resident = [{0}, {0}]
    prepared = {}
    calls = []

    async def send(rank, message, pp_rank=0):
        assert rank == 0
        monkeypatch.setattr(ipc.vmm_ops, "kv_mapping_page_size",
                            lambda group_id=0: strides[pp_rank], raising=False)
        command = message["cmd"]
        calls.append((pp_rank, command))
        if command in ("prepare_map_to_kv_tensors", "prepare_unmap_from_kv_tensors"):
            assert message["group_id"] == 3
            offsets = ipc._worker_offsets(message, 3)
            assert offsets == [strides[pp_rank], 2 * strides[pp_rank]]
            prepared[pp_rank] = offsets
            if command == "prepare_map_to_kv_tensors":
                assert not message.get("commit")
                return {"status": "reserved", "transaction_id": message["transaction_id"]}
            return {"status": "prepared"}
        if command == "commit_prepared_map":
            resident[pp_rank].update(prepared.pop(pp_rank))
            return {"status": "committed", "transaction_id": message["transaction_id"]}
        assert command == "commit_unmap_from_kv_tensors"
        resident[pp_rank].difference_update(prepared.pop(pp_rank))
        return {"status": "committed"}

    monkeypatch.setenv("KVCACHED_PP_SIZE", "2")
    monkeypatch.setattr(ipc, "_send_and_receive_message", send)
    offsets = [strides[0], 2 * strides[0]]
    asyncio.run(ipc._broadcast_map_to_kv_tensors(
        1, offsets, pp_rank=-1, group_id=3, offset_stride=strides[0]))
    assert resident == [{0, strides[0], 2 * strides[0]},
                        {0, strides[1], 2 * strides[1]}]
    asyncio.run(ipc._broadcast_unmap_from_kv_tensors(
        1, offsets, pp_rank=-1, group_id=3, offset_stride=strides[0]))
    assert resident == [{0}, {0}]
    assert calls[-2:] == [(0, "commit_unmap_from_kv_tensors"),
                         (1, "commit_unmap_from_kv_tensors")]


@pytest.mark.parametrize("abort", ["aborted", "error"])
@pytest.mark.parametrize("capacity", [True, False])
def test_prepare_rejection_aborts_only_reserved_peers(monkeypatch, abort, capacity):
    from kvcached.errors import StateConsistencyError

    ipc = _import_tp_ipc_util(monkeypatch)
    calls = []

    async def send(rank, message, pp_rank):
        cmd = message["cmd"]
        calls.append((pp_rank, cmd))
        status = abort
        if cmd == "prepare_map_to_kv_tensors":
            status = "rejected" if pp_rank == 0 else "reserved"
        return {"status": status, "transaction_id": message["transaction_id"],
                "capacity_rejected": capacity and status == "rejected"}

    monkeypatch.setenv("KVCACHED_PP_SIZE", "2")
    monkeypatch.setattr(ipc, "_send_and_receive_message", send)
    with pytest.raises(RuntimeError) as error:
        ipc.broadcast_map_to_kv_tensors(1, [0, 32], pp_rank=-1, offset_stride=32)
    assert isinstance(error.value, StateConsistencyError) == (abort == "error")
    assert isinstance(error.value, ipc.CapacityRejected) == (capacity and abort == "aborted")
    assert calls == [(0, "prepare_map_to_kv_tensors"), (1, "prepare_map_to_kv_tensors"),
                     (1, "abort_prepared_map")]


@pytest.mark.parametrize("stride, offsets", [(0, [0]), (-1, [0]), (32, [16]),
                                            (32, [-32])])
def test_worker_rejects_invalid_offset_geometry(monkeypatch, stride, offsets):
    ipc = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setattr(ipc.vmm_ops, "kv_mapping_page_size",
                        lambda group_id=0: 64, raising=False)
    with pytest.raises(ValueError, match="offset"):
        ipc._worker_offsets({"offset_stride": stride, "offsets": offsets}, 0)


def test_capacity_rejection_survives_lost_reply(monkeypatch):
    ipc = _import_tp_ipc_util(monkeypatch)
    records = ipc._MapTransactions()
    calls = []

    def prepare(*args, **kwargs):
        calls.append(args)
        return {"success": False, "capacity_rejections": 1}

    async def send(rank, message, pp_rank):
        result = records.dispatch(message, 0)
        if message["cmd"] == "prepare_map_to_kv_tensors":
            raise OSError("lost reply")
        assert message["cmd"] == "get_map_transaction_state"
        return result

    monkeypatch.setattr(ipc.vmm_ops, "prepare_map_to_kv_tensors", prepare, raising=False)
    monkeypatch.setattr(ipc, "_send_and_receive_message", send)
    with pytest.raises(ipc.CapacityRejected):
        ipc.broadcast_map_to_kv_tensors(1, [0])
    assert len(calls) == 1


def test_peer_release_during_rollback_publication_is_not_absorbed(monkeypatch, tmp_path):
    import fcntl
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ipc = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(ipc, "_PHYSICAL_DEVICE_ID_CACHE", {(0, 0): "card"})
    clock = [1.0]
    monkeypatch.setattr(ipc, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    retry = ipc.GrowthRetry(1, 0)
    for _ in range(5):
        retry.reject(retry.epoch(), [(0, 0)])

    publishing, competing = threading.Event(), threading.Event()
    replace, flock = os.replace, fcntl.flock

    def before_replace(src, dst):
        if not publishing.is_set():
            publishing.set()
            assert competing.wait(5)
        replace(src, dst)

    finished = threading.Event()

    def acquire(fd, mode):
        assert mode & fcntl.LOCK_NB
        try:
            flock(fd, mode)
        except BlockingIOError:
            competing.set()
            raise

    def yield_to_publisher(_):
        assert finished.wait(5)

    ipc.time.sleep = yield_to_publisher
    monkeypatch.setattr(os, "replace", before_replace)
    monkeypatch.setattr(fcntl, "flock", acquire)
    with ThreadPoolExecutor(max_workers=2) as workers:
        own = workers.submit(ipc.notify_physical_growth_capacity_changed, 1, rollback=retry.window)
        assert publishing.wait(5)
        other = workers.submit(ipc.notify_physical_growth_capacity_changed, 1)
        own.result(timeout=5)
        finished.set()
        other.result(timeout=5)
    clock[0] += 0.012
    assert not retry.blocked()


def test_competing_rollbacks_cannot_reset_each_others_backoff(monkeypatch, tmp_path):
    ipc = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(ipc, "_PHYSICAL_DEVICE_ID_CACHE", {(0, 0): "shared"})
    clock = [10.0]
    monkeypatch.setattr(ipc, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    pools = [ipc.GrowthRetry(1, 0), ipc.GrowthRetry(1, 0)]

    def miss(pool):
        # The second page fails, then the first page is returned.
        pool.reject(pool.epoch(), [(0, 0)])
        ipc.notify_physical_growth_capacity_changed(1, rollback=pool.window)

    for pool in pools:
        for _ in range(3):
            pool.reject(pool.epoch(), [(0, 0)])
        miss(pool)
    clock[0] += 0.012
    assert not pools[0].blocked()  # The peer's first hint still wakes us.
    miss(pools[0])
    clock[0] += 0.012
    assert not pools[1].blocked()
    miss(pools[1])
    clock[0] += 0.012
    assert all(pool.blocked() for pool in pools)
    clock[0] += 0.05
    assert not pools[0].blocked()  # Its previous 80 ms window expired.
    assert pools[1].blocked()  # No new hint, so wait for the 160 ms timer.
    clock[0] += 0.11
    assert not pools[1].blocked()


def test_busy_publisher_cannot_block_unmap(monkeypatch, tmp_path):
    import fcntl

    ipc = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(ipc, "_PHYSICAL_DEVICE_ID_CACHE", {(0, 0): "card"})
    attempts = []

    def busy(fd, mode):
        assert mode & fcntl.LOCK_NB
        attempts.append(mode)
        assert len(attempts) <= 3
        raise BlockingIOError

    monkeypatch.setattr(fcntl, "flock", busy)
    before = ipc.physical_growth_capacity_epoch(1)
    ipc.notify_physical_growth_capacity_changed(1)
    assert len(attempts) == 3
    assert ipc.physical_growth_capacity_epoch(1) == before
    assert all(p.suffix == ".lock" for p in tmp_path.iterdir())


def test_capacity_wakeup_overlapping_groups_and_timer_fallback(monkeypatch, tmp_path):
    ipc = _import_tp_ipc_util(monkeypatch)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("KVCACHED_PP_SIZE", "3")
    clock = [10.0]
    monkeypatch.setattr(ipc, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    async def ready(rank, message, pp_rank):
        assert message["cmd"] == "kv_tensors_created"
        return {"status": "success", "created": True, "physical_device": str(pp_rank + rank)}

    monkeypatch.setattr(ipc, "_send_and_receive_message", ready)
    assert ipc.broadcast_kv_tensors_created(2, pp_rank=-1)
    waiter = ipc.GrowthRetry(2, 0)
    for _ in range(4):
        waiter.reject(waiter.epoch(), [(0, 1)])
    ipc.notify_physical_growth_capacity_changed(1, 0)
    clock[0] += 0.012
    assert waiter.blocked()
    ipc.notify_physical_growth_capacity_changed(2, 1)
    clock[0] += 0.012
    assert not waiter.blocked()

    # A rollback must not swallow an earlier release by another pool.
    for _ in range(4):
        waiter.reject(waiter.epoch(), [(0, 1)])
    ipc.notify_physical_growth_capacity_changed(2, 1)
    ipc.notify_physical_growth_capacity_changed(2, 0, rollback=waiter.window)
    clock[0] += 0.012
    assert not waiter.blocked()

    # Losing the signal directory must not fail a completed unmap or
    # permanently suppress the next probe.
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path / "missing"))
    waiter.reject(waiter.epoch(), [(0, 1)])
    ipc.notify_physical_growth_capacity_changed(2, 1)
    assert waiter.blocked()
    clock[0] += 1.1
    assert not waiter.blocked()
