# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import logging
import sys
import threading
import types
from typing import List

import pytest

if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
    sys.modules.setdefault("torch", types.ModuleType("torch"))


def _load_manager_class():
    fake_module = types.ModuleType("kvcached.vmm_ops")
    setattr(fake_module, "PageAllocator", object)
    setattr(
        fake_module,
        "InternalPage",
        types.SimpleNamespace(
            get_num_blocks=lambda page_size, block_mem_size: page_size // block_mem_size,
            get_block_range=lambda page_id, page_size, block_mem_size: (
                (page_id * page_size + block_mem_size - 1) // block_mem_size,
                (page_id + 1) * page_size // block_mem_size),
        ),
    )
    setattr(fake_module, "kv_tensors_created", lambda *args, **kwargs: True)
    setattr(fake_module, "map_to_kv_tensors", lambda *args, **kwargs: True)
    setattr(fake_module, "unmap_from_kv_tensors", lambda *args, **kwargs: True)
    previous = sys.modules.get("kvcached.vmm_ops")
    sys.modules["kvcached.vmm_ops"] = fake_module
    sys.modules.pop("kvcached.kv_cache_manager", None)
    try:
        from kvcached.kv_cache_manager import KVCacheManager

        return KVCacheManager
    finally:
        if previous is None:
            sys.modules.pop("kvcached.vmm_ops", None)
        else:
            sys.modules["kvcached.vmm_ops"] = previous


KVCacheManager = _load_manager_class()


class FakeAllocator:
    def __init__(
        self,
        *,
        page_size: int,
        total_pages: int = 16,
        inuse_pages: int = 0,
        reserved_pages: int = 0,
    ):
        self.page_size = page_size
        self.total_pages = total_pages
        self.inuse_pages = inuse_pages
        self.reserved_pages = reserved_pages
        self.resize_calls: list[int] = []
        # What the native resize watcher reports: the last kvctl quota it
        # observed, kept until a new one lands, or -1 before the first.
        self.resize_target = -1

    def get_resize_target(self):
        return self.resize_target

    def get_num_free_pages(self):
        return max(0, self.total_pages - self.inuse_pages)

    def get_num_total_pages(self):
        return self.total_pages

    def get_num_reserved_pages(self):
        return self.reserved_pages

    def get_avail_physical_pages(self):
        return self.get_num_free_pages()

    def resize(self, new_mem_size):
        target_pages = new_mem_size // self.page_size
        self.resize_calls.append(target_pages)
        if target_pages < self.inuse_pages:
            return False
        self.total_pages = target_pages
        self.reserved_pages = min(
            self.reserved_pages,
            max(0, target_pages - self.inuse_pages),
        )
        return True

    def get_page_state(self):
        free_pages = max(0, self.total_pages - self.inuse_pages)
        return {
            "total_pages": self.total_pages,
            "free_pages": free_pages,
            "inuse_pages": self.inuse_pages,
            "reserved_pages": self.reserved_pages,
        }


def _manager(*, inuse_pages: int = 0, reserved_pages: int = 0):
    manager = object.__new__(KVCacheManager)
    manager.page_size = 2 * 1024 * 1024
    manager.num_layers = 2
    manager.num_kv_buffers = 2
    manager.mem_size = manager.page_size * 16
    manager.num_blocks = 16
    manager.group_id = 0
    manager._pool_name = "unified"
    manager._memory_limit_bytes = None
    manager._memory_limit_effective_bytes = None
    manager._memory_limit_revision = -1
    manager.page_allocator = FakeAllocator(
        page_size=manager.page_size,
        total_pages=16,
        inuse_pages=inuse_pages,
        reserved_pages=reserved_pages,
    )
    manager._lock = threading.RLock()
    manager._wait_post_init = lambda: None
    manager.num_avail_blocks = 0
    manager.reserved_blocks = []
    manager.in_shrink = False
    manager.target_num_pages = None
    manager.block_mem_size = manager.page_size
    manager.avail_pages = {}
    manager.full_pages = {}
    manager._get_num_alloced_blocks = lambda: manager.page_allocator.inuse_pages
    manager._avail_physical_pages_cache = None
    manager._avail_physical_pages_ts = 0.0
    return manager


def _kvctl_limit(manager, pages):
    manager.page_allocator.resize_target = pages * manager.page_size


def _allocate(manager):
    # alloc() applies the published quota before it touches a page. Zero
    # blocks keeps the fake, which has no pages to hand out, on that path.
    assert manager.alloc(0) == []


class NativeControlFake:
    """Constructed frontend/engine tests; native concurrency is tested in C++."""

    def __init__(self, manager):
        bundle = manager._memory_limit_page_bundle_bytes()
        self.states = {
            gpu: dict(status="unpublished", convergence="unpublished", generation=42,
                      revision=0, limit_revision=0, published=False, pool_slot=0, pool_owner=123,
                      pool_target_bytes=16 * bundle, pool_capacity_bytes=16 * bundle,
                      page_bundle_bytes=bundle, can_shrink=True, ready=True,
                      expected_participants=2, registered_participants=1)
            for gpu in ("gpu-a", "gpu-b")
        }
        self.acks = []
        self.fail_gpu = None

    def query_instance_control(self, path, instance, slot=None):
        return dict(self.states[path])

    observe_instance_control = query_instance_control

    def publish_instance_controls(self, path, instance, generation, revision, **fields):
        if "limit_bytes" in fields:
            result = self.publish_instance_control(
                path, instance, fields.pop("limit_bytes"), generation, revision)
            assert result["status"] == "accepted"
        else:
            state = self.states[path]
            state["revision"] = state["revision"] + 1 if revision is None else revision
        self.states[path].update(fields)
        return dict(self.states[path], status="accepted")

    def publish_instance_control(self, path, instance, limit, generation, revision):
        if path == self.fail_gpu:
            raise RuntimeError("injected publication failure")
        state = self.states[path]
        if generation != state["generation"]:
            return dict(state, status="instance_changed")
        if revision is not None and state["published"]:
            if revision < state["revision"]:
                return dict(state, status="stale")
            if revision == state["revision"]:
                same_max = revision == state["limit_revision"] and limit == state["limit_bytes"]
                return dict(state, status="idempotent" if same_max else "conflict")
        revision = state["revision"] + 1 if revision is None else revision
        bundle = state["page_bundle_bytes"]
        state.update(status="pending", convergence="pending", revision=revision, limit_revision=revision,
                     published=True, limit_bytes=limit,
                     pool_target_bytes=min(limit // bundle * bundle, state["pool_capacity_bytes"]))
        return dict(state, status="accepted")

    def fail_instance_control(self, path, instance, slot, owner, generation, revision,
                              retained_quota=False):
        state = self.states[path]
        if (slot, owner, generation, revision) != tuple(
                state[key] for key in ("pool_slot", "pool_owner", "generation", "limit_revision")):
            return False
        state.update(status="failed", convergence="failed", failed=1,
                     failure_reason=("retained_mapping_exceeds_limit" if retained_quota
                                     else "quarantined_pages_prevent_resize"))
        return True

    def local_instance_control(self, group_id):
        return dict(self.states["gpu-a"])

    def acknowledge_instance_control(self, group_id, revision):
        self.acks.append(revision)
        return revision == self.states["gpu-a"]["limit_revision"]


@pytest.fixture
def controls(monkeypatch):
    import kvcached
    from kvcached import control
    from kvcached.runtime_control import RuntimeControl

    manager = _manager()
    native = NativeControlFake(manager)
    monkeypatch.setattr(kvcached, "_C", native, raising=False)
    monkeypatch.setattr(control.glob, "glob", lambda pattern: list(native.states))
    runtime = object.__new__(RuntimeControl)
    runtime.manager = manager
    runtime.worker_ipc = False
    runtime.sources = (dict(native.states["gpu-a"], gpu="gpu-a", instance="model"),)
    runtime.current = ()
    runtime.executing = ()
    runtime.last_poll = 0.0
    manager._runtime_control = runtime
    return manager, native, control


@pytest.mark.parametrize("balance, sampled, expected", [(-4, True, -1), (12, True, 3), (12, False, None)])
def test_exact_retry_samples_and_prices_colocated_workers(controls, monkeypatch, balance, sampled, expected):
    from kvcached import tp_ipc_util

    manager, native, _ = controls
    manager.world_size, manager.pp_rank, manager.group_id = 2, 0, 0
    runtime = manager._runtime_control
    first = runtime.sources[0]
    runtime.sources = (first, dict(first, pool_slot=1))
    state = native.states["gpu-a"]
    state.update(signed_available_bytes=-100, page_bundle_bytes=2)
    runtime.poll(force=True)

    def refresh(tp_size, pp_rank, group_id, *, refresh_capacity, expected_sources):
        assert expected_sources == runtime.sources
        assert (tp_size, pp_rank, group_id, refresh_capacity) == (2, 0, 0, True)
        state["signed_available_bytes"] = balance
        return [dict(runtime.sources[0], capacity_refreshed=False),
                dict(runtime.sources[1], capacity_refreshed=sampled)]

    monkeypatch.setattr(tp_ipc_util, "control_workers", refresh)
    assert runtime.exact_retry_headroom() == expected


def test_exact_retry_detects_worker_replacement_during_final_poll(controls, monkeypatch):
    from kvcached import tp_ipc_util
    from kvcached.errors import StateConsistencyError
    from kvcached.lifecycle import LifecyclePhase, LifecycleState

    manager, native, _ = controls
    manager._lifecycle = LifecycleState("worker-replacement")
    manager._lifecycle.mark_ready()
    manager.world_size, manager.pp_rank, manager.group_id = 1, 0, 0
    runtime = manager._runtime_control

    def refresh(*args, **kwargs):
        native.states["gpu-a"]["pool_owner"] += 1
        return [dict(runtime.sources[0], capacity_refreshed=True)]

    monkeypatch.setattr(tp_ipc_util, "control_workers", refresh)
    with pytest.raises(StateConsistencyError, match="participant changed"):
        runtime.exact_retry_headroom()
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    with pytest.raises(StateConsistencyError, match="participant changed"):
        manager.wait_ready()


def test_exact_refresh_keeps_reported_ledger_loss_when_another_worker_times_out(monkeypatch):
    from kvcached import tp_ipc_util
    from kvcached.errors import StateConsistencyError

    async def reply(rank, message, stage):
        if rank == 0:
            raise TimeoutError("temporary worker timeout")
        return {"status": "error", "error_type": "state_consistency", "message": "ledger replaced"}

    monkeypatch.setattr(tp_ipc_util, "_send_and_receive_message", reply)
    with pytest.raises(StateConsistencyError, match="ledger replaced"):
        tp_ipc_util.control_workers(2, 0, 0, refresh_capacity=True)


@pytest.mark.parametrize("changed", [True, False])
def test_exact_refresh_checks_successful_sibling_before_timeout(controls, monkeypatch, changed):
    from kvcached import tp_ipc_util
    from kvcached.errors import StateConsistencyError
    from kvcached.lifecycle import LifecyclePhase, LifecycleState

    manager, _, _ = controls
    manager._lifecycle = LifecycleState("mixed-refresh")
    manager._lifecycle.mark_ready()
    manager.world_size, manager.pp_rank, manager.group_id = 2, 0, 0
    runtime = manager._runtime_control
    runtime.sources = tuple(dict(runtime.sources[0], pp_rank=0, rank=rank) for rank in range(2))

    async def reply(rank, message, stage):
        if rank == 0:
            raise TimeoutError("temporary worker timeout")
        worker = dict(runtime.sources[rank])
        if changed:
            worker["generation"] += 1
        return {"status": "success", "control": worker}

    monkeypatch.setattr(tp_ipc_util, "_send_and_receive_message", reply)
    if changed:
        with pytest.raises(StateConsistencyError, match="participant changed"):
            runtime.exact_retry_headroom()
        assert manager.lifecycle_phase is LifecyclePhase.FAILED
    else:
        with pytest.raises(RuntimeError, match="temporary worker timeout"):
            runtime.exact_retry_headroom()
        assert manager.lifecycle_phase is LifecyclePhase.READY


def test_cli_api_same_value_is_a_new_native_publication(controls, capsys):
    from kvcached.cli.utils import update_kv_cache_limit

    manager, native, control = controls
    size = manager._memory_limit_page_bundle_bytes() * 4
    first = update_kv_cache_limit("model", size)
    second = control.set_instance_memory_limit(size, instance_name="model")
    third = update_kv_cache_limit("model", size)
    assert [r["revision"] for r in first["gpus"]] == [1, 1]
    assert [r["revision"] for r in second["gpus"]] == [2, 2]
    assert [r["revision"] for r in third["gpus"]] == [3, 3]
    assert all(r["limit_bytes"] == size for r in third["gpus"])
    assert '"converged": false' in capsys.readouterr().out


def test_explicit_retry_conflict_stale_and_restart(controls):
    _, native, control = controls
    generations = {gpu: 42 for gpu in native.states}
    assert control.set_instance_memory_limit(123, revision=7, generations=generations)["accepted"]
    same = control.set_instance_memory_limit(123, revision=7, generations=generations)
    assert {r["status"] for r in same["gpus"]} == {"idempotent"}
    assert {r["status"] for r in control.set_instance_memory_limit(
        124, revision=7, generations=generations)["gpus"]} == {"conflict"}
    assert {r["status"] for r in control.set_instance_memory_limit(
        123, revision=6, generations=generations)["gpus"]} == {"stale"}
    native.states["gpu-b"]["generation"] = 43
    retry = control.set_instance_memory_limit(123, revision=7, generations=generations)
    assert retry["status"] == "partial"
    assert retry["gpus"][1]["status"] == "instance_changed"


def test_partial_gpu_failure_can_be_repaired_by_caller(controls):
    _, native, control = controls
    native.fail_gpu = "gpu-b"
    result = control.set_instance_memory_limit(123)
    assert result["status"] == "partial"
    assert result["gpus"][0]["revision"] == 1
    assert result["gpus"][1]["status"] == "error"
    native.fail_gpu = None
    repair = control.set_instance_memory_limit(123, gpu_ids=["gpu-b"])
    assert repair["accepted"]
    assert native.states["gpu-a"]["revision"] == native.states["gpu-b"]["revision"] == 1


def test_missing_rank_does_not_report_complete_or_publish(controls):
    _, native, control = controls
    native.states["gpu-b"]["registered_participants"] = 0
    result = control.set_instance_memory_limit(123)
    assert result["status"] == "unavailable" and not result["accepted"]
    assert not result["converged"]
    assert native.states["gpu-a"]["revision"] == 0


def test_raw_legacy_watcher_is_never_consumed(controls):
    manager, _, _ = controls
    _kvctl_limit(manager, 1)
    _allocate(manager)
    assert manager.page_allocator.resize_calls == []


def test_revision_replaces_old_shrink_and_old_ack_is_rejected(controls):
    manager, native, control = controls
    bundle = manager._memory_limit_page_bundle_bytes()
    manager.page_allocator.inuse_pages = 6
    control.set_instance_memory_limit(bundle * 4)
    manager.apply_resize_target()
    assert manager.in_shrink
    old = manager._runtime_control.executing
    control.set_instance_memory_limit(bundle * 12)
    manager._runtime_control.poll(force=True)
    manager.apply_resize_target()
    assert not manager.in_shrink
    assert manager.page_allocator.total_pages == 12
    manager._runtime_control.executing = old
    manager._runtime_control.acknowledge()
    assert native.acks[-1] == 1
    assert not native.acknowledge_instance_control(0, 1)
    assert native.states["gpu-a"]["revision"] == 2


def test_deferred_shrink_finishes_without_republishing(controls):
    manager, native, control = controls
    manager.page_allocator.inuse_pages = 6
    control.set_instance_memory_limit(manager._memory_limit_page_bundle_bytes() * 4)
    manager.apply_resize_target()
    assert manager.in_shrink and native.acks == []
    manager.page_allocator.inuse_pages = 2
    manager._maybe_finish_shrink()
    assert not manager.in_shrink and native.acks == [1]
    assert native.states["gpu-a"]["revision"] == 1


def test_refused_shrink_warns_once_per_target(controls, monkeypatch):
    manager, _, control = controls
    warnings: List[str] = []
    # The kvcached logger does not propagate to caplog.
    monkeypatch.setattr(logging.getLogger("kvcached"), "warning",
                        lambda message, *args: warnings.append(message % args))
    bundle = manager._memory_limit_page_bundle_bytes()
    manager.page_allocator.inuse_pages = 6
    control.set_instance_memory_limit(bundle * 4)
    manager.apply_resize_target()
    manager.page_allocator.inuse_pages = 2
    manager.page_allocator.resize = lambda size: False
    for _ in range(3):
        manager._maybe_finish_shrink()
    manager.target_num_pages = 3
    manager._maybe_finish_shrink()
    refused = [message for message in warnings if "refused by allocator" in message]
    assert manager.in_shrink and len(refused) == 2 and "to 3 pages" in refused[-1]


def test_unsupported_pool_does_not_execute_shrink(controls):
    manager, native, control = controls
    native.states["gpu-a"]["can_shrink"] = False
    control.set_instance_memory_limit(0)
    manager.apply_resize_target()
    assert manager.page_allocator.resize_calls == [] and native.acks == []


@pytest.mark.parametrize("pending", [False, True])
def test_held_shrink_can_regrow_and_supersede_an_older_target(controls, pending):
    manager, native, control = controls
    bundle = manager._memory_limit_page_bundle_bytes()

    def publish(pages):
        control.set_instance_memory_limit(pages * bundle)
        manager._runtime_control.poll(force=True)
        manager.apply_resize_target()

    manager.page_allocator.inuse_pages = 6 if pending else 2
    publish(4)
    assert manager.in_shrink is pending
    native.states["gpu-a"]["can_shrink"] = False
    publish(8)
    assert not manager.in_shrink
    assert manager.page_allocator.total_pages == (16 if pending else 8)
    manager.page_allocator.inuse_pages = 0
    manager._maybe_finish_shrink()
    assert manager.page_allocator.total_pages == (16 if pending else 8)
    native.states["gpu-a"]["can_shrink"] = True
    manager._runtime_control.poll(force=True)
    manager.apply_resize_target()
    assert manager.page_allocator.total_pages == 8


def test_shared_logical_pool_uses_minimum_rank_page_target(controls):
    manager, native, control = controls
    runtime = manager._runtime_control
    runtime.sources += (dict(native.states["gpu-b"], gpu="gpu-b", instance="model"),)
    # Rank B has twice as many bytes per page bundle (e.g. asymmetric PP).
    native.states["gpu-b"]["page_bundle_bytes"] *= 2
    control.set_instance_memory_limit(manager._memory_limit_page_bundle_bytes() * 8)
    runtime.acknowledge = lambda: None
    manager.apply_resize_target()
    assert manager.page_allocator.total_pages == 4


def test_explicit_revision_requires_instance_generation(controls):
    _, _, control = controls
    with pytest.raises(ValueError, match="generations"):
        control.set_instance_memory_limit(123, revision=1)


def test_completed_revision_acknowledged_once(controls):
    manager, native, control = controls
    control.set_instance_memory_limit(manager._memory_limit_page_bundle_bytes() * 8)
    for _ in range(10):
        manager.apply_resize_target()
    assert native.acks == [1]


@pytest.mark.parametrize("generation", [-1, 1 << 64, "42"])
def test_invalid_generation_validated_before_any_gpu_write(controls, generation):
    _, native, control = controls
    with pytest.raises(ValueError, match="generation"):
        control.set_instance_memory_limit(123, generations={"gpu-a": 42, "gpu-b": generation})
    assert all(state["revision"] == 0 for state in native.states.values())


@pytest.mark.parametrize("buffers", [1, 2])
@pytest.mark.parametrize("initially_held", [False, True])
def test_runtime_uses_manager_startup_pages(controls, monkeypatch, buffers, initially_held):
    from kvcached.runtime_control import RuntimeControl
    manager, native, _ = controls
    manager.num_kv_buffers = buffers
    calls = []
    def configure(group, shrink, participants, pages, reserve_null):
        calls.append((group, shrink, participants, pages, reserve_null))
        return dict(native.states["gpu-a"], gpu="gpu-a", instance="model")
    monkeypatch.setattr(native, "local_instance_control", configure)
    runtime = RuntimeControl(manager, worker_ipc=False, can_shrink=True, expected_participants=2,
                             initially_held=initially_held)
    assert calls == [(0, not initially_held, 2, 16, False)]
    assert runtime.can_shrink


@pytest.mark.parametrize("segment,exact,expected", [
    ("model_g1", False, "model"),
    ("/dev/shm/model_g12", False, "model"),
    ("model_g1", True, "model_g1"),
    ("model_g0", False, "model_g0"),
    ("model_group", False, "model_group"),
])
def test_group_segment_control_resolution(monkeypatch, segment, exact, expected):
    from kvcached import control
    from kvcached.cli.utils import get_segment_control, update_kv_cache_limit

    def query(name):
        return {"instance": name, "gpus": [{}] if name == "model" or exact else []}

    monkeypatch.setattr(control, "get_instance_memory_limit", query)
    monkeypatch.setattr(control, "_get_instance_memory_limit", lambda name, **kwargs: query(name))
    monkeypatch.setattr(control, "set_instance_memory_limit",
                        lambda size, *, instance_name: {"instance": instance_name})
    assert get_segment_control(segment)["instance"] == expected
    assert update_kv_cache_limit(segment, 100)["instance"] == expected


def test_manager_controls_use_registered_instance(controls, monkeypatch):
    manager, native, control = controls
    monkeypatch.setattr(control, "get_instance_memory_limit", lambda name: name)
    monkeypatch.setattr(control, "set_instance_memory_limit",
                        lambda size, **kwargs: kwargs["instance_name"])
    assert manager.memory_limit_state() == "model"
    assert manager.set_memory_limit(100) == "model"


def test_listing_groups_uses_one_physical_instance_row(monkeypatch, capsys):
    import json

    from kvcached.cli import kvctl
    from kvcached.cli.utils import MemInfoStruct

    monkeypatch.setattr(kvctl.control_segment, "active", lambda path: True)
    monkeypatch.setattr(kvctl, "get_kv_cache_limit", lambda name: MemInfoStruct(999, 10, 5))
    monkeypatch.setattr(kvctl, "get_segment_control", lambda name: {
        "instance": "model", "gpus": [{"effective_limit_bytes": 200, "charged_bytes": 120}]})
    kvctl.cmd_list(["model", "model_g1"], json_out=True)
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["ipc"] == "model"
    assert rows[0]["used_bytes"] == 120
    assert rows[0]["limit_bytes"] == 200


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("quota", [False, True])
def test_resize_rejection_is_queryable_without_retry(controls, monkeypatch, deferred, quota):
    from kvcached.errors import QuarantinedResizeError, RetainedQuotaResizeError

    manager, native, control = controls
    bundle = manager._memory_limit_page_bundle_bytes()
    control.set_instance_memory_limit(4 * bundle)
    if deferred:
        manager.page_allocator.inuse_pages = 6
        manager.apply_resize_target()
        assert manager.in_shrink
        manager.page_allocator.inuse_pages = 2
    attempts = []

    def fail(size):
        attempts.append(size)
        error = RetainedQuotaResizeError if quota else QuarantinedResizeError
        raise error("injected resize rejection")

    monkeypatch.setattr(manager.page_allocator, "resize", fail)
    monkeypatch.setattr(manager, "_record_operation_error", lambda *args: None)
    if deferred:
        manager._maybe_finish_shrink()
    else:
        manager.apply_resize_target()
    for _ in range(3):
        manager.apply_resize_target()
    state = control.get_instance_memory_limit()
    assert state["status"] == "failed" and not state["converged"]
    expected = "retained_mapping_exceeds_limit" if quota else "quarantined_pages_prevent_resize"
    assert state["gpus"][0]["failure_reason"] == expected
    assert state["gpus"][0]["limit_bytes"] == 4 * bundle
    assert len(attempts) == 1 and not manager.in_shrink and native.acks == []


def test_deferred_failure_does_not_poison_new_publication(controls, monkeypatch):
    from kvcached.errors import QuarantinedResizeError

    manager, native, control = controls
    bundle = manager._memory_limit_page_bundle_bytes()
    manager.page_allocator.inuse_pages = 6
    control.set_instance_memory_limit(4 * bundle)
    manager.apply_resize_target()
    old = manager._runtime_control.executing
    control.set_instance_memory_limit(12 * bundle)
    manager.page_allocator.inuse_pages = 2

    def fail(size):
        raise QuarantinedResizeError("injected quarantine")

    resize = manager.page_allocator.resize
    monkeypatch.setattr(manager.page_allocator, "resize", fail)
    monkeypatch.setattr(manager, "_record_operation_error", lambda *args: None)
    manager._maybe_finish_shrink()
    assert native.states["gpu-a"]["convergence"] == "pending"
    assert native.states["gpu-a"]["revision"] == 2
    monkeypatch.setattr(manager.page_allocator, "resize", resize)
    manager._runtime_control.poll(force=True)
    manager.apply_resize_target()
    assert native.acks == [2] and not manager._resize_rejected
    manager._runtime_control.executing = old
    manager._runtime_control.fail()
    assert native.states["gpu-a"]["convergence"] == "pending"


def test_worker_control_failure_reports_each_bound_participant(controls):
    manager, native, control = controls
    runtime = manager._runtime_control
    runtime.worker_ipc = True
    runtime.sources += (dict(native.states["gpu-b"], gpu="gpu-b", instance="model"),)
    control.set_instance_memory_limit(0)
    runtime.executing = runtime.poll(force=True)
    # A replacement participant must not receive an old worker's failure.
    native.states["gpu-b"]["pool_owner"] += 1
    runtime.fail()
    assert native.states["gpu-a"]["convergence"] == "failed"
    assert native.states["gpu-b"]["convergence"] == "pending"


@pytest.mark.parametrize("left,right,expected", [
    ("unsupported", "pending", "unsupported"),
    ("converged", "unsupported", "unsupported"),
    ("unsupported", "unsupported", "unsupported"),
    ("failed", "unsupported", "failed"),
    ("unsupported", "failed", "failed"),
    ("unavailable", "unsupported", "unavailable"),
    ("converged", "pending", "pending"),
    ("converged", "converged", "converged"),
])
def test_instance_terminal_state_priority(controls, left, right, expected):
    _, native, control = controls
    for state, status in zip(native.states.values(), (left, right)):
        state.update(status=status, convergence=status)
    result = control.get_instance_memory_limit("model")
    assert result["status"] == expected
    assert result["converged"] == (expected == "converged")
    native.states["gpu-b"]["registered_participants"] = 0
    assert control.get_instance_memory_limit("model")["status"] == "unavailable"


def test_monitoring_and_publication_use_distinct_native_queries(controls, monkeypatch):
    manager, native, control = controls
    calls = []
    original = native.query_instance_control
    def locked(*args):
        calls.append("locked")
        return original(*args)

    def observe(*args):
        calls.append("observe")
        return original(*args)

    monkeypatch.setattr(native, "query_instance_control", locked)
    monkeypatch.setattr(native, "observe_instance_control", observe)
    manager.memory_limit_state()
    assert calls == ["observe", "observe"]
    calls.clear()
    control.set_instance_memory_limit(0)
    assert calls == ["locked", "locked"]
    calls.clear()
    manager._runtime_control.poll(force=True)
    assert calls == ["locked"]


@pytest.mark.parametrize("reserve_null", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("limit_bytes", [0, 123])
def test_exact_page_floor_with_nondivisible_blocks(controls, reserve_null, deferred, limit_bytes):
    manager, native, control = controls
    manager.null_block = [0] if reserve_null else None
    manager.block_mem_size = 3 * manager.page_size // 8
    manager.page_allocator.inuse_pages = 3 if deferred else int(reserve_null)
    control.set_instance_memory_limit(limit_bytes)
    for state in native.states.values():
        state["pool_target_bytes"] = manager._memory_limit_page_bundle_bytes() * int(reserve_null)
        state.update(published=True, revision=1)
    manager.apply_resize_target()
    assert manager.page_allocator.resize_calls[-1] == int(reserve_null)
    if deferred:
        assert manager.target_num_pages == int(reserve_null)
        manager.page_allocator.inuse_pages = int(reserve_null)
        manager._maybe_finish_shrink()
    assert not manager.in_shrink
    assert manager.page_allocator.total_pages == int(reserve_null)
    assert manager.target_num_pages is None


@pytest.mark.parametrize("entry", ["initial", "apply_pending", "finish_pending"])
@pytest.mark.parametrize("replacement", [False, True])
def test_retained_mapping_keeps_control_pending_until_retry(
        controls, monkeypatch, entry, replacement):
    """Constructed retained-map failure across the runtime-control boundary."""
    from kvcached.errors import RetainedResizeError

    manager, native, control = controls
    bundle = manager._memory_limit_page_bundle_bytes()
    control.set_instance_memory_limit(4 * bundle)
    if entry != "initial":
        manager.page_allocator.inuse_pages = 6
        manager.apply_resize_target()
        assert manager.in_shrink and native.acks == []
        manager.page_allocator.inuse_pages = 2
    resize = manager.page_allocator.resize
    attempts = []

    def retained(size):
        attempts.append(size)
        raise RetainedResizeError("retained batch pending adoption")

    monkeypatch.setattr(manager.page_allocator, "resize", retained)
    if entry == "finish_pending":
        manager._maybe_finish_shrink()
    else:
        manager.apply_resize_target()
    assert manager.in_shrink and manager.target_num_pages == 4
    assert native.acks == []
    assert native.states["gpu-a"]["convergence"] == "pending"
    assert manager._runtime_control.executing
    # A repeated poll must retry the same revision without failing it.
    manager.apply_resize_target()
    assert len(attempts) == 2 and native.acks == []
    assert native.states["gpu-a"]["convergence"] == "pending"

    monkeypatch.setattr(manager.page_allocator, "resize", resize)
    if replacement:
        control.set_instance_memory_limit(8 * bundle)
        manager._runtime_control.poll(force=True)
    manager.apply_resize_target()
    assert native.acks == [2 if replacement else 1]
    assert manager.page_allocator.total_pages == (8 if replacement else 4)
    assert not manager._resize_rejected
    manager.apply_resize_target()
    assert len(native.acks) == 1


def test_growing_limit_cancels_old_shrink_while_recovery_waits(controls, monkeypatch):
    from kvcached.errors import RetainedResizeError

    manager, native, control = controls
    manager.page_allocator.total_pages = 8
    resize = manager.page_allocator.resize

    def retained(size):
        raise RetainedResizeError("retained batch still waiting on another worker")

    monkeypatch.setattr(manager.page_allocator, "resize", retained)
    bundle = manager._memory_limit_page_bundle_bytes()
    control.set_instance_memory_limit(4 * bundle)
    manager.apply_resize_target()
    assert manager.in_shrink and manager.target_num_pages == 4
    control.set_instance_memory_limit(12 * bundle)
    manager._runtime_control.poll(force=True)
    manager.apply_resize_target()
    assert not manager.in_shrink and manager.target_num_pages is None
    assert manager.shrink_excess_pages() == 0
    assert native.acks == []
    monkeypatch.setattr(manager.page_allocator, "resize", resize)
    manager.apply_resize_target()
    assert native.acks == [2]
    assert manager.page_allocator.total_pages == 12


@pytest.mark.parametrize("phase", ["unpublished", "converged", "pending", "failed"])
@pytest.mark.parametrize("policy", [{"min_bytes": 123}, {"priority": 7}, {"headroom_bytes": 456}])
def test_policy_does_not_execute_resize(controls, monkeypatch, phase, policy):
    """Run the real RuntimeControl and manager, with constructed native boundaries."""
    from kvcached.errors import QuarantinedResizeError

    manager, native, control = controls
    runtime = manager._runtime_control
    manager._operation_counters = {}
    bundle = manager._memory_limit_page_bundle_bytes()
    if phase == "pending":
        manager.page_allocator.inuse_pages = 6
    if phase == "failed":
        def fail(size):
            raise QuarantinedResizeError("injected quarantine")
        monkeypatch.setattr(manager.page_allocator, "resize", fail)
    if phase != "unpublished":
        control.set_instance_memory_limit(4 * bundle)
        manager.apply_resize_target()
    counters = dict(manager._operation_counters)
    calls = list(manager.page_allocator.resize_calls)
    acks = list(native.acks)
    manager._avail_physical_pages_cache = 321
    for _ in range(3):
        control.set_instance_controls(**policy)
        runtime.poll(force=True)
        manager.apply_resize_target()
    assert manager._operation_counters == counters
    assert manager.page_allocator.resize_calls == calls
    assert native.acks == acks
    assert manager._avail_physical_pages_cache == 321
    assert manager.in_shrink == (phase == "pending")
    if phase == "failed":
        assert control.get_instance_memory_limit()["status"] == "failed"


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("fail_resize", [False, True])
def test_policy_between_execution_and_report(controls, monkeypatch, deferred, fail_resize):
    from kvcached.errors import QuarantinedResizeError

    manager, native, control = controls
    runtime = manager._runtime_control
    manager._operation_counters = {}
    bundle = manager._memory_limit_page_bundle_bytes()
    limit = 4 * bundle
    control.set_instance_memory_limit(limit)
    if deferred:
        manager.page_allocator.inuse_pages = 6
        manager.apply_resize_target()
        assert manager.in_shrink
        manager.page_allocator.inuse_pages = 2
    resize = manager.page_allocator.resize

    def interleaved(size):
        control.set_instance_controls(priority=9)
        if fail_resize:
            raise QuarantinedResizeError("injected quarantine")
        return resize(size)

    monkeypatch.setattr(manager.page_allocator, "resize", interleaved)
    manager.apply_resize_target()
    assert not manager.in_shrink
    assert native.states["gpu-a"]["revision"] == 2
    assert native.states["gpu-a"]["limit_revision"] == 1
    if fail_resize:
        assert control.get_instance_memory_limit()["status"] == "failed"
    else:
        assert native.acks == [1]
    count = dict(manager._operation_counters)
    for _ in range(3):
        runtime.poll(force=True)
        manager.apply_resize_target()
    assert manager._operation_counters == count
    monkeypatch.setattr(manager.page_allocator, "resize", resize)
    # An explicit same-value max publication must retry even after policies.
    control.set_instance_controls(limit_bytes=limit, headroom_bytes=17)
    runtime.poll(force=True)
    manager.apply_resize_target()
    assert native.acks[-1] == 3
    assert manager._operation_counters["resize_requests_total"] == 2
    assert not manager._resize_rejected


def test_worker_ack_uses_max_revision_after_policy(controls, monkeypatch):
    from kvcached import tp_ipc_util

    manager, native, control = controls
    runtime = manager._runtime_control
    runtime.worker_ipc = True
    manager.world_size, manager.pp_rank = 2, 0
    runtime.sources = tuple(dict(native.states[gpu], gpu=gpu, instance="model", pp_rank=0, rank=rank)
                            for rank, gpu in enumerate(native.states))
    control.set_instance_memory_limit(0, revision=0, generations={gpu: 42 for gpu in native.states})
    resize = manager.resize

    def interleaved(size):
        control.set_instance_controls(priority=1)
        return resize(size)

    monkeypatch.setattr(manager, "resize", interleaved)
    reports = []

    def workers(*args, acknowledgements):
        reports.append(acknowledgements)
        return True

    monkeypatch.setattr(tp_ipc_util, "control_workers", workers)
    manager.apply_resize_target()
    runtime.poll(force=True)
    manager.apply_resize_target()
    assert reports == [{(0, 0): (42, 0, True), (0, 1): (42, 0, True)}]
    assert manager.page_allocator.resize_calls == [0]


@pytest.mark.parametrize("retired", [False, True])
@pytest.mark.parametrize("fatal", [False, True])
def test_pending_checks_late_allocator_failure(controls, monkeypatch, retired, fatal):
    from kvcached.errors import QuarantinedResizeError, StateConsistencyError
    from kvcached.lifecycle import LifecycleState

    manager, native, control = controls
    manager._lifecycle = LifecycleState("late-failure-test")
    manager._lifecycle.mark_ready()
    manager._operation_counters = {}
    manager._operation_error_lock = threading.Lock()
    manager.page_allocator.inuse_pages = 6
    control.set_instance_memory_limit(4 * manager._memory_limit_page_bundle_bytes())
    manager.apply_resize_target()
    assert manager.in_shrink
    if retired:
        manager._retired_pages = [(1, [0])]
    monkeypatch.setattr(manager.page_allocator, "get_transaction_state",
                        lambda: {"state": "FAILED" if fatal else "DEGRADED"}, raising=False)

    def fail(size):
        # The failure report must still identify the executing max after this
        # publication, and must not acknowledge the newer generic revision.
        control.set_instance_controls(priority=7)
        error = StateConsistencyError if fatal else QuarantinedResizeError
        raise error("injected late allocator failure")

    monkeypatch.setattr(manager.page_allocator, "resize", fail)
    if fatal:
        with pytest.raises(StateConsistencyError):
            manager.apply_resize_target()
        assert manager._lifecycle.phase == "failed"
    else:
        manager.apply_resize_target()
        assert not manager.in_shrink
        assert control.get_instance_memory_limit()["status"] == "failed"
        assert native.states["gpu-a"]["revision"] == 2
        assert native.states["gpu-a"]["limit_revision"] == 1
        assert not native.acks
        manager._runtime_control.poll(force=True)
        manager.apply_resize_target()
        assert manager._operation_counters["resize_errors_total"] == 1
    assert manager._operation_counters["resize_requests_total"] == 1


def test_state_tail_and_null_page_set_a_reachable_shrink_floor(controls):
    manager, native, control = controls
    manager.null_block = [0]
    manager.permanent_block_ids = frozenset({7})
    manager.page_allocator.inuse_pages = 2
    control.set_instance_memory_limit(0)
    for state in native.states.values():
        state["pool_target_bytes"] = 0
        state.update(published=True, revision=1)
    manager.apply_resize_target()
    assert manager.page_allocator.resize_calls[-1] == 2
    assert not manager.in_shrink
