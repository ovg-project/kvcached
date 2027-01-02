# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Returning an idle vLLM model's PyTorch allocator cache (issue #713).

The controller asks each awake vLLM model that has been idle long enough to
run ``Worker.kvcached_empty_cache`` through ``/collective_rpc``, once per idle
period. The method is added by kvcached's vLLM worker patch.
"""

import sys
import types
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

from controller import traffic_monitor
from controller.frontend import _extract_sleep_config
from controller.sleep_manager import SleepConfig, SleepManager

GIB = 2**30
IDLE = 30


def _manager(monkeypatch, host="localhost", port="8000"):
    clock = {"now": 1000.0}
    monkeypatch.setattr(traffic_monitor.time, "time", lambda: clock["now"])
    monitor = traffic_monitor.TrafficMonitor()
    manager = SleepManager(
        SleepConfig(
            idle_empty_cache_enabled=True,
            idle_empty_cache_seconds=IDLE,
            vllm_models_config={"vllm-model": {"host": host, "port": port}},
            sglang_models_config={"sglang-model": {"host": host, "port": port}},
        ),
        traffic_monitor=monitor,
    )
    return clock, monitor, manager


def _fake_vllm(status=200, results=None):
    calls = []

    async def collective_rpc(request: web.Request) -> web.Response:
        calls.append(await request.json())
        if status != 200:
            return web.Response(status=status, text="not found")
        return web.json_response({"results": results or []})

    app = web.Application()
    app.router.add_post("/collective_rpc", collective_rpc)
    return app, calls


def test_only_awake_idle_vllm_models_with_traffic_are_candidates(monkeypatch):
    clock, monitor, manager = _manager(monkeypatch)

    # No routed traffic yet: nothing burst-sized to return.
    assert manager.get_empty_cache_candidates() == []

    monitor.model_stats["vllm-model"].note_activity(clock["now"])
    monitor.model_stats["sglang-model"].note_activity(clock["now"])
    clock["now"] += IDLE - 1
    assert manager.get_empty_cache_candidates() == []

    clock["now"] += 2
    assert manager.get_empty_cache_candidates() == ["vllm-model"]

    monitor.model_stats["vllm-model"].inflight_requests = 1
    assert manager.get_empty_cache_candidates() == []
    monitor.model_stats["vllm-model"].inflight_requests = 0

    manager.sleeping_models["vllm-model"] = clock["now"]
    assert manager.get_empty_cache_candidates() == []


async def test_empties_once_per_idle_period(monkeypatch):
    app, calls = _fake_vllm(results=[{
        "reserved_before_bytes": 18 * GIB,
        "reserved_after_bytes": 3 * GIB,
    }])
    async with TestServer(app) as server:
        clock, monitor, manager = _manager(monkeypatch, server.host,
                                           str(server.port))
        stats = monitor.model_stats["vllm-model"]
        stats.note_activity(clock["now"])
        clock["now"] += IDLE + 1

        assert await manager.empty_idle_model_cache("vllm-model") is True
        assert calls == [{"method": "kvcached_empty_cache"}]
        assert manager.get_empty_cache_candidates() == []

        # New traffic starts a new idle period.
        stats.note_activity(clock["now"])
        clock["now"] += IDLE + 1
        assert manager.get_empty_cache_candidates() == ["vllm-model"]
        assert await manager.empty_idle_model_cache("vllm-model") is True
        assert len(calls) == 2


async def test_failed_call_waits_for_the_next_idle_period(monkeypatch):
    app, calls = _fake_vllm(status=404)
    async with TestServer(app) as server:
        clock, monitor, manager = _manager(monkeypatch, server.host,
                                           str(server.port))
        monitor.model_stats["vllm-model"].note_activity(clock["now"])
        clock["now"] += IDLE + 1

        assert await manager.empty_idle_model_cache("vllm-model") is False
        assert len(calls) == 1
        assert manager.get_empty_cache_candidates() == []


async def test_a_model_that_became_busy_is_left_alone(monkeypatch):
    app, calls = _fake_vllm()
    async with TestServer(app) as server:
        clock, monitor, manager = _manager(monkeypatch, server.host,
                                           str(server.port))
        stats = monitor.model_stats["vllm-model"]
        stats.note_activity(clock["now"])
        clock["now"] += IDLE + 1
        assert manager.get_empty_cache_candidates() == ["vllm-model"]

        stats.request_started(clock["now"])
        assert await manager.empty_idle_model_cache("vllm-model") is False
        assert calls == []


async def test_disabled_by_default():
    manager = SleepManager(SleepConfig())
    await manager.start()
    try:
        assert manager._empty_cache_task is None
    finally:
        await manager.stop()


@pytest.mark.parametrize("seconds", [0, -1, float("inf")])
def test_invalid_idle_empty_cache_seconds(seconds):
    with pytest.raises(ValueError):
        SleepConfig(idle_empty_cache_seconds=seconds)


def test_quoted_false_does_not_enable_idle_empty_cache():
    with pytest.raises(ValueError, match="idle_empty_cache_enabled"):
        _extract_sleep_config({"sleep_manager": {"idle_empty_cache_enabled": "false"}})


def test_config_from_yaml():
    config = _extract_sleep_config({
        "sleep_manager": {
            "idle_empty_cache_enabled": True,
            "idle_empty_cache_seconds": 45,
        }
    })
    assert config.idle_empty_cache_enabled is True
    assert config.idle_empty_cache_seconds == 45

    default = _extract_sleep_config({})
    assert default.idle_empty_cache_enabled is False


def test_worker_patch_adds_kvcached_empty_cache(monkeypatch):
    import torch

    from kvcached.integration.vllm import patches

    reserved = {"bytes": 18 * GIB}
    calls = []

    def empty_cache():
        calls.append("empty_cache")
        reserved["bytes"] = 3 * GIB

    monkeypatch.setattr(torch.cuda, "memory_reserved",
                        lambda: reserved["bytes"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 3 * GIB)
    monkeypatch.setattr(torch.cuda, "synchronize",
                        lambda: calls.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    class Worker:
        pass

    gpu_worker_mod = types.ModuleType("mock_gpu_worker")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_empty_cache(gpu_worker_mod)
    method = getattr(Worker, "kvcached_empty_cache")
    assert patches.GPUWorkerPatch().patch_worker_empty_cache(gpu_worker_mod)
    assert getattr(Worker, "kvcached_empty_cache") is method  # idempotent

    result = getattr(Worker(), "kvcached_empty_cache")()

    assert calls == ["synchronize", "empty_cache"]
    assert result["reserved_before_bytes"] == 18 * GIB
    assert result["reserved_after_bytes"] == 3 * GIB
    assert result["allocated_bytes"] == 3 * GIB
    assert result["seconds"] >= 0


def test_worker_empty_cache_recalibrates_budget_only_when_bytes_freed(monkeypatch):
    import torch

    from kvcached.integration.vllm import patches

    reserved = {"bytes": 12 * GIB}
    recalibrations: list[tuple[int, bool]] = []

    def recalibrate(group_id: int = 0, wait: bool = False) -> bool:
        recalibrations.append((group_id, wait))
        return True

    fake_vmm = types.SimpleNamespace(
        kv_tensors_created=lambda: True,
        recalibrate_physical_budget=recalibrate,
    )
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", fake_vmm)
    import kvcached

    fake_interfaces = types.SimpleNamespace(
        _kvcached_initialized=True,
        _created_kv_tensor_capacity={},
    )
    monkeypatch.setattr(kvcached, "vmm_ops", fake_vmm, raising=False)
    monkeypatch.setitem(
        sys.modules, "kvcached.integration.vllm.interfaces", fake_interfaces
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserved["bytes"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 4 * GIB)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def empty_cache():
        reserved["bytes"] = 4 * GIB

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    class Worker:
        pass

    gpu_worker_mod = types.ModuleType("mock_gpu_worker_recal")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_empty_cache(gpu_worker_mod)
    worker = Worker()

    first = getattr(worker, "kvcached_empty_cache")()
    assert first["reserved_before_bytes"] == 12 * GIB
    assert first["reserved_after_bytes"] == 4 * GIB
    assert recalibrations == [(0, True)]

    second = getattr(worker, "kvcached_empty_cache")()
    assert second["reserved_before_bytes"] == 4 * GIB
    assert second["reserved_after_bytes"] == 4 * GIB
    assert recalibrations == [(0, True)]

    # Below min_reclaimable_bytes, live serving skips synchronize/empty_cache;
    # non-zero created group_ids recalibrate without touching group 0.
    sync_calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: sync_calls.append("sync"))
    skipped = getattr(worker, "kvcached_empty_cache")(2 * 1024 * 1024)
    assert skipped["reserved_after_bytes"] == 4 * GIB
    assert sync_calls == []

    reserved["bytes"] = 8 * GIB
    fake_interfaces._created_kv_tensor_capacity = {3: {"num_blocks": 16}}
    monkeypatch.setattr(
        fake_vmm,
        "kv_tensors_created",
        lambda: (_ for _ in ()).throw(AssertionError("should not probe group 0")),
    )
    third = getattr(worker, "kvcached_empty_cache")(2 * 1024 * 1024)
    assert third["reserved_after_bytes"] == 4 * GIB
    assert sync_calls == ["sync"]
    assert recalibrations == [(0, True), (3, True)]

    # Uninitialized fallback workers never probe global_allocator(0).
    reserved["bytes"] = 8 * GIB
    fake_interfaces._created_kv_tensor_capacity = {}
    fake_interfaces._kvcached_initialized = False
    fourth = getattr(worker, "kvcached_empty_cache")()
    assert fourth["reserved_after_bytes"] == 4 * GIB
    assert recalibrations == [(0, True), (3, True)]


def _build_shortfall_harness(monkeypatch, *, async_queue: bool = False):
    from kvcached.integration.vllm import patches
    from kvcached.utils import KVCachePoolExhausted

    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    clock = {"now": 100.0}
    monkeypatch.setattr(patches.time, "monotonic", lambda: clock["now"])

    events: list[str] = []

    class FakeKVManager:
        def __init__(self) -> None:
            self.defer_physical_release = async_queue
            self.in_shrink = False
            self.free_virtual_pages = 16
            self.page_allocator = types.SimpleNamespace(
                get_num_free_pages=lambda: self.free_virtual_pages
            )
            self.marker = 0
            self.drained = 0
            self.invalidated = 0
            self._worker_growth = types.SimpleNamespace(missed_at=99.0)
            self._runtime_control = types.SimpleNamespace(
                current=({"available_bytes": 0},)
            )

        def capture_physical_release_marker(self) -> int:
            return self.marker

        def release_retired_pages_through(self, marker: int) -> None:
            if marker > self.drained:
                events.append(f"unmap:{marker}")
                self.drained = marker

        def invalidate_physical_capacity(self) -> None:
            events.append("invalidate")
            self.invalidated += 1

    kv_manager = FakeKVManager()

    class Coordinator:
        def __init__(self) -> None:
            self.block_pool = types.SimpleNamespace(kv_cache_manager=kv_manager)
            self.single_type_managers: list = []
            self.next_need = 0
            self.unmaterialized = False
            self.exhaust = False
            self.allocate_new_computed_blocks = lambda *_a, **_kw: None
            self.allocate_new_blocks = lambda *_a, **_kw: None

        def get_num_blocks_to_allocate(self, **_kwargs):
            return self.next_need

    class VllmKVCacheManager:
        def __init__(self) -> None:
            self.coordinator = Coordinator()
            self.block_pool = self.coordinator.block_pool
            self.free_blocks = 10

        def allocate_slots(self, request, _num_tokens):
            if self.coordinator.unmaterialized:
                return None
            need = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id
            )
            if self.coordinator.exhaust:
                raise KVCachePoolExhausted("physical pool exhausted")
            if need > self.free_blocks:
                return None
            return ["blocks"]

    class Scheduler:
        def __init__(self) -> None:
            self.kv_cache_manager = VllmKVCacheManager()
            self.running: list = []
            self.plan: list[tuple[int, int]] = []

        def schedule(self):
            need, scheduled_tokens = self.plan.pop(0)
            self.kv_cache_manager.coordinator.next_need = need
            self.kv_cache_manager.allocate_slots(
                types.SimpleNamespace(request_id="req-1"), 1
            )
            return types.SimpleNamespace(
                total_num_scheduled_tokens=scheduled_tokens
            )

    mgr_mod = types.ModuleType("vllm.v1.core.kv_cache_manager")
    setattr(mgr_mod, "KVCacheManager", VllmKVCacheManager)
    sched_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
    setattr(sched_mod, "Scheduler", Scheduler)
    for patch, mod, fn_name in (
        (patches.KVCacheManagerAllocateSlotsPatch(), mgr_mod, "patch_allocate_slots"),
        (patches.SchedulerDemandPatch(), sched_mod, "patch_schedule"),
    ):
        monkeypatch.setattr(patch, "initialize_version_info", lambda: True)
        patch.detected_version = None
        assert getattr(patch, fn_name)(mod) is True

    class EngineCore:
        def __init__(self) -> None:
            self.scheduler = Scheduler()
            self.deferred_step = None
            self._kvcached_control_managers = [kv_manager]
            self.freed_bytes = 3 * GIB
            self.rpc_calls: list[str] = []
            self.model_executor = types.SimpleNamespace(
                collective_rpc=self._collective_rpc
            )

        def _collective_rpc(self, method: str, *, args=()):
            events.append(f"rpc:{method}")
            self.rpc_calls.append(method)
            assert args == (patches.PAGE_SIZE,)
            return [
                {
                    "reserved_before_bytes": 4 * GIB,
                    "reserved_after_bytes": 4 * GIB - self.freed_bytes,
                }
            ]

        def step(self):
            out = self.scheduler.schedule()
            return {}, out.total_num_scheduled_tokens > 0

        def step_with_batch_queue(self):
            out = self.scheduler.schedule()
            return {}, out.total_num_scheduled_tokens > 0

    engine = EngineCore()
    engine_mod = types.ModuleType("vllm.v1.engine.core")
    setattr(engine_mod, "EngineCore", EngineCore)
    engine_patch = patches.EngineCorePatch()
    monkeypatch.setattr(engine_patch, "initialize_version_info", lambda: True)
    engine_patch.detected_version = "0.30.0"
    assert engine_patch.patch_engine_init(engine_mod) is True
    assert engine_patch.patch_async_batch_lifetime(engine_mod) is True
    return engine, kv_manager, clock, events


def test_stalled_engine_reclaims_worker_cache_once_per_stall(monkeypatch):
    engine, kv_manager, _clock, _events = _build_shortfall_harness(monkeypatch)
    # Stalled with 0 scheduled tokens and an unfit waiting request (need=20 > 10).
    engine.scheduler.plan = [(20, 0), (20, 0), (4, 64), (20, 0)]

    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache"]
    assert kv_manager.invalidated == 1
    assert kv_manager._worker_growth.missed_at is None
    assert kv_manager._runtime_control.current == ()

    # Still stalled before any new batch runs: must not spin on collective_rpc.
    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache"]

    # After a batch executes (64 tokens), a subsequent stall may reclaim once more.
    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache"]
    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache", "kvcached_empty_cache"]
    assert kv_manager.invalidated == 2


def test_post_prefill_decode_shortfall_reclaims_without_steady_decode_overhead(
    monkeypatch,
):
    engine, kv_manager, clock, _events = _build_shortfall_harness(monkeypatch)
    # Prefill burst (2048 tokens, fits), then decode (8 tokens) with a waiting
    # request that misses KV capacity, followed by steady-state 8-token decode.
    engine.scheduler.plan = [(4, 2048), (20, 8), (20, 8), (20, 8)]

    engine.step()
    assert engine.rpc_calls == []

    clock["now"] += 2.0
    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache"]
    assert kv_manager.invalidated == 1

    # Steady-state decode under saturation must not issue further empty_cache RPCs.
    clock["now"] += 2.0
    engine.step()
    clock["now"] += 2.0
    engine.step()
    assert engine.rpc_calls == ["kvcached_empty_cache"]


def test_async_queue_orders_reclaim_after_deferred_step_and_page_unmap(monkeypatch):
    engine, kv_manager, _clock, events = _build_shortfall_harness(
        monkeypatch, async_queue=True
    )
    coord = engine.scheduler.kv_cache_manager.coordinator
    coord.exhaust = True
    kv_manager.marker = 1
    engine.scheduler.plan = [(4, 0)]

    # While vLLM 0.36 defers structured-output sampling, neither page unmap nor
    # collective_rpc may run.
    engine.deferred_step = object()
    engine.step_with_batch_queue()
    assert events == []

    # Next queue step clears deferred_step and runs unmap before empty_cache.
    coord.exhaust = False
    engine.deferred_step = None
    engine.scheduler.plan = [(20, 0)]
    engine.step_with_batch_queue()
    assert events == ["unmap:1", "rpc:kvcached_empty_cache", "invalidate"]


def test_non_capacity_allocate_slots_miss_does_not_trigger_reclaim(monkeypatch):
    engine, _kv_manager, _clock, _events = _build_shortfall_harness(monkeypatch)
    coord = engine.scheduler.kv_cache_manager.coordinator
    # Step 1 records a normal allocation need that fits (no miss).
    engine.scheduler.plan = [(4, 1024)]
    engine.step()
    assert engine.rpc_calls == []

    # Step 2 returns None before get_num_blocks_to_allocate (e.g. unmaterialized hit).
    coord.unmaterialized = True
    engine.scheduler.plan = [(20, 0)]
    engine.step()
    assert engine.rpc_calls == []


def test_inflight_batch_queue_zero_token_slot_does_not_spin_reclaim(monkeypatch):
    engine, _kv_manager, clock, _events = _build_shortfall_harness(
        monkeypatch, async_queue=True
    )
    engine.batch_queue = [object()]
    engine.scheduler.running = [object()]

    # Microbatch 0 schedules 64 decode tokens; microbatch 1 schedules 0 tokens
    # while microbatch 0 is still in flight and a waiting request misses KV.
    # Only the one-time cold-start warmup seed (256) may reclaim; subsequent
    # 64 -> 0 decode cycles must not fire even after the 1s cooldown elapses.
    engine.scheduler.plan = [
        (4, 64),
        (20, 0),
        (4, 64),
        (20, 0),
        (4, 64),
        (20, 0),
    ]
    for _ in range(6):
        clock["now"] += 2.0
        engine.step_with_batch_queue()
    assert engine.rpc_calls == ["kvcached_empty_cache"]

    # After a >=256-token prefill microbatch, an in-flight queue slot obeys the
    # 1s cooldown instead of firing on every microbatch cycle.
    engine.scheduler.plan = [(4, 512), (20, 0), (4, 512), (20, 0)]
    engine.step_with_batch_queue()
    clock["now"] += 2.0
    engine.step_with_batch_queue()
    assert len(engine.rpc_calls) == 2

    clock["now"] += 0.02
    engine.step_with_batch_queue()
    engine.step_with_batch_queue()
    assert len(engine.rpc_calls) == 2


def test_logical_limit_bound_pool_skips_worker_empty_cache(monkeypatch):
    engine, kv_manager, _clock, _events = _build_shortfall_harness(monkeypatch)
    # Pool is capped by kvctl limit / virtual quota (0 free virtual pages):
    # freeing PyTorch cache cannot grant new KV pages.
    kv_manager.free_virtual_pages = 0
    engine.scheduler.plan = [(20, 0)]
    engine.step()
    assert engine.rpc_calls == []

    kv_manager.free_virtual_pages = 8
    kv_manager.in_shrink = True
    engine.scheduler.plan = [(20, 0)]
    engine.step()
    assert engine.rpc_calls == []
