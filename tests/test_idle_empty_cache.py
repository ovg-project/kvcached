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
