#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
Test script for the updated SleepManager implementation with vLLM API integration.
This test connects to real vLLM instances running on localhost.
"""
import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

# Add the controller directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

from router import LLMRouter
from test_utils import load_example_config

from controller.sleep_manager import _RESYNC_RETRY_SECONDS, SleepConfig, SleepManager
from controller.traffic_monitor import TrafficMonitor
from controller.utils import extract_models_mapping


def _make_manager() -> SleepManager:
    return SleepManager(SleepConfig(), traffic_monitor=TrafficMonitor())


@pytest.fixture
def manager() -> SleepManager:
    """Fresh SleepManager for each test (the script path in main() shares one
    manager across steps instead)."""
    return _make_manager()


def load_config_models():
    """Load model configurations from example-config.yaml"""
    config = load_example_config()

    models_mapping = extract_models_mapping(config)

    # Transform the result to the format expected by tests
    models: Dict[str, List[Dict[str, str]]] = {"vllm": [], "sglang": []}

    for model_name, mapping in models_mapping.items():
        endpoint = mapping["endpoint"]
        engine = endpoint["engine"]
        host = endpoint["host"]
        port = str(endpoint["port"])  # Convert to string for consistency

        if engine in models:
            models[engine].append({
                "name": model_name,
                "host": host,
                "port": port
            })

    return models


MODELS_CONFIG = load_config_models()


async def test_basic_functionality():
    """Test basic SleepManager functionality"""
    print("=== Testing Basic Functionality ===")

    manager = _make_manager()

    print("✓ SleepManager created successfully")
    print(f"  Auto sleep enabled: {manager.config.auto_sleep_enabled}")
    print(f"  Idle threshold: {manager.config.idle_threshold_seconds}s")
    print(f"  Wake on request: {manager.config.wakeup_on_request}")
    print(f"  Min sleep duration: {manager.config.min_sleep_duration}s")

    assert manager.config.auto_sleep_enabled is False
    assert manager.config.idle_threshold_seconds == 300
    assert manager.config.wakeup_on_request is True
    assert manager.config.min_sleep_duration == 60


async def test_real_vllm_instances(manager):
    """Test with real vLLM instances from example-config.yaml"""
    print("\n=== Testing Real vLLM Instances ===")

    # Load vLLM models from the pre-loaded config
    vllm_models = MODELS_CONFIG["vllm"]

    # Add vLLM instances from the config
    for model_info in vllm_models:
        manager.add_vllm_model(model_info["name"], model_info["host"], model_info["port"])

    # Get all models
    models = manager.get_vllm_models()
    print(f"✓ Added {len(models)} real vLLM models:")
    for model_name, config in models.items():
        print(f"  {model_name}: {config['host']}:{config['port']}")

    assert len(models) == len(vllm_models)
    for model_info in vllm_models:
        assert model_info["name"] in models


async def test_sglang_configuration(manager):
    """Test SGLang model configuration management"""
    print("\n=== Testing SGLang Configuration ===")

    # Load SGLang models from the pre-loaded config
    sglang_models_config = MODELS_CONFIG["sglang"]

    # Add SGLang models from config
    for model_info in sglang_models_config:
        manager.add_sglang_model(model_info["name"], model_info["host"], model_info["port"])

    # Get all SGLang models
    sglang_models = manager.get_sglang_models()
    print(f"✓ Added {len(sglang_models)} SGLang models:")
    for model_name, config in sglang_models.items():
        print(f"  {model_name}: {config['host']}:{config['port']}")

    assert len(sglang_models) == len(sglang_models_config)

    # Test removing a model (but don't remove the one we need for testing)
    test_remove_model = 'test-remove-model'
    manager.add_sglang_model(test_remove_model, 'localhost', '30001')
    assert test_remove_model in manager.get_sglang_models()
    manager.remove_sglang_model(test_remove_model)
    sglang_models = manager.get_sglang_models()
    print(f"✓ After removal test, {len(sglang_models)} SGLang models remain")
    assert test_remove_model not in sglang_models


async def test_sleep_wake_functionality(manager):
    """Test actual sleep and wake functionality with real vLLM instances"""
    print("\n=== Testing Sleep/Wake Functionality ===")

    # Load vLLM models from the pre-loaded config and test with the first one
    vllm_models = MODELS_CONFIG["vllm"]
    if not vllm_models:
        print("⚠ No vLLM models found in config, skipping sleep/wake test")
        return

    for model_info in vllm_models:
        manager.add_vllm_model(model_info["name"], model_info["host"], model_info["port"])
    test_model = vllm_models[0]["name"]

    print(f"Testing sleep/wake cycle for {test_model}")

    # Check initial sleep status using vLLM API
    print("1. Checking initial sleep status...")
    sleep_status = await manager.check_model_sleep_status(test_model)
    print(f"   Initial sleep status: {sleep_status}")

    # Put model to sleep
    print("2. Putting model to sleep...")
    sleep_success = await manager.put_model_to_sleep(test_model, manual=True)
    print(f"   Sleep operation success: {sleep_success}")

    if sleep_success:
        # Wait a moment
        await asyncio.sleep(2)

        # Check sleep status again
        print("3. Verifying model is sleeping...")
        sleep_status = await manager.check_model_sleep_status(test_model)
        print(f"   Sleep status after sleep: {sleep_status}")

        # Check internal state
        is_sleeping_internal = manager.is_model_sleeping(test_model)
        print(f"   Internal sleep tracking: {is_sleeping_internal}")

        # Wait for minimum sleep duration to pass
        print(
            f"4. Waiting {manager.config.min_sleep_duration}s for minimum sleep duration..."
        )
        await asyncio.sleep(manager.config.min_sleep_duration + 1)

        # Wake up the model
        print("5. Waking up model...")
        wake_success = await manager.wakeup_model(test_model)
        print(f"   Wake operation success: {wake_success}")

        if wake_success:
            # Wait a moment
            await asyncio.sleep(2)

            # Check final sleep status
            print("6. Verifying model is awake...")
            sleep_status = await manager.check_model_sleep_status(test_model)
            print(f"   Sleep status after wake: {sleep_status}")

            # Check internal state
            is_sleeping_internal = manager.is_model_sleeping(test_model)
            print(f"   Internal sleep tracking: {is_sleeping_internal}")


async def test_sglang_sleep_wake_functionality(manager):
    """Test actual sleep and wake functionality with SGLang instances"""
    print("\n=== Testing SGLang Sleep/Wake Functionality ===")

    # Load SGLang models from the pre-loaded config and test with the first one
    sglang_models = MODELS_CONFIG["sglang"]
    if not sglang_models:
        print("⚠ No SGLang models found in config, skipping SGLang sleep/wake test")
        return

    for model_info in sglang_models:
        manager.add_sglang_model(model_info["name"], model_info["host"], model_info["port"])
    test_model = sglang_models[0]["name"]

    print(f"Testing SGLang sleep/wake cycle for {test_model}")

    # Check initial memory status using SGLang API
    print("1. Checking initial memory status...")
    sleep_status = await manager.check_model_sleep_status(test_model)
    print(f"   Initial memory released status: {sleep_status}")

    # Release memory (put model to sleep)
    print("2. Releasing memory occupation...")
    sleep_success = await manager.put_model_to_sleep(test_model, manual=True)
    print(f"   Release operation success: {sleep_success}")

    if sleep_success:
        # Wait a moment
        await asyncio.sleep(2)

        # Check memory status again
        print("3. Verifying memory is released...")
        sleep_status = await manager.check_model_sleep_status(test_model)
        print(f"   Memory status after release: {sleep_status}")

        # Check internal state
        is_sleeping_internal = manager.is_model_sleeping(test_model)
        print(f"   Internal sleep tracking: {is_sleeping_internal}")

        # Wait for minimum sleep duration to pass
        print(
            f"4. Waiting {manager.config.min_sleep_duration}s for minimum sleep duration..."
        )
        await asyncio.sleep(manager.config.min_sleep_duration + 1)

        # Resume memory occupation (wake up the model)
        print("5. Resuming memory occupation...")
        wake_success = await manager.wakeup_model(test_model)
        print(f"   Resume operation success: {wake_success}")

        if wake_success:
            # Wait a moment
            await asyncio.sleep(2)

            # Check final memory status
            print("6. Verifying memory is resumed...")
            sleep_status = await manager.check_model_sleep_status(test_model)
            print(f"   Memory status after resume: {sleep_status}")

            # Check internal state
            is_sleeping_internal = manager.is_model_sleeping(test_model)
            print(f"   Internal sleep tracking: {is_sleeping_internal}")


async def test_sleep_state_tracking(manager):
    """Test sleep state tracking functionality"""
    print("\n=== Testing Sleep State Tracking ===")

    # Get sleeping models (none on a manager that has not slept anything)
    sleeping_models = manager.get_sleeping_models()
    print(f"✓ Currently sleeping models: {len(sleeping_models)}")
    assert isinstance(sleeping_models, dict)

    if sleeping_models:
        for model_name, info in sleeping_models.items():
            print(
                f"  {model_name}: sleeping for {info['sleep_duration']:.1f}s, manual: {info['manual_sleep']}"
            )

    # Get sleep candidates (this will depend on traffic_monitor)
    try:
        candidates = manager.get_sleep_candidates()
        print(f"✓ Sleep candidates: {len(candidates)}")
    except Exception as e:
        print(
            f"⚠ Could not get sleep candidates (traffic_monitor not available): {e}"
        )


async def test_config_updates(manager):
    """Test configuration updates"""
    print("\n=== Testing Configuration Updates ===")

    # Update configuration
    manager.update_config(auto_sleep_enabled=True,
                          idle_threshold_seconds=600,
                          min_sleep_duration=120)

    print("✓ Updated configuration:")
    print(f"  Auto sleep enabled: {manager.config.auto_sleep_enabled}")
    print(f"  Idle threshold: {manager.config.idle_threshold_seconds}s")
    print(f"  Min sleep duration: {manager.config.min_sleep_duration}s")

    assert manager.config.auto_sleep_enabled is True
    assert manager.config.idle_threshold_seconds == 600
    assert manager.config.min_sleep_duration == 120


async def test_api_methods_simulation(manager):
    """Test API method signatures without making actual HTTP calls"""
    print("\n=== Testing API Method Signatures ===")

    # These methods would make HTTP calls in real usage
    # Here we just test that they are properly defined
    print("✓ vLLM sleep/wake API methods are properly defined")
    assert hasattr(manager, '_call_vllm_sleep_api')
    assert hasattr(manager, '_call_vllm_wakeup_api')

    print("✓ SGLang API methods are properly defined")
    assert hasattr(manager, '_call_sglang_release_api')
    assert hasattr(manager, '_call_sglang_resume_api')

    print("✓ Common API methods")
    assert hasattr(manager, 'check_model_sleep_status')
    assert hasattr(manager, 'handle_model_wakeup_on_request')


async def test_concurrent_sleep_calls_issue_one_upstream_request(manager,
                                                                 monkeypatch):
    manager.add_vllm_model("model")
    release = asyncio.Event()
    calls = 0

    async def sleep_api(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        await release.wait()
        return True

    monkeypatch.setattr(manager, "_call_vllm_sleep_api", sleep_api)

    first = asyncio.create_task(manager.put_model_to_sleep("model"))
    second = asyncio.create_task(manager.put_model_to_sleep("model"))
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(first, second) == [True, False]
    assert calls == 1


async def test_concurrent_wakeup_calls_issue_one_upstream_request(manager,
                                                                  monkeypatch):
    manager.add_vllm_model("model")
    manager.sleeping_models["model"] = 0
    manager.config.min_sleep_duration = 0
    release = asyncio.Event()
    calls = 0

    async def wakeup_api(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        await release.wait()
        return True

    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", wakeup_api)

    first = asyncio.create_task(manager.wakeup_model("model"))
    second = asyncio.create_task(manager.wakeup_model("model"))
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(first, second) == [True, False]
    assert calls == 1


@pytest.mark.parametrize("engine,backup", [("vllm", False), ("sglang", False),
                                          ("sglang", True)])
async def test_concurrent_request_wakeups_both_succeed(manager, monkeypatch, engine, backup):
    """Requests waiting for another wakeup must proceed without repeating it."""
    getattr(manager, f"add_{engine}_model")("model")
    if engine == "sglang":
        manager.config.sglang_models_config["model"]["weights_cpu_backup"] = backup
    manager.sleeping_models["model"] = 0
    manager.config.min_sleep_duration = 0
    entered = asyncio.Event()
    release = asyncio.Event()
    second_entered = asyncio.Event()
    calls = []
    wakeup_model = manager.wakeup_model
    requests = 0

    async def tracked_wakeup(model_name, **kwargs):
        nonlocal requests
        requests += 1
        if requests == 2:
            second_entered.set()
        return await wakeup_model(model_name, **kwargs)

    async def wakeup_api(*_args, **_kwargs):
        calls.append("wake")
        entered.set()
        await release.wait()
        return True

    async def recovery(*_args, **_kwargs):
        calls.append("recovery")
        return True

    monkeypatch.setattr(manager, "wakeup_model", tracked_wakeup)
    api = "_call_vllm_wakeup_api" if engine == "vllm" else "_call_sglang_resume_api"
    monkeypatch.setattr(manager, api, wakeup_api)
    monkeypatch.setattr(manager, "_perform_sglang_model_recovery", recovery)
    first = asyncio.create_task(manager.handle_model_wakeup_on_request("model"))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        second = asyncio.create_task(manager.handle_model_wakeup_on_request("model"))
        await asyncio.wait_for(second_entered.wait(), timeout=5)
        release.set()
        assert await asyncio.wait_for(asyncio.gather(first, second), timeout=5) == [True, True]
    finally:
        release.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in (first, second) if task is not None),
                             return_exceptions=True)

    assert calls == (["wake"] if engine == "vllm" or backup else ["wake", "recovery"])
    assert not manager.is_model_sleeping("model")


async def test_request_wakeup_still_reports_upstream_failure(manager, monkeypatch):
    manager.add_vllm_model("model")
    manager.sleeping_models["model"] = 0
    manager.config.min_sleep_duration = 0

    async def failed_wakeup(*_args):
        return False

    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", failed_wakeup)
    assert not await manager.handle_model_wakeup_on_request("model")
    assert manager.is_model_sleeping("model")


async def test_request_during_sleep_transition_waits_then_wakes(manager,
                                                                monkeypatch):
    """With no hold configured, a mid-transition request waits, then wakes."""
    manager.add_vllm_model("model")
    manager.config.min_sleep_duration = 0
    sleep_release = asyncio.Event()
    sleep_calls = []
    wake_calls = []

    async def sleep_api(*_args, **_kwargs):
        sleep_calls.append(1)
        await sleep_release.wait()
        return True

    async def wake_api(*_args, **_kwargs):
        wake_calls.append(1)
        return True

    monkeypatch.setattr(manager, "_call_vllm_sleep_api", sleep_api)
    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", wake_api)

    sleep_task = asyncio.create_task(manager.put_model_to_sleep("model", manual=True))
    await asyncio.sleep(0)
    assert manager.is_model_sleeping_or_transitioning("model")
    assert not manager.is_model_sleeping("model")

    wake_task = asyncio.create_task(manager.handle_model_wakeup_on_request("model"))
    await asyncio.sleep(0)
    assert not wake_task.done(), "wakeup must wait for the sleep transition"

    sleep_release.set()
    assert await asyncio.gather(sleep_task, wake_task) == [True, True]
    assert sleep_calls == [1]
    assert wake_calls == [1]
    assert not manager.is_model_sleeping("model")
    assert not manager.is_model_sleeping_or_transitioning("model")


async def test_request_overlapping_a_manual_sleep_is_refused(manager,
                                                             monkeypatch):
    """A request that queued behind an operator sleep must not undo it.

    The sleep only records itself once its engine call returns, so a hold
    checked before the lock is stale. The request passes that check, waits for
    the sleep to land, and then wakes the model the operator just put down.
    """
    manager.add_vllm_model("model")
    manager.config.manual_sleep_hold_seconds = 60
    sleep_release = asyncio.Event()
    wake_calls = []

    async def sleep_api(*_args, **_kwargs):
        await sleep_release.wait()
        return True

    async def wake_api(*_args, **_kwargs):
        wake_calls.append(1)
        return True

    monkeypatch.setattr(manager, "_call_vllm_sleep_api", sleep_api)
    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", wake_api)

    sleep_task = asyncio.create_task(manager.put_model_to_sleep("model", manual=True))
    await asyncio.sleep(0)
    assert manager.is_model_sleeping_or_transitioning("model")
    assert not manager.is_model_sleeping("model")

    # The request arrives while the sleep API call is still in flight.
    wake_task = asyncio.create_task(manager.handle_model_wakeup_on_request("model"))
    await asyncio.sleep(0)
    assert not wake_task.done(), "wakeup must wait for the sleep transition"

    sleep_release.set()
    assert await asyncio.gather(sleep_task, wake_task) == [True, False]
    assert wake_calls == []
    assert manager.is_model_sleeping("model")
    assert manager.manual_sleep_remaining("model") > 0


async def test_explicit_wake_overlaps_a_manual_sleep(manager, monkeypatch):
    """The wake-up endpoint still overrides the hold, queued or not."""
    manager.add_vllm_model("model")
    manager.config.manual_sleep_hold_seconds = 60
    sleep_release = asyncio.Event()

    async def sleep_api(*_args, **_kwargs):
        await sleep_release.wait()
        return True

    async def wake_api(*_args, **_kwargs):
        return True

    monkeypatch.setattr(manager, "_call_vllm_sleep_api", sleep_api)
    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", wake_api)

    sleep_task = asyncio.create_task(manager.put_model_to_sleep("model", manual=True))
    await asyncio.sleep(0)
    wake_task = asyncio.create_task(manager.wakeup_model("model"))
    await asyncio.sleep(0)
    assert not wake_task.done(), "wakeup must wait for the sleep transition"

    sleep_release.set()
    assert await asyncio.gather(sleep_task, wake_task) == [True, True]
    assert not manager.is_model_sleeping("model")
    assert not manager.is_model_sleeping_or_transitioning("model")


async def test_request_wakeup_is_not_rejected_by_min_sleep_duration(
        manager, monkeypatch):
    """A request wakes the model however recently it fell asleep (503 before)."""
    manager.add_vllm_model("model")
    manager.config.min_sleep_duration = 60
    manager.sleeping_models["model"] = time.time() - 5
    wake_calls = []

    async def wake_api(*_args, **_kwargs):
        wake_calls.append(1)
        return True

    monkeypatch.setattr(manager, "_call_vllm_wakeup_api", wake_api)

    assert await manager.handle_model_wakeup_on_request("model") is True
    assert wake_calls == [1]
    assert not manager.is_model_sleeping("model")


async def test_sglang_api_methods_simulation(manager):
    """Test SGLang-specific API method behavior"""
    print("\n=== Testing SGLang API Methods Simulation ===")

    # Test configuration methods
    print("✓ SGLang model management methods:")
    assert hasattr(manager, 'add_sglang_model')
    assert hasattr(manager, 'remove_sglang_model')
    assert hasattr(manager, 'get_sglang_models')

    # Test model detection logic
    sglang_models = MODELS_CONFIG["sglang"]
    if sglang_models:
        for model_info in sglang_models:
            manager.add_sglang_model(model_info["name"], model_info["host"],
                                     model_info["port"])
        test_model = sglang_models[0]["name"]
        print(f"\n✓ Model type detection for '{test_model}':")
        is_sglang = test_model in manager.config.sglang_models_config
        print(f"  Detected as SGLang model: {is_sglang}")
        assert is_sglang
    else:
        print("\n⚠ No SGLang models found in config, skipping model detection test")


@pytest.mark.parametrize("mode", ["abort", "wait"])
async def test_vllm_sleep_level_is_sent_as_query_parameter(manager, mode):
    """vLLM's /sleep route reads ``level`` from the query string and never
    parses the body (``raw_request.query_params.get("level", "1")``), so the
    level must travel as a query parameter or the engine always sleeps at
    level 1 (issue #475). The fake server below mirrors the vLLM handler."""
    seen: Dict[str, object] = {}

    async def sleep(request: web.Request) -> web.Response:
        seen["level"] = request.query.get("level", "1")
        seen["mode"] = request.query.get("mode")
        seen["body"] = await request.text()
        return web.Response(status=200)

    app = web.Application()
    app.router.add_post("/sleep", sleep)
    async with TestServer(app) as server:
        manager.config.vllm_sleep_mode = mode
        ok = await manager._call_vllm_sleep_api(server.host, str(server.port),
                                                level=2)

    assert ok is True
    assert seen["level"] == "2"
    assert seen["mode"] == mode
    assert seen["body"] == ""


async def main():
    """Main test function"""
    print("Testing SleepManager with Real vLLM and SGLang Instances")
    print("=" * 70)

    try:
        # Run all tests
        await test_basic_functionality()
        manager = _make_manager()

        # Test vLLM functionality
        await test_real_vllm_instances(manager)
        await test_sleep_wake_functionality(manager)

        # Test SGLang functionality
        await test_sglang_configuration(manager)
        await test_sglang_sleep_wake_functionality(manager)

        # Test state tracking
        await test_sleep_state_tracking(manager)

        # Test configuration
        await test_config_updates(manager)

        # Test API methods
        await test_api_methods_simulation(manager)
        await test_sglang_api_methods_simulation(manager)

        print("\n" + "=" * 70)
        print("✅ All tests completed successfully!")
        print(
            "\nBoth vLLM and SGLang sleep/wake functionality has been tested.")
        print("Check the output above for detailed results.")

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)


@pytest.mark.parametrize("overrides", [
    {"vllm_sleep_mode": "keep"},
    {"vllm_sleep_timeout_seconds": 0},
    {"vllm_sleep_timeout_seconds": float("inf")},
])
def test_invalid_sleep_config(overrides):
    with pytest.raises(ValueError):
        SleepConfig(**overrides)


@pytest.mark.parametrize("settings, expected", [
    ({}, ("abort", 30)),
    ({"vllm_sleep_mode": "wait", "vllm_sleep_timeout_seconds": 120}, ("wait", 120)),
])
def test_sleep_config_from_yaml(settings, expected):
    from controller.frontend import _extract_sleep_config

    config = _extract_sleep_config({"sleep_manager": settings})
    assert (config.vllm_sleep_mode, config.vllm_sleep_timeout_seconds) == expected


@pytest.mark.parametrize("yaml_text", ["", "sleep_manager:\n",
                                     "sleep_manager:\n  vllm_sleep_mode: abort\n"])
async def test_sleep_mode_cli_overrides_yaml(tmp_path, monkeypatch, yaml_text):
    from controller import frontend

    config_path = tmp_path / "config.yaml"
    config_path.write_text("instances: []\n" + yaml_text)
    factory = Mock()
    factory.return_value.start = AsyncMock()
    monkeypatch.setattr(frontend, "MultiLLMFrontend", factory)
    monkeypatch.setattr(sys, "argv", ["frontend.py", "--config_path", str(config_path),
                                     "--vllm-sleep-mode", "wait"])

    await frontend.main()

    assert factory.call_args.kwargs["sleep_config"].vllm_sleep_mode == "wait"
    factory.return_value.start.assert_awaited_once()


async def test_vllm_sleep_timeout_applies_to_http_request(manager):
    started, release = asyncio.Event(), asyncio.Event()

    async def sleep(request):
        started.set()
        await release.wait()
        return web.Response()

    app = web.Application()
    app.router.add_post("/sleep", sleep)
    async with TestServer(app) as server:
        manager.config = SleepConfig(vllm_sleep_timeout_seconds=0.05)
        try:
            ok = await asyncio.wait_for(
                manager._call_vllm_sleep_api(server.host, str(server.port)), 1)
            assert started.is_set()
            assert ok is False
        finally:
            release.set()


class _FakeVllm:
    """vLLM stand-in: /sleep drains, then sleeps even if the client gave up."""

    def __init__(self, asleep=False, drain=0.0):
        self.asleep, self.drain, self.wakes = asleep, drain, 0
        self.probes = 0
        # vLLM 0.30 `wait` mode: /is_sleeping is true as soon as new work is
        # paused, before the offload ends.
        self.sleeping_while_draining = False
        self.draining = False
        self.probe_gate = None  # asyncio.Event: /is_sleeping waits for it
        self.mute = False  # True: /is_sleeping answers with an error
        app = web.Application()
        app.router.add_post("/sleep", self._sleep)
        app.router.add_post("/wake_up", self._wake_up)
        app.router.add_get("/is_sleeping", self._is_sleeping)
        app.router.add_post("/v1/completions", self._completion)
        self.server = TestServer(app)

    async def _completion(self, request):
        return web.json_response({"id": "cmpl-1", "choices": []})

    async def _sleep(self, request):
        await asyncio.shield(self._drain())
        return web.json_response({})

    async def _drain(self):
        self.draining = True
        await asyncio.sleep(self.drain)
        self.draining = False
        self.asleep = True

    async def _wake_up(self, request):
        self.wakes += 1
        self.asleep = False
        return web.json_response({})

    async def _is_sleeping(self, request):
        self.probes += 1
        if self.probe_gate is not None:
            await self.probe_gate.wait()
        if self.mute:
            return web.Response(status=500)
        return web.json_response({
            "is_sleeping":
            self.asleep or (self.sleeping_while_draining and self.draining)
        })


@pytest.fixture
async def fake_vllm():
    engine = _FakeVllm()
    async with engine.server:
        yield engine


def _manager_for(engine, **config):
    manager = SleepManager(SleepConfig(**config), traffic_monitor=TrafficMonitor())
    manager.add_vllm_model("m", "127.0.0.1", str(engine.server.port))
    return manager


async def test_timed_out_sleep_is_resynced_from_the_engine(fake_vllm):
    fake_vllm.drain = 0.3
    manager = _manager_for(fake_vllm, vllm_sleep_timeout_seconds=0.05)

    assert await manager.put_model_to_sleep("m", manual=True) is False
    await asyncio.sleep(0.4)  # the engine finishes sleeping after the client gave up
    assert fake_vllm.asleep and manager.is_model_sleeping("m")

    await manager.resync_sleep_state("m")
    assert manager.is_model_sleeping("m")
    assert await manager.wakeup_model("m") is True
    assert fake_vllm.wakes == 1 and not fake_vllm.asleep


async def test_explicit_wakeup_adopts_a_sleep_the_controller_missed(fake_vllm):
    """Controller restart: the engine sleeps, sleeping_models is empty."""
    fake_vllm.asleep = True
    manager = _manager_for(fake_vllm)

    assert await manager.wakeup_model("m") is True
    assert fake_vllm.wakes == 1 and not fake_vllm.asleep


async def test_request_after_restart_wakes_the_sleeping_engine(fake_vllm):
    fake_vllm.asleep = True
    manager = _manager_for(fake_vllm)

    await manager.resync_sleep_state("m")
    assert manager.is_model_sleeping_or_transitioning("m")
    assert await manager.handle_model_wakeup_on_request("m") is True
    assert fake_vllm.wakes == 1


async def test_restart_without_wait_override_keeps_guard(fake_vllm, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    old = _manager_for(fake_vllm, vllm_sleep_mode="wait")
    fake_vllm.sleeping_while_draining = True
    started, finish = asyncio.Event(), asyncio.Event()
    offloaded = asyncio.Event()

    async def drain():
        fake_vllm.draining = True
        started.set()
        await finish.wait()
        fake_vllm.draining = False
        fake_vllm.asleep = True
        offloaded.set()

    monkeypatch.setattr(fake_vllm, "_drain", drain)
    call = asyncio.create_task(old.put_model_to_sleep("m", manual=True))
    try:
        await asyncio.wait_for(started.wait(), 2)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        config = SleepConfig(vllm_models_config=old.get_vllm_models())
        restarted = SleepManager(config)
        await restarted.resync_sleep_state_if_needed("m")
        assert not await restarted.handle_model_wakeup_on_request("m")
        assert not await restarted.wakeup_model("m")
        assert fake_vllm.probes == fake_vllm.wakes == 0
    finally:
        finish.set()
    await asyncio.wait_for(offloaded.wait(), 2)
    assert fake_vllm.asleep
    state = restarted.get_sleep_transitions()["m"]
    assert await restarted.reconcile_unknown_sleep(
        "m", transition_id=state["transition_id"], offloaded=True)
    assert await restarted.wakeup_model("m")
    assert not SleepManager(config).get_sleep_transitions()


@pytest.mark.parametrize("status", [200, 400, 500, 504])
async def test_wait_reply_guard_survives_abort_restart(monkeypatch, tmp_path, status):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    async def sleep(request):
        return web.Response(status=status)

    app = web.Application()
    app.router.add_post("/sleep", sleep)
    async with TestServer(app) as server:
        manager = SleepManager(SleepConfig(vllm_sleep_mode="wait"))
        manager.add_vllm_model("m", server.host, str(server.port))
        assert await manager.put_model_to_sleep("m") is (status == 200)
        restarted = SleepManager(SleepConfig(vllm_models_config=manager.get_vllm_models()))
        if status in (500, 504):
            assert manager.get_sleep_transitions()["m"]["state"] == "unknown"
            assert restarted.get_sleep_transitions()["m"]["state"] == "unknown"
            assert not await restarted.wakeup_model("m")
        else:
            assert not manager.get_sleep_transitions()
            assert not restarted.get_sleep_transitions()


async def test_restart_during_wait_drain_requires_confirmation(fake_vllm):
    fake_vllm.draining = fake_vllm.sleeping_while_draining = True
    manager = _manager_for(fake_vllm, vllm_sleep_mode="wait")
    await manager.resync_sleep_state_if_needed("m")
    assert not await manager.handle_model_wakeup_on_request("m")
    assert not await manager.wakeup_model("m")
    assert fake_vllm.wakes == 0
    fake_vllm.draining = False
    fake_vllm.asleep = True
    transition = manager.get_sleep_transitions()["m"]
    assert await manager.reconcile_unknown_sleep(
        "m", transition_id=transition["transition_id"], offloaded=True)
    assert await manager.wakeup_model("m")
    assert fake_vllm.wakes == 1


@pytest.mark.parametrize("payload", [{}, {"is_sleeping": "false"}])
async def test_invalid_probe_is_not_cached_as_verified(payload):
    async def probe(request):
        return web.json_response(payload)

    app = web.Application()
    app.router.add_get("/is_sleeping", probe)
    async with TestServer(app) as server:
        manager = _make_manager()
        manager.add_vllm_model("m", server.host, str(server.port))
        await manager.resync_sleep_state_if_needed("m")
        assert "m" not in manager._verified
        assert not manager.is_model_sleeping_or_transitioning("m")
        payload = {"is_sleeping": True}
        manager._last_failed_probe["m"] -= _RESYNC_RETRY_SECONDS
        await manager.resync_sleep_state_if_needed("m")
        assert manager.is_model_sleeping("m")


async def test_awake_engine_is_not_woken_needlessly(fake_vllm):
    manager = _manager_for(fake_vllm)

    await manager.resync_sleep_state("m")
    assert not manager.is_model_sleeping("m")
    assert await manager.wakeup_model("m") is False
    assert fake_vllm.wakes == 0


async def test_resync_is_a_noop_when_the_engine_is_unreachable():
    manager = SleepManager(SleepConfig(), traffic_monitor=TrafficMonitor())
    manager.add_vllm_model("m", "127.0.0.1", "1")

    await manager.resync_sleep_state("m")
    assert not manager.is_model_sleeping("m")


async def test_resync_probes_once_until_a_sleep_call_fails(fake_vllm):
    manager = _manager_for(fake_vllm)
    probes = []
    real = manager.check_model_sleep_status

    async def counting(name, timeout=10):
        probes.append(name)
        return await real(name, timeout=timeout)

    manager.check_model_sleep_status = counting
    await manager.resync_sleep_state_if_needed("m")
    await manager.resync_sleep_state_if_needed("m")
    assert probes == ["m"]

    # A pending sleep must not re-arm probes before the final response.
    manager.config.vllm_sleep_timeout_seconds = 0.01
    fake_vllm.drain = 0.2
    await manager.put_model_to_sleep("m")
    probes.clear()
    await manager.resync_sleep_state_if_needed("m")
    assert probes == []
    await asyncio.sleep(0.3)
    assert manager.is_model_sleeping("m")


async def test_concurrent_first_requests_share_one_probe(fake_vllm, monkeypatch):
    manager = _manager_for(fake_vllm)
    probes = []
    real = manager.check_model_sleep_status

    async def counting(name, timeout=10):
        probes.append(name)
        await asyncio.sleep(0.05)
        return await real(name, timeout=timeout)

    monkeypatch.setattr(manager, "check_model_sleep_status", counting)
    await asyncio.gather(
        *(manager.resync_sleep_state_if_needed("m") for _ in range(12)))
    assert probes == ["m"]


async def test_unknown_model_is_verified_without_a_probe(monkeypatch):
    manager = SleepManager(SleepConfig(), traffic_monitor=TrafficMonitor())
    probe = AsyncMock(return_value=None)
    monkeypatch.setattr(manager, "check_model_sleep_status", probe)
    await manager.resync_sleep_state_if_needed("u")
    probe.assert_not_awaited()
    assert "u" in manager._verified and "u" not in manager._model_locks


@pytest.mark.parametrize("status,mode",
                         [(True, "abort"), (False, "abort"), (True, "wait")])
async def test_sglang_model_is_probed_for_sleep_state(monkeypatch, status, mode):
    manager = SleepManager(SleepConfig(vllm_sleep_mode=mode),
                           traffic_monitor=TrafficMonitor())
    manager.config.sglang_models_config["s"] = {"host": "127.0.0.1", "port": "1"}
    probe = AsyncMock(return_value=status)
    monkeypatch.setattr(manager, "check_model_sleep_status", probe)
    await manager.resync_sleep_state_if_needed("s")
    probe.assert_awaited_once_with("s", timeout=2)
    assert manager.is_model_sleeping("s") is status and "s" in manager._verified
    assert "s" not in manager._unknown_sleeps


async def test_sglang_probe_without_an_answer_is_retried():
    headers = {"X-KVCached-Memory-Released": "unknown"}

    async def model_info(request):
        return web.json_response({}, headers=headers)

    app = web.Application()
    app.router.add_get("/model_info", model_info)
    async with TestServer(app) as server:
        manager = SleepManager(SleepConfig(), traffic_monitor=TrafficMonitor())
        manager.config.sglang_models_config["s"] = {"host": server.host, "port": server.port}
        await manager.resync_sleep_state_if_needed("s")
        assert "s" not in manager._verified
        headers["X-KVCached-Memory-Released"] = "0"
        manager._last_failed_probe["s"] -= _RESYNC_RETRY_SECONDS
        await manager.resync_sleep_state_if_needed("s")
        assert "s" in manager._verified and not manager.is_model_sleeping("s")


async def test_mute_engine_is_probed_once_with_a_short_timeout(fake_vllm):
    fake_vllm.mute = True
    manager = _manager_for(fake_vllm)
    probes = []
    real = manager.check_model_sleep_status

    async def counting(name, timeout=10):
        probes.append((name, timeout))
        return await real(name, timeout=timeout)

    manager.check_model_sleep_status = counting
    await manager.resync_sleep_state_if_needed("m")
    await manager.resync_sleep_state_if_needed("m")
    assert probes == [("m", 2)]
    assert "m" not in manager._verified

    # once the retry window is over, the next request probes again
    manager._last_failed_probe["m"] -= _RESYNC_RETRY_SECONDS
    await manager.resync_sleep_state_if_needed("m")
    assert probes == [("m", 2), ("m", 2)]


async def test_request_wakes_engine_whose_sleep_call_timed_out(fake_vllm):
    fake_vllm.drain = 0.3
    manager = _manager_for(fake_vllm, vllm_sleep_timeout_seconds=0.05)
    router = LLMRouter(
        {"models": {"m": {"endpoint": {"host": "127.0.0.1", "port": fake_vllm.server.port}}}},
        sleep_manager=manager,
        traffic_monitor=TrafficMonitor(),
    )

    assert await manager.put_model_to_sleep("m") is False
    await asyncio.sleep(0.4)  # the engine went to sleep after the client gave up
    assert fake_vllm.asleep and manager.is_model_sleeping("m")

    result = await asyncio.wait_for(router.route_request("m", {"model": "m"}), 5)
    assert result == {"id": "cmpl-1", "choices": []}
    assert fake_vllm.wakes == 1 and not fake_vllm.asleep


@pytest.mark.parametrize("backup", [False, True])
async def test_sglang_wakeup_uses_cpu_backup_when_enabled(manager, backup):
    calls = []

    async def resume(request):
        calls.append("resume")
        return web.Response()

    async def reload(request):
        calls.append("reload")
        assert await request.json() == {"model_path": "model"}
        return web.json_response({"success": True})

    app = web.Application()
    app.router.add_post("/resume_memory_occupation", resume)
    app.router.add_post("/update_weights_from_disk", reload)
    async with TestServer(app) as server:
        manager.add_sglang_model("model", server.host, str(server.port),
                                 weights_cpu_backup=backup)
        manager.sleeping_models["model"] = 0
        assert await manager.handle_model_wakeup_on_request("model")
    assert calls == (["resume"] if backup else ["resume", "reload"])
    assert not manager.is_model_sleeping("model")


@pytest.mark.parametrize("args,expected", [
    ("--port 30000 --enable-memory-saver --enable-weights-cpu-backup", True),
    (["--port=30000", "--enable-weights-cpu-backup"], True),
    (["--port=30000", "--enable-memory-saver", ["--enable-weights-cpu-backup"]], True),
    ([["--port", "30000"], ["--enable-weights-cpu-backup"]], True),
    (["--port 30000", "--enable-memory-saver"], False),
])
def test_yaml_detects_sglang_weights_cpu_backup(args, expected):
    from controller.frontend import _extract_sleep_config

    config = _extract_sleep_config({"instances": [{
        "model": "model", "engine": "sglang", "engine_args": args,
    }]})
    assert config.sglang_models_config["model"]["weights_cpu_backup"] is expected


def _router_for(engine, manager):
    return LLMRouter(
        {"models": {"m": {"endpoint": {"host": "127.0.0.1", "port": engine.server.port}}}},
        sleep_manager=manager,
        traffic_monitor=manager.traffic_monitor,
    )


async def test_wake_before_a_timed_out_sleep_ends_is_refused(fake_vllm):
    """The engine reports "sleeping" while it still drains; a wake sent then
    would be followed by the sleep and leave the engine asleep."""
    fake_vllm.drain = 0.3
    fake_vllm.sleeping_while_draining = True
    manager = _manager_for(fake_vllm, vllm_sleep_timeout_seconds=0.05)
    router = _router_for(fake_vllm, manager)

    assert await manager.put_model_to_sleep("m") is False
    assert fake_vllm.draining and manager.is_model_sleeping_or_transitioning("m")
    assert await manager.wakeup_model("m") is False
    assert await manager.handle_model_wakeup_on_request("m") is False
    assert fake_vllm.wakes == 0

    await asyncio.sleep(0.4)  # the last in-flight request is done, offload ends
    assert fake_vllm.asleep and manager.is_model_sleeping("m")
    assert await manager.wakeup_model("m") is True
    assert fake_vllm.wakes == 1 and not fake_vllm.asleep
    assert await router.route_request("m", {"model": "m"})


async def test_long_drain_stays_pending_past_old_client_timeout_cap(
        fake_vllm, monkeypatch):
    # The configured caller timeout may expire, but the engine request must
    # keep running without a total client timeout.
    request_timeouts = []
    original_post = aiohttp.ClientSession.post

    def record_timeout(session, *args, **kwargs):
        request_timeouts.append(kwargs["timeout"])
        return original_post(session, *args, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "post", record_timeout)
    fake_vllm.drain = 0.3
    manager = _manager_for(fake_vllm, vllm_sleep_timeout_seconds=0.01)

    assert await manager.put_model_to_sleep("m", manual=True) is False
    assert request_timeouts[0].total is None
    await asyncio.sleep(0.1)
    assert fake_vllm.draining
    assert manager.is_model_sleeping_or_transitioning("m")
    assert await manager.wakeup_model("m") is False
    assert fake_vllm.wakes == 0

    await asyncio.sleep(0.3)
    assert fake_vllm.asleep and manager.is_model_sleeping("m")
    assert await manager.wakeup_model("m") is True
    assert fake_vllm.wakes == 1 and not fake_vllm.asleep


async def test_concurrent_requests_to_a_sleeping_engine_probe_and_wake_once(
        fake_vllm):
    fake_vllm.asleep = True
    manager = _manager_for(fake_vllm)
    router = _router_for(fake_vllm, manager)

    results = await asyncio.wait_for(
        asyncio.gather(*(router.route_request("m", {"model": "m"})
                         for _ in range(12))), 10)

    assert results == [{"id": "cmpl-1", "choices": []}] * 12
    assert fake_vllm.probes == 1
    assert fake_vllm.wakes == 1


async def test_cancelled_probe_does_not_leave_the_request_in_flight(fake_vllm):
    fake_vllm.probe_gate = asyncio.Event()
    manager = _manager_for(fake_vllm)
    router = _router_for(fake_vllm, manager)

    task = asyncio.ensure_future(router.route_request("m", {"model": "m"}))
    while fake_vllm.probes == 0:
        await asyncio.sleep(0.01)
    assert manager.traffic_monitor.get_model_stats("m").inflight_requests == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    fake_vllm.probe_gate.set()
    assert manager.traffic_monitor.get_model_stats("m").inflight_requests == 0


@pytest.mark.parametrize("failure", ["stalled", "gateway_timeout"])
async def test_unanswered_sleep_requires_confirmation(failure, monkeypatch):
    from controller import sleep_manager

    release = asyncio.Event()

    async def sleep(request):
        if failure == "stalled":
            await release.wait()
        return web.Response(status=504)

    app = web.Application()
    app.router.add_post("/sleep", sleep)
    async with TestServer(app) as server:
        monkeypatch.setattr(sleep_manager, "_SLEEP_REPLY_GRACE_SECONDS", 0.02)
        timeout = 0.01 if failure == "stalled" else 2
        manager = SleepManager(SleepConfig(vllm_sleep_timeout_seconds=timeout))
        manager.add_vllm_model("m", server.host, str(server.port))
        try:
            assert not await manager.put_model_to_sleep("m", manual=True)
            for _ in range(200):
                state = manager.get_sleep_transitions()["m"]
                if state["state"] == "unknown":
                    break
                await asyncio.sleep(0.01)
            assert state["state"] == "unknown"
            assert not await manager.wakeup_model("m")
            assert await manager.reconcile_unknown_sleep(
                "m", transition_id=state["transition_id"], offloaded=False)
            assert not manager.is_model_sleeping_or_transitioning("m")
        finally:
            release.set()
            await manager.stop()


@pytest.fixture
async def disconnected_sleep_api(timeout, monkeypatch):
    from controller import frontend

    monkeypatch.setattr(frontend, "set_ulimit", lambda: None)
    release = asyncio.Event()
    wakes = []

    async def disconnect(request):
        await release.wait()
        request.transport.close()
        return web.Response()

    async def wake_up(request):
        wakes.append(1)
        return web.Response()

    async def complete(request):
        return web.json_response({"choices": []})

    app = web.Application()
    app.router.add_post("/sleep", disconnect)
    app.router.add_post("/wake_up", wake_up)
    app.router.add_post("/v1/completions", complete)
    async with TestServer(app) as server:
        endpoint = {"host": server.host, "port": server.port}
        config = frontend.SleepConfig(vllm_sleep_timeout_seconds=timeout)
        api = frontend.MultiLLMFrontend(0, {"models": {"m": {"endpoint": endpoint}}}, config)
        api.sleep_manager.add_vllm_model("m", server.host, str(server.port))
        async with TestClient(TestServer(api.app)) as client:
            try:
                yield api, client, release, wakes
            finally:
                release.set()
                await api.sleep_manager.stop()
                await api.router.close()


@pytest.mark.parametrize("offloaded", [True, False])
@pytest.mark.parametrize("timeout", [0.01, 2])
async def test_disconnect_keeps_manual_sleep_guarded(
        timeout, offloaded, disconnected_sleep_api):
    api, client, release, wakes = disconnected_sleep_api

    async def transitions():
        response = await client.get("/sleep/status")
        return (await response.json())["sleep_transitions"]

    async def infer():
        return (await client.post("/v1/completions", json={"model": "m"})).status

    path = "/action/reconcile_sleep/m"
    if timeout > 1:
        release.set()
    assert (await client.post("/action/sleep/m")).status == 400
    if not release.is_set():
        assert await transitions() == {"m": {"state": "pending"}}
        assert await infer() == 503
        assert (await client.post("/action/wakeup/m")).status == 400
        stale = {"transition_id": "old", "offloaded": False}
        assert (await client.post(path, json=stale)).status == 409
        release.set()

    for _ in range(200):
        state = (await transitions())["m"]
        if state["state"] == "unknown":
            break
        await asyncio.sleep(0.01)
    assert state["state"] == "unknown"
    confirmation = {"transition_id": state["transition_id"], "offloaded": offloaded}
    invalid = dict(confirmation, offloaded="false")
    assert (await client.post(path, json=invalid)).status == 400
    assert (await client.post("/action/wakeup/m")).status == 400
    assert await infer() == 503
    assert (await client.post(path, json=confirmation)).status == 200
    assert await transitions() == {}
    assert not wakes
    if offloaded:
        assert "m" in api.sleep_manager.manual_sleep_models
        assert await infer() == 503
        assert (await client.post("/action/wakeup/m")).status == 200
    assert await infer() == 200
    assert len(wakes) == int(offloaded)
    # A delayed retry cannot clear a later lost reply.
    api.sleep_manager.config.vllm_sleep_timeout_seconds = 2
    assert (await client.post("/action/sleep/m")).status == 400
    assert (await client.post(path, json=confirmation)).status == 409
    assert await infer() == 503


async def test_pending_manual_sleep_skips_stale_probe(fake_vllm):
    fake_vllm.drain = 0.15
    manager = _manager_for(fake_vllm, vllm_sleep_timeout_seconds=0.01)
    assert not await manager.put_model_to_sleep("m", manual=True)
    fake_vllm.probe_gate = asyncio.Event()
    probe = asyncio.create_task(manager.resync_sleep_state("m"))
    await asyncio.sleep(0.25)
    fake_vllm.probe_gate.set()
    await probe
    assert fake_vllm.probes == 0
    assert "m" in manager.manual_sleep_models
    assert manager.is_model_sleeping("m")


async def test_connect_failure_does_not_leave_unknown_sleep(fake_vllm, monkeypatch):
    manager = _manager_for(fake_vllm)
    error = aiohttp.ClientConnectorError(Mock(), OSError("no connection"))
    monkeypatch.setattr(aiohttp.ClientSession, "post", Mock(side_effect=error))
    assert not await manager.put_model_to_sleep("m", manual=True)
    assert not manager.is_model_sleeping_or_transitioning("m")


async def test_connect_timeout_allows_next_request(fake_vllm, monkeypatch):
    manager = _manager_for(fake_vllm)
    with monkeypatch.context() as patch:
        # Let aiohttp translate the connector timeout to its own exception.
        connect = AsyncMock(side_effect=asyncio.TimeoutError())
        patch.setattr(aiohttp.TCPConnector, "_create_connection", connect)
        assert not await manager.put_model_to_sleep("m", manual=True)
        assert connect.await_count > 0
    assert not manager.is_model_sleeping_or_transitioning("m")
    router = _router_for(fake_vllm, manager)
    try:
        assert await router.route_request("m", {"model": "m"})
        assert not fake_vllm.asleep and fake_vllm.wakes == 0
    finally:
        await router.close()


async def test_cancelled_sleep_blocks_until_confirmed_offload(fake_vllm):
    fake_vllm.drain = 0.1
    manager = _manager_for(fake_vllm)
    call = asyncio.create_task(manager.put_model_to_sleep("m", manual=True))
    for _ in range(100):
        if fake_vllm.draining:
            break
        await asyncio.sleep(0.005)
    assert fake_vllm.draining
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert not await manager.handle_model_wakeup_on_request("m")
    await asyncio.sleep(0.2)
    assert fake_vllm.asleep
    transition = manager.get_sleep_transitions()["m"]
    assert await manager.reconcile_unknown_sleep(
        "m", transition_id=transition["transition_id"], offloaded=True)
    assert await manager.wakeup_model("m")
