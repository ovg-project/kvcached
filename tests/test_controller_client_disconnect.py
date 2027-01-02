# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""What the controller does when a client leaves before it gets an answer.

The engine must see the disconnect, or it keeps generating for nobody. Sleep,
wake and kvcached control calls must not be cut off halfway.
"""

import asyncio
import contextlib
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module  # noqa: E402
from sleep_manager import SleepConfig  # noqa: E402


class _FakeEngine:
    """Records calls; handlers named in ``gates`` block until released."""

    def __init__(self, *gated):
        self.gates = {name: asyncio.Event() for name in gated}
        self.calls = []
        self.started = asyncio.Event()
        self.aborted = asyncio.Event()
        self.app = web.Application()
        for name in ("v1/completions", "sleep", "wake_up",
                     "resume_memory_occupation", "update_weights_from_disk"):
            self.app.router.add_post(f"/{name}", self._handler(name))
        self.app.router.add_get("/is_sleeping", self._is_sleeping)

    async def _is_sleeping(self, request):
        return web.json_response({"is_sleeping": False})

    def _handler(self, name):
        async def handle(request):
            self.calls.append(name)
            if name in self.gates:
                self.started.set()
                try:
                    await self.gates[name].wait()
                except asyncio.CancelledError:
                    self.aborted.set()
                    raise
            return web.json_response({"choices": []})

        return handle


class _SlowKVClient:
    """Blocks in ``apply`` like a control call waiting on the ledger lock."""

    available = True

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def apply(self, ipc_name, **fields):
        self.started.set()
        self.release.wait(5)
        return {"available": True, "accepted": True, "status": "accepted"}


class _FakePolicy:
    targets = {"m": None}

    def __init__(self):
        self.lock = asyncio.Lock()
        self.released = []

    async def start(self):
        pass

    async def stop(self):
        pass

    def lock_for(self, model_name):
        return self.lock

    def release(self, model_name, reason):
        self.released.append(model_name)

    def state(self, model_name):
        return {}


@asynccontextmanager
async def _controller(engine, kind="vllm", kv_client=None):
    """Run ``MultiLLMFrontend.start()``, as ``python frontend.py`` does."""
    async with TestServer(engine.app, handler_cancellation=True) as server:
        address = {"host": "127.0.0.1", "port": server.port}
        config = SleepConfig(
            manual_sleep_hold_seconds=0,
            vllm_models_config={"m": address} if kind == "vllm" else {},
            sglang_models_config={"m": address} if kind == "sglang" else {})
        port = unused_port()
        frontend = frontend_module.MultiLLMFrontend(
            port, {"models": {"m": {"endpoint": address}}}, config,
            kv_instances={"m": "ipc"}, kv_client=kv_client)
        if kv_client is not None:
            frontend.kv_policy = _FakePolicy()
        task = asyncio.create_task(frontend.start())
        try:
            async with aiohttp.ClientSession(
                    f"http://127.0.0.1:{port}") as client:
                while True:
                    try:
                        async with client.get("/health"):
                            break
                    except aiohttp.ClientConnectorError:
                        assert not task.done(), task
                        await asyncio.sleep(0.01)
                yield frontend, client
        finally:
            for gate in engine.gates.values():
                gate.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def _post(client, path, body=None):
    async with client.post(path, json=body) as response:
        return response.status


async def _leave_once(client, path, started, body=None):
    """Start a POST and drop its connection once the engine is working on it."""
    call = asyncio.create_task(_post(client, path, body))
    await asyncio.wait_for(started, 5)
    call.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await call


async def _until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), 5)


@pytest.mark.parametrize("stream", [False, True])
async def test_engine_sees_a_client_leave_before_the_response(stream):
    engine = _FakeEngine("v1/completions")
    async with _controller(engine) as (frontend, client):
        await _leave_once(client, "/v1/completions", engine.started.wait(),
                          {"model": "m", "stream": stream})

        await asyncio.wait_for(engine.aborted.wait(), 5)
        stats = frontend.traffic_monitor.get_model_stats("m")
        await _until(lambda: stats.inflight_requests == 0)
        assert stats.failed_requests == 1


async def test_wake_finishes_after_the_client_that_caused_it_leaves():
    engine = _FakeEngine("update_weights_from_disk")
    async with _controller(engine, "sglang") as (frontend, client):
        manager = frontend.sleep_manager
        manager._record_sleep("m", manual=False)
        await _leave_once(client, "/v1/completions", engine.started.wait(),
                          {"model": "m"})
        stats = frontend.traffic_monitor.get_model_stats("m")
        await _until(lambda: stats.inflight_requests == 0)

        following = asyncio.create_task(
            _post(client, "/v1/completions", {"model": "m"}))
        await _until(lambda: stats.inflight_requests == 1)
        engine.gates["update_weights_from_disk"].set()

        assert await following == 200
        assert engine.calls == ["resume_memory_occupation",
                                "update_weights_from_disk", "v1/completions"]


@pytest.mark.parametrize("action,call", [("sleep", "sleep"),
                                         ("wakeup", "wake_up")])
async def test_sleep_actions_finish_after_the_operator_leaves(action, call):
    engine = _FakeEngine(call)
    async with _controller(engine) as (frontend, client):
        manager = frontend.sleep_manager
        if action == "wakeup":
            manager._record_sleep("m", manual=True)
        await _leave_once(client, f"/action/{action}/m", engine.started.wait())
        # Let the controller notice the disconnect before the engine answers.
        await asyncio.sleep(0.1)
        assert manager._is_transitioning("m")
        engine.gates[call].set()

        await _until(lambda: not manager._is_transitioning("m"))
        assert manager.is_model_sleeping("m") is (action == "sleep")
        assert engine.calls == [call]


async def test_kv_action_still_overrides_the_policy_after_the_operator_leaves():
    kv_client = _SlowKVClient()
    async with _controller(_FakeEngine(), kv_client=kv_client) as (frontend,
                                                                   client):
        policy = frontend.kv_policy
        await _leave_once(client, "/kv/action/m",
                          asyncio.to_thread(kv_client.started.wait, 5),
                          {"priority": 1})
        await asyncio.sleep(0.1)
        assert policy.lock.locked()
        kv_client.release.set()

        await _until(lambda: not policy.lock.locked())
        assert policy.released == ["m"]
