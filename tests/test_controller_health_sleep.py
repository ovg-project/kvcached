# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""A health check must not probe the engine of a sleeping model.

A health request can fail a sleeping engine, so the router reports the model
as "sleeping" instead, in the usual 200 response, and leaves it asleep.
"""

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module  # noqa: E402
from router import LLMRouter  # noqa: E402
from sleep_manager import SleepConfig, SleepManager  # noqa: E402
from traffic_monitor import TrafficMonitor  # noqa: E402


@asynccontextmanager
async def _engine(probes):
    async def health(request):
        probes.append(request.path)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/health", health)
    server = TestServer(app)
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


def _router(port):
    models = {"models": {"m": {"endpoint": {"host": "127.0.0.1", "port": port}}}}
    sleep_manager = SleepManager(SleepConfig(), traffic_monitor=TrafficMonitor())
    return LLMRouter(models, sleep_manager=sleep_manager,
                     traffic_monitor=TrafficMonitor()), sleep_manager


async def test_awake_model_is_probed():
    probes: list[str] = []
    async with _engine(probes) as port:
        router, _ = _router(port)
        try:
            status = await router.health_check("m")
        finally:
            await router.close()
    assert list(status.values()) == [True]
    assert probes == ["/health"]


async def test_sleeping_model_is_reported_without_a_probe():
    probes: list[str] = []
    async with _engine(probes) as port:
        router, sleep_manager = _router(port)
        sleep_manager.sleeping_models["m"] = time.time()
        try:
            status = await router.health_check("m")
            all_status = await router.health_check("all")

            frontend = object.__new__(frontend_module.MultiLLMFrontend)
            frontend.router = router
            request = type("Request", (), {"match_info": {"model_name": "m"}})()
            response = await frontend.handle_model_health(request)
        finally:
            await router.close()
    assert list(status.values()) == ["sleeping"]
    assert list(all_status["m"].values()) == ["sleeping"]
    assert response.status == 200
    assert list(json.loads(response.text)["health"].values()) == ["sleeping"]
    assert probes == []
    assert "m" in sleep_manager.sleeping_models
