# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""A model health check must not probe a sleeping or suspending engine."""

import asyncio
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

from frontend import MultiLLMFrontend  # noqa: E402
from sleep_manager import SleepConfig  # noqa: E402


@pytest.mark.parametrize("accepted", [True, False])
async def test_health_during_and_after_sleep(accepted):
    probes: list[str] = []
    started = asyncio.Event()
    finish = asyncio.Event()

    async def health(request):
        probes.append(request.path)
        return web.Response(text="ok")

    async def sleep(request):
        started.set()
        await finish.wait()
        return web.Response(status=200 if accepted else 500)

    async def wake(request):
        return web.Response()

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/sleep", sleep)
    app.router.add_post("/wake_up", wake)

    async with TestServer(app) as engine:
        endpoint = {"host": "127.0.0.1", "port": str(engine.port)}
        url = f"http://127.0.0.1:{engine.port}"
        frontend = MultiLLMFrontend(
            port=0,
            model_config_json={"models": {"m": {"endpoint": endpoint}}},
            sleep_config=SleepConfig(vllm_models_config={"m": endpoint}),
        )
        try:
            async with TestClient(TestServer(frontend.app)) as client:
                async def get(path):
                    async with client.get(path) as response:
                        assert response.status == 200
                        return await response.json()

                async def assert_not_ready():
                    assert (await get("/health/m"))["health"][url] is False
                    assert (await get("/health/all"))["health"]["m"][url] is False
                    assert probes == []

                pending = asyncio.ensure_future(client.post("/action/sleep/m"))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    await assert_not_ready()
                    assert not (await get("/sleep/status"))["sleeping_models"]
                finally:
                    finish.set()
                    result = await pending
                    result.release()
                assert result.status == (200 if accepted else 400)
                sleeping = (await get("/sleep/status"))["sleeping_models"]
                assert ("m" in sleeping) is accepted
                if accepted:
                    await assert_not_ready()
                    async with client.post("/action/wakeup/m") as response:
                        assert response.status == 200

                assert (await get("/health/m"))["health"][url] is True
                assert probes == ["/health"]
        finally:
            await frontend.router.close()
