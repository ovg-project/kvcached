# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""The /action/* routes change model state and are restricted.

Without KVCACHED_CONTROLLER_ADMIN_TOKEN only loopback clients may call them.
With it, every caller must send the bearer token. Other routes are unchanged.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module  # noqa: E402
from sleep_manager import SleepConfig  # noqa: E402

TOKEN_ENV = "KVCACHED_CONTROLLER_ADMIN_TOKEN"
MODELS = {"models": {"m": {"endpoint": {"host": "127.0.0.1", "port": 9}}}}


@web.middleware
async def _as_remote(request, handler):
    """Let a test choose the client address the server sees."""
    remote = request.headers.get("X-Test-Remote")
    return await handler(request.clone(remote=remote) if remote else request)


@asynccontextmanager
async def _frontend(monkeypatch, token=None):
    if token is None:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(TOKEN_ENV, token)
    frontend = frontend_module.MultiLLMFrontend(
        port=0, model_config_json=MODELS, sleep_config=SleepConfig())
    calls = []

    async def put_model_to_sleep(model_name, manual=False):
        calls.append(model_name)
        return True

    monkeypatch.setattr(frontend.sleep_manager, "put_model_to_sleep",
                        put_model_to_sleep)
    frontend.app.middlewares.insert(0, _as_remote)
    server = TestServer(frontend.app)
    await server.start_server()
    try:
        yield server.port, calls
    finally:
        await server.close()
        await frontend.router.close()


async def _request(port, method, path, remote=None, auth=None):
    headers = {}
    if remote:
        headers["X-Test-Remote"] = remote
    if auth:
        headers["Authorization"] = auth
    async with aiohttp.ClientSession() as session:
        async with session.request(method, f"http://127.0.0.1:{port}{path}",
                                   headers=headers) as response:
            return response.status


@pytest.mark.parametrize("remote", [None, "::1", "::ffff:127.0.0.1"])
async def test_loopback_clients_may_act_without_a_token(monkeypatch, remote):
    async with _frontend(monkeypatch) as (port, calls):
        assert await _request(port, "POST", "/action/sleep/m", remote) == 200
    assert calls == ["m"]


async def test_remote_clients_may_not_act_without_a_token(monkeypatch):
    async with _frontend(monkeypatch) as (port, calls):
        assert await _request(port, "POST", "/action/sleep/m", "10.0.0.5") == 403
        assert await _request(port, "POST", "/action/wakeup/m", "10.0.0.5") == 403
        assert await _request(port, "GET", "/health", "10.0.0.5") == 200
    assert calls == []


async def test_token_is_required_from_every_client(monkeypatch):
    async with _frontend(monkeypatch, token="s3cret") as (port, calls):
        assert await _request(port, "POST", "/action/sleep/m") == 401
        assert await _request(port, "POST", "/action/sleep/m",
                              auth="Bearer wrong") == 401
        assert await _request(port, "POST", "/action/sleep/m", "10.0.0.5",
                              auth="Bearer s3cret") == 200
    assert calls == ["m"]
