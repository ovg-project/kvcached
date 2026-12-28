# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""An SGLang sleep belongs to the process that released the memory (#693)."""

import asyncio
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from test_controller_errors import _frontend, _post, _router, frontend_module

from kvcached.integration.sglang.instance_id import INSTANCE_HEADER, _route_path, patch_http_server


@pytest.mark.parametrize("root,path,expected", [
    ("/llm", "/llm", "/"),
    ("/llm/", "/llm/health", "/health"),
    ("/llm/", "/llm//health", "/health"),
    ("/llm/", "/llm///health", "//health"),
    ("/llm", "/llm2/health", "/llm2/health"),
    ("/llm", "/health", "/health"),
    ("/", "/health", "/health"),
    ("/", "//health", "/health"),
    ("", "//health", "//health"),
])
def test_route_path_strips_only_a_complete_root(root, path, expected):
    assert _route_path({"root_path": root, "path": path}) == expected


@pytest.mark.parametrize("native_id", [None, "", "sglang-0.5.20", "sglang-1.0.0"])
@pytest.mark.parametrize("root_path", ["", "/llm", "/llm/", "/"])
async def test_instance_header_is_stable_until_restart(native_id, root_path):
    manager = SimpleNamespace(server_status="starting", gracefully_exit=False)
    state = SimpleNamespace(tokenizer_manager=manager)
    server = Mock()
    server.ServerStatus.Starting = "starting"
    server.get_global_state.return_value = state
    patch_http_server(server)
    middleware = server.app.add_middleware.call_args.args[0]
    header = INSTANCE_HEADER.lower().encode()

    def launch():
        ports = SimpleNamespace()
        if native_id is not None:
            ports.instance_id = native_id
        state.scheduler_info = {}
        server._setup_and_run_http_server(None, manager, None, ports, [state.scheduler_info])

    def scope(path, headers):
        method = "POST" if path in ("/release_memory_occupation", "/resume_memory_occupation",
                                    "/update_weights_from_disk") else "GET"
        return {"type": "http", "method": method, "root_path": root_path,
                "path": root_path + path, "headers": headers}

    async def request(path, headers=(), status=200):
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": status, "headers": []})

        send = AsyncMock()
        await middleware(app)(scope(path, headers), None, send)
        return dict(send.call_args.args[0]["headers"]).get(header)

    launch()
    assert await request("/model_info") is None  # Warmup can already return 200.
    manager.server_status = "up"
    released = await request("/release_memory_occupation")
    assert released
    for path in ("/model_info", "/health", "/health_generate", "/ready"):
        assert await request(path) == released
    assert await request("/health", status=503) is None
    assert await request("/custom", [(header, released)]) == released
    assert await request("/v1/completions") is None
    manager.server_status = "unhealthy"
    assert await request("/model_info") == released
    manager.gracefully_exit = True
    assert await request("/model_info") is None
    manager.gracefully_exit = False
    if native_id:
        assert released == native_id.encode()
    else:
        launch()
        assert await request("/model_info") != released

    # Stale probes and recovery calls must stop before reaching the handler.
    for path in ("/model_info", "/health", "/health_generate", "/ready", "/custom",
                 "/release_memory_occupation", "/resume_memory_occupation",
                 "/update_weights_from_disk"):
        app = AsyncMock()
        server.Response = Mock(return_value=AsyncMock())
        await middleware(app)(scope(path, [(header, b"old")]), None, AsyncMock())
        server.Response.assert_called_once_with(status_code=409)
        server.Response.return_value.assert_awaited_once()
        app.assert_not_awaited()


@pytest.mark.parametrize("root_path", ["/llm", "/llm/", "/", "/a/b"])
async def test_restart_behind_uvicorn_root_path(monkeypatch, root_path):
    fastapi = pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from starlette.requests import Request

    @asynccontextmanager
    async def backend(sock):
        app = fastapi.FastAPI()
        calls = []
        released = False

        @app.post("/release_memory_occupation")
        @app.post("/resume_memory_occupation")
        @app.post("/update_weights_from_disk")
        @app.get("/model_info")
        @app.get("/health")
        @app.post("/v1/completions")
        async def handle(request: Request):
            nonlocal released
            calls.append(request.scope["path"])
            route = request.scope["route"].path
            if route == "/release_memory_occupation":
                released = True
            if route == "/resume_memory_occupation" and not released:
                raise fastapi.HTTPException(409, "resume without release")
            return {"choices": []}

        manager = SimpleNamespace(server_status="up", gracefully_exit=False)
        state = SimpleNamespace(tokenizer_manager=manager, scheduler_info={})
        server = Mock(app=app, Response=fastapi.Response)
        server.get_global_state.return_value = state
        patch_http_server(server)
        server._setup_and_run_http_server(None, manager, None, SimpleNamespace(),
                                          [state.scheduler_info])
        config = uvicorn.Config(app, root_path=root_path, log_config=None, ws="none", lifespan="off")
        worker = uvicorn.Server(config)
        task = asyncio.create_task(worker.serve(sockets=[sock.dup()]))
        try:
            yield calls
        finally:
            worker.should_exit = True
            await task

    # Keep the port reserved while replacing the server and all its state.
    with socket.create_server(("127.0.0.1", 0)) as sock:
        host, port = sock.getsockname()
        model = {"host": host, "port": port}
        monkeypatch.setattr(frontend_module, "set_ulimit", lambda: None)
        frontend = frontend_module.MultiLLMFrontend(
            0, {"m": model},
            frontend_module.SleepConfig(min_sleep_duration=0, sglang_models_config={"m": model}),
        )
        try:
            async with TestServer(frontend.app) as controller:
                async with backend(sock) as original:
                    status, _ = await _post(controller.port, "/action/sleep/m")
                    assert status == 200
                    assert original == [root_path + "/release_memory_occupation"]
                async with backend(sock) as replacement:
                    results = [await _post(controller.port, "/v1/completions",
                                           {"model": "m", "prompt": "hi"}) for _ in range(2)]
                    assert [status for status, _ in results] == [200, 200], replacement
                    assert replacement == [root_path + path for path in (
                        "/model_info", "/health", "/v1/completions", "/v1/completions"
                    )]
        finally:
            await frontend.router.close()


@pytest.fixture
async def engine():
    backend = SimpleNamespace(instance="original", status=200, calls=[], blocked=None,
                              block_path="/model_info", health_status=200, health_id=None)

    async def dispatch(request):
        backend.calls.append(request.path)
        if backend.blocked and request.path == backend.block_path:
            backend.blocked.set()
            await backend.unblock.wait()
        if request.path == "/model_info" and backend.status is None:
            request.transport.close()
            return web.Response()
        if request.path in ("/health", "/custom"):
            instance = backend.health_id if backend.health_id is not None else backend.instance
            return web.Response(status=backend.health_status, headers={INSTANCE_HEADER: instance})
        if request.path in ("/resume_memory_occupation", "/update_weights_from_disk"):
            assert request.headers.get(INSTANCE_HEADER) == backend.instance
        headers = {INSTANCE_HEADER: backend.instance} if backend.instance else {}
        return web.json_response({"choices": []}, status=backend.status, headers=headers)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", dispatch)
    async with TestServer(app) as server:
        router = _router(server.port, ["m"])
        backend.router = router
        backend.manager = router.sleep_manager
        backend.manager.config.min_sleep_duration = 0
        backend.manager.add_sglang_model("m", server.host, str(server.port))
        try:
            yield backend
        finally:
            await router.close()


@pytest.mark.parametrize("replacement", [True, False])
async def test_concurrent_requests_share_one_instance_check(engine, replacement):
    manager = engine.manager
    assert await manager.put_model_to_sleep("m", manual=True)
    if replacement:
        engine.instance = "replacement"
    async with _frontend(engine.router) as port:
        results = await asyncio.gather(*(
            _post(port, "/v1/completions", {"model": "m", "prompt": "hi"}) for _ in range(12)
        ))
    assert [status for status, _ in results] == [200] * 12
    expected = ["/release_memory_occupation", "/model_info"]
    if replacement:
        expected.append("/health")
    else:
        expected.extend(["/resume_memory_occupation", "/update_weights_from_disk"])
    assert engine.calls == expected + ["/v1/completions"] * 12
    assert not manager.is_model_sleeping("m")
    assert "m" not in manager.manual_sleep_models


@pytest.mark.parametrize("status,instance", [(503, "new"), (None, "new"), (200, None)])
async def test_wait_for_a_ready_replacement(engine, status, instance):
    manager = engine.manager
    assert await manager.put_model_to_sleep("m", manual=True)
    engine.status, engine.instance = status, instance
    async with _frontend(engine.router) as port:
        code, _ = await _post(port, "/v1/completions", {"model": "m", "prompt": "hi"})
        assert code == 503
    assert manager.is_model_sleeping("m") and "m" in manager.manual_sleep_models
    engine.status, engine.instance = 200, "new"
    assert await manager.wakeup_model("m")
    assert not manager.is_model_sleeping("m")
    # aiohttp can retry an idempotent GET after a disconnect.
    assert engine.calls[0] == "/release_memory_occupation"
    assert set(engine.calls[1:-1]) == {"/model_info"}
    assert engine.calls[-1] == "/health"


async def test_health_probes_only_the_replacement(engine):
    assert await engine.manager.put_model_to_sleep("m")
    assert not any((await engine.router.health_check("m")).values())
    assert engine.manager.is_model_sleeping("m")
    engine.instance = "new"
    assert all((await engine.router.health_check("m")).values())
    assert not engine.manager.is_model_sleeping("m")
    assert engine.calls == ["/release_memory_occupation", "/model_info", "/model_info", "/health"]


async def test_aggregate_health_skips_sleeping_sglang_without_an_id(engine):
    engine.instance = None
    assert await engine.manager.put_model_to_sleep("m")
    url = engine.router.get_model_endpoint("m")
    assert await engine.router.health_check("all") == {"m": {url: False}}
    assert engine.calls == ["/release_memory_occupation"]


async def test_cancelled_instance_check_releases_request(engine):
    assert await engine.manager.put_model_to_sleep("m")
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    task = asyncio.create_task(engine.router.route_request("m", {"model": "m"}))
    try:
        await asyncio.wait_for(engine.blocked.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not engine.router.traffic_monitor.get_model_stats("m").is_busy()
        assert engine.manager.is_model_sleeping("m")
    finally:
        engine.unblock.set()


@pytest.mark.parametrize("instance", [None, "original"])
async def test_cpu_backup_and_legacy_release(engine, instance):
    engine.instance = instance
    engine.manager.config.sglang_models_config["m"]["weights_cpu_backup"] = True
    assert await engine.manager.put_model_to_sleep("m")
    assert await engine.manager.wakeup_model("m")
    probe = ["/model_info"] if instance else []
    assert engine.calls == ["/release_memory_occupation", *probe, "/resume_memory_occupation"]


@pytest.mark.parametrize("wakeup_on_request", [True, False])
async def test_manual_hold_stays_with_the_instance_that_slept(engine, wakeup_on_request):
    manager = engine.manager
    manager.config.wakeup_on_request = wakeup_on_request
    manager.config.manual_sleep_hold_seconds = 60
    assert await manager.put_model_to_sleep("m", manual=True)
    assert not await manager.handle_model_wakeup_on_request("m")
    assert "m" in manager.manual_sleep_models
    engine.instance = "replacement"
    assert await manager.handle_model_wakeup_on_request("m")
    assert not manager.is_model_sleeping("m")
    assert engine.calls == ["/release_memory_occupation", "/model_info", "/model_info", "/health"]


@pytest.mark.parametrize("entry", ["request", "wake", "health"])
async def test_replacement_must_pass_health_check(engine, entry):
    manager = engine.manager
    assert await manager.put_model_to_sleep("m", manual=True)
    engine.instance = "new"
    engine.health_status = 503
    if entry == "request":
        async with _frontend(engine.router) as port:
            code, _ = await _post(port, "/v1/completions", {"model": "m", "prompt": "hi"})
            assert code == 503
    elif entry == "wake":
        assert not await manager.wakeup_model("m")
    else:
        assert not any((await engine.router.health_check("m")).values())
    assert manager.is_model_sleeping("m") and "m" in manager.manual_sleep_models
    assert engine.calls == ["/release_memory_occupation", "/model_info", "/health"]
    engine.health_status = 200
    assert await manager.wakeup_model("m")
    assert engine.calls[3:] == ["/model_info", "/health"]


async def test_replacement_health_timeout_preserves_sleep(engine, monkeypatch):
    assert await engine.manager.put_model_to_sleep("m", manual=True)
    engine.instance = "new"
    engine.block_path = "/health"
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    timeout = aiohttp.ClientTimeout
    monkeypatch.setattr(aiohttp, "ClientTimeout",
                        lambda total: timeout(total=0.1 if total == 5 else total))
    try:
        assert not await engine.manager.wakeup_model("m")
        assert engine.blocked.is_set()
        assert engine.manager.is_model_sleeping("m")
        assert "m" in engine.manager.manual_sleep_models
    finally:
        engine.unblock.set()


@pytest.mark.parametrize("health_id", ["", "third"])
async def test_configured_health_check_must_confirm_the_same_replacement(engine, health_id):
    engine.router.models["m"].endpoint.health_check_path = "/custom"
    assert await engine.manager.put_model_to_sleep("m")
    engine.instance = "new"
    engine.health_id = health_id
    assert not await engine.manager.wakeup_model("m")
    assert engine.manager.is_model_sleeping("m")
    engine.health_id = "new"
    assert all((await engine.router.health_check("m")).values())
    assert engine.calls == ["/release_memory_occupation"] + ["/model_info", "/custom"] * 2


async def test_health_returns_not_ready_during_release(engine):
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    engine.block_path = "/release_memory_occupation"
    release = asyncio.create_task(engine.manager.put_model_to_sleep("m"))
    try:
        await asyncio.wait_for(engine.blocked.wait(), timeout=5)
        single, aggregate = await asyncio.wait_for(asyncio.gather(
            engine.router.health_check("m"), engine.router.health_check("all")
        ), timeout=1)
        url = engine.router.get_model_endpoint("m")
        assert single[url] is False
        assert aggregate["m"][url] is False
        assert not release.done()
        assert engine.calls == ["/release_memory_occupation"]
    finally:
        engine.unblock.set()
        await release
    assert engine.manager.is_model_sleeping("m")


async def test_release_waits_for_an_inflight_health_probe(engine):
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    engine.block_path = "/health"
    health = asyncio.create_task(engine.router.health_check("m"))
    await asyncio.wait_for(engine.blocked.wait(), timeout=5)
    release = asyncio.create_task(engine.manager.put_model_to_sleep("m"))
    try:
        done, _ = await asyncio.wait([release], timeout=0.05)
        assert not done
        assert engine.calls == ["/health"]
    finally:
        engine.unblock.set()
        await asyncio.gather(health, release)
    assert engine.manager.is_model_sleeping("m")
    assert engine.calls == ["/health", "/release_memory_occupation"]


async def test_unhealthy_original_can_still_resume(engine):
    assert await engine.manager.put_model_to_sleep("m")
    engine.health_status = 503
    assert await engine.manager.wakeup_model("m")
    assert engine.calls == ["/release_memory_occupation", "/model_info",
                            "/resume_memory_occupation", "/update_weights_from_disk"]


async def test_manual_sleep_after_restart_releases_the_new_instance(engine):
    manager = engine.manager
    assert await manager.put_model_to_sleep("m", manual=True)
    engine.instance = "new"
    assert await manager.put_model_to_sleep("m", manual=True)
    assert not await manager.put_model_to_sleep("m", manual=True)
    assert await manager.wakeup_model("m")
    assert engine.calls == ["/release_memory_occupation", "/model_info", "/health",
                            "/release_memory_occupation", "/model_info", "/model_info",
                            "/resume_memory_occupation", "/update_weights_from_disk"]
