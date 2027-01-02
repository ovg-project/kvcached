# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""An SGLang sleep belongs to the process that released the memory (#693)."""

import asyncio
import socket
from contextlib import asynccontextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from test_controller_errors import _frontend, _post, frontend_module

from kvcached.integration.sglang.instance_id import INSTANCE_HEADER, _route_path, patch_http_server
from kvcached.integration.sglang.patches import SchedulerMemoryStatePatch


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

    async def request(path, headers=(), status=200, response_headers=()):
        async def app(scope, receive, send):
            message = {"type": "http.response.start", "status": status}
            if response_headers is not None:
                message["headers"] = response_headers
            await send(message)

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
    assert await request("/custom", [(INSTANCE_HEADER.encode(), released)],
                         response_headers=None) == released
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
        for name in (header, INSTANCE_HEADER.encode()):
            app = AsyncMock()
            server.Response = Mock(return_value=AsyncMock())
            await middleware(app)(scope(path, [(name, b"old")]), None, AsyncMock())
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
async def engine(monkeypatch):
    backend = SimpleNamespace(instance="original", status=200, calls=[], blocked=None,
                              block_path="/model_info", health_status=200, health_id=None,
                              released=None, resumes=0, reloads=0, completions=0,
                              reload_status=200, omit_released=False)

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
        if request.path == "/release_memory_occupation":
            backend.released = backend.instance
        elif request.path == "/resume_memory_occupation":
            backend.resumes += 1
            backend.released = None
        elif request.path == "/update_weights_from_disk":
            backend.reloads += 1
            if backend.reload_status != 200:
                return web.Response(status=backend.reload_status, headers=headers)
        elif (request.path == "/model_info" and request.headers.get(STATE_HEADER)
              and not backend.omit_released):
            headers[RELEASED_HEADER] = "1" if backend.released == backend.instance else "0"
        elif request.path in ("/v1/completions", "/v1/chat/completions"):
            if backend.released == backend.instance:
                return web.Response(status=503, text="scheduler died")
            backend.completions += 1
            return web.json_response({"choices": []}, headers=headers)
        return web.json_response({"choices": []}, status=backend.status, headers=headers)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", dispatch)
    async with TestServer(app) as server:
        models = {"m": {"host": server.host, "port": server.port}}
        backend.host, backend.port = server.host, server.port
        monkeypatch.setattr(frontend_module, "set_ulimit", lambda: None)
        config = frontend_module.SleepConfig(min_sleep_duration=0, sglang_models_config=models)
        frontend = frontend_module.MultiLLMFrontend(0, models, config)
        backend.app = frontend.app
        backend.router = frontend.router
        backend.manager = frontend.sleep_manager
        try:
            yield backend
        finally:
            await frontend.router.close()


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
    engine.instance = "replacement"
    assert all((await engine.router.health_check("m")).values())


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


async def _health(client, name):
    async with client.get(f"/health/{name}") as response:
        assert response.status == 200
        return (await response.json())["health"]


async def _assert_no_health_probes(engine, client):
    calls = engine.calls.copy()
    single, aggregate = await asyncio.wait_for(
        asyncio.gather(_health(client, "m"), _health(client, "all")), timeout=1)
    url = engine.router.get_model_endpoint("m")
    assert single[url] is False
    assert aggregate["m"][url] is False
    assert engine.calls == calls


@pytest.mark.parametrize("state,count", [
    ("awake", 7), ("asleep", 7), ("replaced", 4), ("warming", 4),
])
async def test_concurrent_health_checks_share_one_probe(engine, monkeypatch, state, count):
    manager = engine.manager
    if state != "awake":
        assert await manager.put_model_to_sleep("m")
    if state in ("replaced", "warming"):
        engine.instance = "replacement"
        engine.health_status = 503 if state == "warming" else 200
    engine.block_path = "/model_info" if state == "asleep" else "/health"
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    entered = asyncio.Event()
    arrived = 0
    check = manager.check_model_health

    async def track(model, check_awake):
        nonlocal arrived
        arrived += 1
        if arrived == count:
            entered.set()
        return await check(model, check_awake)

    monkeypatch.setattr(manager, "check_model_health", track)
    async with TestClient(TestServer(engine.app)) as client:
        names = ["m" if i % 2 else "all" for i in range(count)]
        checks = asyncio.gather(*(_health(client, name) for name in names))
        wake = None
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            await asyncio.wait_for(engine.blocked.wait(), timeout=5)
            if state != "awake":
                wake = asyncio.create_task(manager.wakeup_model("m"))
                await _assert_no_health_probes(engine, client)
                assert not wake.done()
        finally:
            engine.unblock.set()
            results = await checks
        if wake is not None:
            assert await wake is (state != "warming")
        url = engine.router.get_model_endpoint("m")
        healthy = state in ("awake", "replaced")
        for name, result in zip(names, results):
            assert (result["m"] if name == "all" else result)[url] is healthy
    assert manager.is_model_sleeping("m") is (state == "warming")
    if state == "awake":
        assert engine.calls == ["/health"]
    elif state == "asleep":
        assert engine.calls == ["/release_memory_occupation", "/model_info",
                                "/resume_memory_occupation", "/update_weights_from_disk"]
    else:
        assert engine.calls == ["/release_memory_occupation", "/model_info", "/health"]


async def test_health_rechecks_transition_after_waiting_for_lock(engine):
    manager = engine.manager
    assert await manager.put_model_to_sleep("m")
    async with manager._model_locks["m"]:
        probe = asyncio.create_task(engine.router.health_check("m"))
        await asyncio.sleep(0)  # Schedule the shared probe before the wake.
        wake = asyncio.create_task(manager.wakeup_model("m"))
        await asyncio.sleep(0)
    assert not any((await probe).values())
    assert await wake
    assert engine.calls == ["/release_memory_occupation", "/model_info",
                            "/resume_memory_occupation", "/update_weights_from_disk"]


async def test_cancelled_health_waiter_keeps_probe_ahead_of_release(engine):
    engine.block_path = "/health"
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    first = asyncio.create_task(engine.router.health_check("m"))
    await asyncio.wait_for(engine.blocked.wait(), timeout=5)
    second = asyncio.create_task(engine.router.health_check("all"))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release = asyncio.create_task(engine.manager.put_model_to_sleep("m"))
    try:
        async with TestClient(TestServer(engine.app)) as client:
            await _assert_no_health_probes(engine, client)
        assert not release.done()
        assert engine.calls == ["/health"]
    finally:
        engine.unblock.set()
        result, completed = await asyncio.gather(second, release)
    assert completed and all(result["m"].values())
    assert engine.calls == ["/health", "/release_memory_occupation"]


async def _assert_health_skips_transition(engine, operation):
    engine.blocked = asyncio.Event()
    engine.unblock = asyncio.Event()
    pending = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(engine.blocked.wait(), timeout=5)
        async with TestClient(TestServer(engine.app)) as client:
            await _assert_no_health_probes(engine, client)
        assert not pending.done()
    finally:
        engine.unblock.set()
        completed = await pending
    assert completed


async def test_health_returns_not_ready_during_release(engine):
    engine.block_path = "/release_memory_occupation"
    await _assert_health_skips_transition(engine, engine.manager.put_model_to_sleep("m"))
    assert engine.calls == ["/release_memory_occupation"]
    assert engine.manager.is_model_sleeping("m")


@pytest.mark.parametrize("stage", [
    "/model_info", "/resume_memory_occupation", "/update_weights_from_disk", "/health",
])
async def test_health_returns_not_ready_during_wakeup(engine, stage):
    assert await engine.manager.put_model_to_sleep("m")
    if stage == "/health":
        engine.instance = "replacement"
    engine.block_path = stage
    await _assert_health_skips_transition(engine, engine.manager.wakeup_model("m"))
    assert not engine.manager.is_model_sleeping("m")
    assert all((await engine.router.health_check("m")).values())


async def test_health_skips_replacement_check_during_repeated_sleep(engine):
    assert await engine.manager.put_model_to_sleep("m")
    engine.instance = "replacement"
    engine.block_path = "/model_info"
    await _assert_health_skips_transition(
        engine, engine.manager.put_model_to_sleep("m", manual=True))
    assert engine.calls == ["/release_memory_occupation", "/model_info", "/health",
                            "/release_memory_occupation"]
    assert engine.manager.is_model_sleeping("m")


@pytest.mark.parametrize("stage", [
    "/release_memory_occupation", "/resume_memory_occupation", "/update_weights_from_disk",
])
async def test_health_skips_transition_queued_behind_probe(engine, stage):
    manager = engine.manager
    releasing = stage == "/release_memory_occupation"
    if not releasing:
        assert await manager.put_model_to_sleep("m")
    transition = manager.put_model_to_sleep if releasing else manager.wakeup_model
    engine.block_path = "/health" if releasing else "/model_info"
    engine.blocked = asyncio.Event()
    engine.unblock = finish_probe = asyncio.Event()
    async with TestClient(TestServer(engine.app)) as client:
        first = asyncio.create_task(_health(client, "m"))
        await asyncio.wait_for(engine.blocked.wait(), timeout=5)
        calls = engine.calls.copy()
        pending = asyncio.create_task(transition("m"))
        other = asyncio.create_task(transition("m"))
        try:
            await asyncio.sleep(0)  # Both transitions queue behind the first probe.
            other.cancel()
            with pytest.raises(asyncio.CancelledError):
                await other
            await _assert_no_health_probes(engine, client)
            assert not first.done() and not pending.done()
            assert engine.calls == calls

            engine.block_path = stage
            engine.blocked.clear()
            engine.unblock = asyncio.Event()
            finish_probe.set()
            assert (await first)[engine.router.get_model_endpoint("m")] is releasing
            await asyncio.wait_for(engine.blocked.wait(), timeout=5)
            await _assert_no_health_probes(engine, client)
            assert not pending.done()
        finally:
            finish_probe.set()
            engine.unblock.set()
            _, completed = await asyncio.gather(first, pending)
        assert completed
        assert manager.is_model_sleeping("m") is releasing
        assert "m" not in manager._sleep_transitions
        assert "m" not in manager._wakeup_transitions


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


RELEASED_HEADER = "X-KVCached-Memory-Released"
STATE_HEADER = "X-KVCached-Memory-State"


@asynccontextmanager
async def _controller(engine, monkeypatch):
    monkeypatch.setattr(frontend_module, "set_ulimit", lambda: None)
    model = {"host": engine.host, "port": engine.port}
    config = frontend_module.SleepConfig(
        min_sleep_duration=0, sglang_models_config={"m": model})
    frontend = frontend_module.MultiLLMFrontend(0, {"m": model}, config)
    try:
        async with TestServer(frontend.app) as controller:
            yield controller.port
    finally:
        await frontend.router.close()


async def _completions(port, count):
    return [(await _post(port, "/v1/completions",
                         {"model": "m", "prompt": "hi"}))[0]
            for _ in range(count)]


async def test_router_restart_while_asleep_wakes_on_first_request(
        engine, monkeypatch):
    async with _controller(engine, monkeypatch) as port:
        assert (await _post(port, "/action/sleep/m"))[0] == 200
    async with _controller(engine, monkeypatch) as port:
        assert await _completions(port, 2) == [200, 200]
    assert engine.completions == 2
    assert engine.resumes == 1 and engine.reloads == 1


@pytest.mark.parametrize("omit_released,reload_status",
                         [(False, 200), (False, 401), (True, 200)])
async def test_fresh_router_awake_engine_needs_no_resume_or_reload(
        engine, monkeypatch, omit_released, reload_status):
    engine.omit_released, engine.reload_status = omit_released, reload_status
    async with _controller(engine, monkeypatch) as port:
        assert await _completions(port, 2) == [200, 200]
    assert engine.completions == 2
    assert engine.resumes == 0 and engine.reloads == 0
    assert engine.calls.count("/model_info") == 1


async def test_failed_weight_reload_answers_503_until_reload_succeeds(
        engine, monkeypatch):
    async with _controller(engine, monkeypatch) as port:
        assert (await _post(port, "/action/sleep/m"))[0] == 200
        engine.reload_status = 400
        assert await _completions(port, 2) == [503, 503]
        engine.reload_status = 200
        assert await _completions(port, 1) == [200]
    assert engine.completions == 1


async def test_model_info_queries_scheduler_only_with_the_request_header():
    calls = 0

    async def get_state():
        nonlocal calls
        calls += 1
        return [{"offload_tags": ["kvcache"]}]

    manager = SimpleNamespace(server_status="up", gracefully_exit=False,
                              get_internal_state=get_state)
    state = SimpleNamespace(tokenizer_manager=manager, scheduler_info={})
    server = Mock(ServerStatus=SimpleNamespace(Starting="starting"),
                  get_global_state=Mock(return_value=state))
    patch_http_server(server)
    middleware = server.app.add_middleware.call_args.args[0]
    server._setup_and_run_http_server(None, manager, None, SimpleNamespace(),
                                      [state.scheduler_info])
    header = RELEASED_HEADER.lower().encode()

    async def request(headers):
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200})

        send = AsyncMock()
        await middleware(app)({"type": "http", "method": "GET", "root_path": "",
                               "path": "/model_info", "headers": headers}, None, send)
        return dict(send.call_args.args[0]["headers"]).get(header)

    assert await request(()) is None and calls == 0
    asked = [(STATE_HEADER.lower().encode(), b"1")]
    assert await request(asked) == b"1" and calls == 1


async def test_slow_state_probe_is_not_cancelled_and_a_later_call_works():
    started, release = asyncio.Event(), asyncio.Event()
    finished = []
    calls = 0

    async def get_state():
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            finished.append(calls)
        return [{"offload_tags": ["kvcache"]}]

    manager = SimpleNamespace(server_status="up", gracefully_exit=False,
                              get_internal_state=get_state)
    state = SimpleNamespace(tokenizer_manager=manager, scheduler_info={})
    server = Mock(ServerStatus=SimpleNamespace(Starting="starting"),
                  get_global_state=Mock(return_value=state))
    patch_http_server(server)
    middleware = server.app.add_middleware.call_args.args[0]
    server._setup_and_run_http_server(None, manager, None, SimpleNamespace(),
                                      [state.scheduler_info])
    header = RELEASED_HEADER.lower().encode()

    async def request():
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200})

        send = AsyncMock()
        await middleware(app)({"type": "http", "method": "GET", "root_path": "",
                               "path": "/model_info",
                               "headers": [(STATE_HEADER.lower().encode(), b"1")]}, None, send)
        return dict(send.call_args.args[0]["headers"]).get(header)

    first = asyncio.create_task(request())
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert await asyncio.wait_for(first, 3) == b"unknown"
        release.set()
        await asyncio.sleep(0.05)
        assert finished == [1]
        assert await request() == b"1"
    finally:
        release.set()
        first.cancel()


@pytest.mark.parametrize("nested", [False, True], ids=["sglang-0.5.12", "sglang-0.5.13"])
def test_internal_state_reports_offload_tags(nested):
    class Scheduler:
        def __init__(self):
            tags = {"weights", "kv_cache"}
            if nested:
                self.weight_updater = SimpleNamespace(offload_tags=tags)
            else:
                self.offload_tags = tags

        def get_internal_state(self, recv_req):
            return SimpleNamespace(internal_state={"load": 1})

    module = ModuleType("scheduler")
    setattr(module, "Scheduler", Scheduler)
    assert SchedulerMemoryStatePatch().apply(module)
    state = Scheduler().get_internal_state(None).internal_state
    assert state == {"load": 1, "offload_tags": ["kv_cache", "weights"]}
