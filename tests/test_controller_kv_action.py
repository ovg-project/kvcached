# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for controller runtime kvcached control endpoint."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module
from kv_control import KVControlClient, parse_kv_action, parse_size_bytes
from sleep_manager import SleepConfig
from utils import collect_env_mods, extract_kv_instances

from kvcached.utils import _sanitize_segment


@pytest.fixture(autouse=True)
def _clear_kvcached_env(monkeypatch):
    monkeypatch.delenv("KVCACHED_IPC_NAME", raising=False)
    monkeypatch.delenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", raising=False)


class _FakeKVClient:
    def __init__(self, result, *, status_result=None):
        self._result = result
        self._status_result = status_result or {
            "instance": "inst1",
            "available": True,
            "registered": True,
            "limit_bytes": 12 * 1024**3,
            "min_bytes": 1024**3,
        }
        self.calls = []
        self.raise_on_apply = None

    def status(self, ipc_name):
        return self._status_result

    def apply(self, ipc_name, **fields):
        self.calls.append((ipc_name, fields))
        if self.raise_on_apply is not None:
            raise self.raise_on_apply
        return self._result


@asynccontextmanager
async def _kv_frontend(kv_instances, kv_client):
    server_obj = frontend_module.MultiLLMFrontend(
        port=0,
        model_config_json={"models": {}},
        sleep_config=SleepConfig(),
        kv_instances=kv_instances,
        kv_client=kv_client,
    )
    test_server = TestServer(server_obj.app)
    await test_server.start_server()
    try:
        yield test_server.port
    finally:
        await test_server.close()
        await server_obj.router.close()


def test_parse_size_bytes_and_kv_action():
    assert parse_size_bytes("8G") == 8 * 1024**3
    assert parse_size_bytes("512m") == 512 * 1024**2
    assert parse_size_bytes(4096) == 4096
    assert parse_size_bytes("9007199254740993") == 9007199254740993
    assert parse_size_bytes("18446744073709551615") == (1 << 64) - 1

    with pytest.raises(TypeError, match="boolean"):
        parse_size_bytes(True)
    with pytest.raises(ValueError, match="not a valid size"):
        parse_size_bytes("8X")

    with pytest.raises(ValueError, match="128 characters"):
        parse_size_bytes("0" * 128 + "1")

    parsed = parse_kv_action({
        "max": "12G",
        "min": "2G",
        "priority": 10,
        "headroom": "1G",
        "allow_running_reclaim": False,
        "prefix_cache_retention": 4096,
    })
    assert parsed == {
        "limit_bytes": 12 * 1024**3,
        "min_bytes": 2 * 1024**3,
        "priority": 10,
        "headroom_bytes": 1024**3,
        "allow_running_reclaim": False,
        "prefix_cache_retention": 4096,
    }

    with pytest.raises(ValueError, match="unknown control keys"):
        parse_kv_action({"bogus": 1})
    with pytest.raises(ValueError, match="nothing to update"):
        parse_kv_action({})
    assert parse_kv_action({"max": "2G", "min": "4G"}) == {
        "limit_bytes": 2 * 1024**3,
        "min_bytes": 4 * 1024**3,
    }
    with pytest.raises(ValueError, match="allow_running_reclaim"):
        parse_kv_action({"allow_running_reclaim": "yes"})
    with pytest.raises((ValueError, TypeError), match="prefix_cache_retention"):
        parse_kv_action({"prefix_cache_retention": -2})


def test_kv_control_client_apply_combines_controls_and_partial_errors():
    recorded: dict[str, Any] = {}

    def fake_set_controls(**kwargs):
        recorded["controls"] = kwargs
        return {"status": "accepted", "accepted": True}

    def fake_set_retention(limit_tokens, *, instance_name=None):
        recorded["retention"] = (limit_tokens, instance_name)
        return {"status": "accepted", "accepted": True}

    client = KVControlClient()
    client._loaded = True
    client._module = SimpleNamespace(
        set_instance_controls=fake_set_controls,
        set_prefix_cache_retention_limit=fake_set_retention,
    )

    res = client.apply(
        "inst1",
        limit_bytes=1024,
        priority=5,
        allow_running_reclaim=False,
        prefix_cache_retention=2048,
    )
    assert res["accepted"] is True
    assert res["status"] == "accepted"
    assert recorded["controls"] == {
        "instance_name": "inst1",
        "limit_bytes": 1024,
        "priority": 5,
        "allow_running_reclaim": False,
    }
    assert recorded["retention"] == (2048, "inst1")

    def boom_retention(limit_tokens, *, instance_name=None):
        raise RuntimeError("boom")

    client._module.set_prefix_cache_retention_limit = boom_retention
    partial = client.apply("inst1", limit_bytes=1024, prefix_cache_retention=0)
    assert partial["available"] is True
    assert partial["accepted"] is False
    assert partial["status"] == "partial"
    assert partial["controls"]["accepted"] is True
    assert partial["prefix_cache_retention"]["status"] == "error"

    retention_called = False

    def fail_if_called(limit_tokens, *, instance_name=None):
        nonlocal retention_called
        retention_called = True
        return {"status": "accepted", "accepted": True}

    client._module.set_instance_controls = (
        lambda **kwargs: {"status": "unavailable", "accepted": False}
    )
    client._module.set_prefix_cache_retention_limit = fail_if_called
    unavail = client.apply("inst1", limit_bytes=1024, prefix_cache_retention=0)
    assert unavail["available"] is True
    assert unavail["accepted"] is False
    assert unavail["status"] == "unavailable"
    assert retention_called is False

    # Rejected controls + partial multi-GPU retention must report "partial", not "rejected".
    client._module.set_instance_controls = (
        lambda **kwargs: {"status": "rejected", "accepted": False}
    )
    client._module.set_prefix_cache_retention_limit = (
        lambda limit_tokens, *, instance_name=None: {
            "status": "partial",
            "accepted": False,
        }
    )
    mixed = client.apply("inst1", limit_bytes=1024, prefix_cache_retention=0)
    assert mixed["available"] is True
    assert mixed["accepted"] is False
    assert mixed["status"] == "partial"


def test_combined_writes_are_serialized_per_instance():
    client = KVControlClient()
    first_started = Event()
    release_first = Event()
    updates = []

    def controls(*, instance_name, priority):
        updates.append((instance_name, priority))
        if priority == 1:
            first_started.set()
            assert release_first.wait(5)
        return {"status": "accepted", "accepted": True}

    def retention(tokens, *, instance_name):
        updates.append((instance_name, tokens))
        return {"status": "accepted", "accepted": True}

    client._loaded = True
    client._module = SimpleNamespace(
        set_instance_controls=controls,
        set_prefix_cache_retention_limit=retention,
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(client.apply, "a", priority=1, prefix_cache_retention=10)
        try:
            assert first_started.wait(5)
            second = pool.submit(client.apply, "a", priority=2, prefix_cache_retention=20)
            other = pool.submit(client.apply, "b", priority=3)
            assert other.result(timeout=5)["accepted"]
        finally:
            release_first.set()
        assert first.result(timeout=5)["accepted"]
        assert second.result(timeout=5)["accepted"]
    assert [v for name, v in updates if name == "a"] == [1, 10, 2, 20]


def test_kv_control_client_lazy_load_failure(monkeypatch):
    import kvcached

    client = KVControlClient()
    monkeypatch.delattr(kvcached, "control", raising=False)
    monkeypatch.setitem(sys.modules, "kvcached.control", None)
    assert client.available is False
    res = client.apply("inst1", limit_bytes=1024)
    assert res["available"] is False
    assert res["registered"] is False


async def test_kv_action_targets_launched_worker_ipc_name():
    model = "meta-llama/Llama-3.2-1B"
    inst = {
        "name": "inst1",
        "model": model,
        "kvcached_env": ["KVCACHED_IPC_NAME=old"],
        "kvcached_control": {"ipc_name": "new", "max": "8G"},
    }
    kv_instances = extract_kv_instances({"instances": [inst]})
    launched_name = collect_env_mods(inst)["KVCACHED_IPC_NAME"]
    assert launched_name == kv_instances[model] == "new"

    client = _FakeKVClient({
        "instance": launched_name,
        "available": True,
        "accepted": True,
        "status": "accepted",
    })
    encoded = quote(model, safe="")
    async with (
        _kv_frontend(kv_instances, client) as port,
        aiohttp.ClientSession() as session,
        session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"priority": 1},
        ) as resp,
    ):
        assert resp.status == 200
    assert client.calls == [(launched_name, {"priority": 1})]


async def test_kv_action_endpoint_responses():
    client = _FakeKVClient({
        "instance": "inst1",
        "available": True,
        "accepted": True,
        "status": "accepted",
    })
    instances = {"meta-llama/Llama-3.2-1B": "inst1"}
    encoded = quote("meta-llama/Llama-3.2-1B", safe="")

    async with _kv_frontend(instances, client) as port, aiohttp.ClientSession() as session:
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "8G", "priority": 10, "prefix_cache_retention": 4096},
        ) as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body["model_name"] == "meta-llama/Llama-3.2-1B"
            assert body["accepted"] is True
            assert client.calls == [(
                "inst1",
                {
                    "limit_bytes": 8 * 1024**3,
                    "priority": 10,
                    "prefix_cache_retention": 4096,
                },
            )]

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"prefix_cache_retention": 2048},
        ) as resp:
            assert resp.status == 200

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/missing",
            json={"max": "8G"},
        ) as resp:
            assert resp.status == 404

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"bogus": 1},
        ) as resp:
            assert resp.status == 400

        # min is the reclaim floor and may exceed limit; native clamps it.
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "2G", "min": "4G"},
        ) as resp:
            assert resp.status == 200

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"min": "20G"},
        ) as resp:
            assert resp.status == 200

        client.raise_on_apply = ValueError("bad native arg")
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"priority": 1},
        ) as resp:
            assert resp.status == 400
        client.raise_on_apply = None

        client._result = {
            "instance": "inst1",
            "available": True,
            "accepted": False,
            "status": "rejected",
        }
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "8G"},
        ) as resp:
            assert resp.status == 409

        client._result = {
            "instance": "inst1",
            "available": True,
            "accepted": False,
            "status": "unavailable",
        }
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "8G"},
        ) as resp:
            assert resp.status == 503

        client._result = {
            "instance": "inst1",
            "available": False,
            "registered": False,
            "reason": "no _C",
        }
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "8G"},
        ) as resp:
            assert resp.status == 503


@pytest.mark.parametrize(
    "inst_extra,expected_ipc",
    [
        ({"kvcached_env": ["KVCACHED_IPC_NAME=old", "KVCACHED_IPC_NAME=new"]}, "new"),
        ({"kvcached_env": ["KVCACHED_IPC_NAME=foo "]}, "foo-"),
        ({"engine_env": ["KVCACHED_IPC_NAME=from_eng"]}, "from_eng"),
    ],
)
async def test_kv_action_targets_launched_worker_for_env_ipc_edge_cases(
    inst_extra, expected_ipc
):
    inst = {"name": "worker1", "model": "meta-llama/Llama-3.2-1B", **inst_extra}
    launched_ipc = _sanitize_segment(collect_env_mods(inst)["KVCACHED_IPC_NAME"])
    assert launched_ipc == expected_ipc

    kv_instances = extract_kv_instances({"instances": [inst]})
    assert kv_instances == {"meta-llama/Llama-3.2-1B": expected_ipc}

    client = _FakeKVClient({
        "instance": expected_ipc,
        "available": True,
        "accepted": True,
        "status": "accepted",
    })
    encoded = quote("meta-llama/Llama-3.2-1B", safe="")
    async with (
        _kv_frontend(kv_instances, client) as port,
        aiohttp.ClientSession() as session,
        session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"priority": 7},
        ) as resp,
    ):
        assert resp.status == 200
        assert client.calls == [(expected_ipc, {"priority": 7})]


async def test_kv_action_ignores_reset_env_ipc_name():
    inst = {
        "name": "worker1",
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_env": ["KVCACHED_IPC_NAME=old", "KVCACHED_IPC_NAME="],
    }
    assert collect_env_mods(inst)["KVCACHED_IPC_NAME"] == ""
    kv_instances = extract_kv_instances({"instances": [inst]})
    assert kv_instances == {}

    client = _FakeKVClient({"instance": "old", "available": True, "accepted": True})
    encoded = quote("meta-llama/Llama-3.2-1B", safe="")
    async with (
        _kv_frontend(kv_instances, client) as port,
        aiohttp.ClientSession() as session,
        session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"priority": 7},
        ) as resp,
    ):
        assert resp.status == 404
        assert client.calls == []


async def test_kv_action_targets_current_worker_over_stale_tmux(
    monkeypatch, tmp_path
):
    import launch as launch_module

    captured: dict[str, dict[str, str | None]] = {}
    monkeypatch.setattr(launch_module, "ensure_tmux_session", lambda _s: True)
    monkeypatch.setattr(
        launch_module,
        "launch_in_tmux",
        lambda _s, window_name, _cmd, env_mod, _inst: captured.setdefault(
            window_name, dict(env_mod)
        ),
    )

    cfg = {
        "router": {"enable_router": True, "router_port": 8080},
        "instances": [{
            "name": "worker1",
            "model": "repo/m",
            "engine": "sglang",
            "args": ["--port", "30000"],
            "engine_env": [],
            "kvcached_env": [],
            "using_venv": False,
            "venv_path": None,
            "kvcached_control": {},
        }],
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("", encoding="utf-8")

    monkeypatch.setenv("KVCACHED_IPC_NAME", "current")
    launch_module._launch_instances(cfg["instances"], {})
    launch_module._maybe_launch_router(cfg["router"], cfg_path)

    stale_tmux = {"KVCACHED_IPC_NAME": "prior"}
    frontend_env = {
        **stale_tmux,
        **{k: v for k, v in captured["frontend"].items() if v is not None},
    }
    monkeypatch.setenv("KVCACHED_IPC_NAME", frontend_env["KVCACHED_IPC_NAME"])
    kv_instances = extract_kv_instances(cfg)
    assert kv_instances == {"repo/m": "current"}

    client = _FakeKVClient({
        "instance": "current",
        "available": True,
        "accepted": True,
        "status": "accepted",
    })
    encoded = quote("repo/m", safe="")
    async with (
        _kv_frontend(kv_instances, client) as port,
        aiohttp.ClientSession() as session,
        session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "8G"},
        ) as resp,
    ):
        assert resp.status == 200
        assert client.calls == [("current", {"limit_bytes": 8 * 1024**3})]
