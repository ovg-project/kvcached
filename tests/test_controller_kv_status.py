# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for controller kvcached ledger status and IPC name resolution."""

import asyncio
import builtins
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module
from kv_control import KVControlClient, check_unique_ipc_names, resolve_ipc_name
from sleep_manager import SleepConfig
from utils import collect_env_mods, extract_global_kvcached_env, extract_kv_instances

from kvcached.utils import _sanitize_segment


class _FakeKVClient:
    def __init__(self, statuses, *, available=True):
        self._statuses = statuses
        self.available = available

    def status(self, ipc_name):
        return self._statuses[ipc_name]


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


def test_resolve_ipc_name_precedence_and_sanitization():
    assert resolve_ipc_name({
        "name": "inst-a",
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_env": ["KVCACHED_IPC_NAME=env_name"],
        "kvcached_control": {"ipc_name": "explicit_name"},
    }) == "explicit_name"

    assert resolve_ipc_name({
        "name": "inst-a",
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_env": ["KVCACHED_IPC_NAME=env.name"],
    }) == "env-name"

    assert resolve_ipc_name({
        "name": "inst-a",
        "model": "meta-llama/Llama-3.2-1B",
    }) == "inst-a"

    assert resolve_ipc_name({
        "model": "meta-llama/Llama-3.2-1B",
    }) == "Llama-3-2-1B"

    assert resolve_ipc_name({
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_control": {"ipc_name": "///"},
    }) == "---"

    with pytest.raises(ValueError, match="empty"):
        resolve_ipc_name({"model": "m", "kvcached_control": {"ipc_name": "  "}})


def test_extract_kv_instances_and_env_agreement():
    cfg = {
        "instances": [
            {
                "name": "inst1",
                "model": "meta-llama/Llama-3.2-1B",
                "kvcached_control": {"ipc_name": "inst1"},
            },
            {
                "name": "inst2",
                "model": "Qwen/Qwen3-0.6B",
                "kvcached_env": ["KVCACHED_IPC_NAME=qwen_ipc"],
            },
            {
                "name": "inst3",
                "model": "unmanaged/model",
            },
        ]
    }
    assert extract_kv_instances(cfg) == {
        "meta-llama/Llama-3.2-1B": "inst1",
        "Qwen/Qwen3-0.6B": "qwen_ipc",
    }

    env1 = collect_env_mods(cfg["instances"][0])
    assert env1["KVCACHED_IPC_NAME"] == "inst1"

    env3 = collect_env_mods(cfg["instances"][2])
    assert "KVCACHED_IPC_NAME" not in env3


def test_launch_env_matches_status_lookup_when_control_overrides_env():
    inst = {
        "name": "inst1",
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_env": ["KVCACHED_IPC_NAME=old"],
        "kvcached_control": {"ipc_name": "new", "max": "8G"},
    }
    cfg = {"instances": [inst]}

    assert extract_kv_instances(cfg) == {"meta-llama/Llama-3.2-1B": "new"}
    assert collect_env_mods(inst)["KVCACHED_IPC_NAME"] == "new"


def test_check_unique_ipc_names_rejects_collision():
    with pytest.raises(ValueError, match="share ledger name"):
        check_unique_ipc_names({"model-a": "shared", "model-b": "shared"})


def test_kv_control_client_aggregates_gpus_and_handles_missing():
    client = KVControlClient()
    fake_module = SimpleNamespace(
        get_instance_memory_limit=lambda ipc: {
            "instance": ipc,
            "status": "converged",
            "converged": True,
            "complete_membership": True,
            "gpus": [
                {
                    "gpu": "gpu0",
                    "generation": 1,
                    "revision": 3,
                    "limit_revision": 2,
                    "retention_revision": 1,
                    "charged_bytes": 100,
                    "shortfall_bytes": 0,
                    "available_bytes": 200,
                    "watermark_bytes": 50,
                    "limit_bytes": 400,
                    "effective_limit_bytes": 400,
                    "min_bytes": 100,
                    "priority": 10,
                    "headroom_bytes": 50,
                    "retention_tokens": 1024,
                    "pool_capacity_bytes": 400,
                    "can_shrink": True,
                },
                {
                    "gpu": "gpu1",
                    "generation": 1,
                    "revision": 3,
                    "limit_revision": 2,
                    "retention_revision": 1,
                    "charged_bytes": 150,
                    "shortfall_bytes": 20,
                    "available_bytes": 250,
                    "watermark_bytes": 50,
                    "limit_bytes": 400,
                    "effective_limit_bytes": 400,
                    "min_bytes": 100,
                    "priority": 10,
                    "headroom_bytes": 50,
                    "retention_tokens": 1024,
                    "pool_capacity_bytes": 400,
                    "can_shrink": False,
                },
            ],
        }
    )
    client._loaded = True
    client._module = fake_module

    res = client.status("inst1")
    assert res["registered"] is True
    assert res["gpus"] == 2
    assert res["charged_bytes"] == 250
    assert res["shortfall_bytes"] == 20
    assert res["available_bytes"] == 450
    assert res["limit_bytes"] == 400
    assert res["can_shrink"] is False

    unreg_module = SimpleNamespace(
        get_instance_memory_limit=lambda ipc: {
            "instance": ipc,
            "status": "unavailable",
            "complete_membership": False,
            "gpus": [],
            "discovery_errors": [],
        }
    )
    client._module = unreg_module
    res_unreg = client.status("inst1")
    assert res_unreg["available"] is True
    assert res_unreg["registered"] is False


async def test_kv_status_endpoints():
    client = _FakeKVClient({
        "inst1": {
            "instance": "inst1",
            "available": True,
            "registered": True,
            "status": "converged",
            "charged_bytes": 1024,
        },
        "inst2": {
            "instance": "inst2",
            "available": True,
            "registered": False,
            "status": "unavailable",
        },
    })
    instances = {
        "meta-llama/Llama-3.2-1B": "inst1",
        "Qwen/Qwen3-0.6B": "inst2",
    }
    async with _kv_frontend(instances, client) as port, aiohttp.ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{port}/kv/status") as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body["available"] is True
            assert body["instances"]["meta-llama/Llama-3.2-1B"]["charged_bytes"] == 1024
            assert body["instances"]["Qwen/Qwen3-0.6B"]["registered"] is False

        encoded = quote("meta-llama/Llama-3.2-1B", safe="")
        async with session.get(f"http://127.0.0.1:{port}/kv/status/{encoded}") as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body["model_name"] == "meta-llama/Llama-3.2-1B"
            assert body["status"] == "converged"

        async with session.get(f"http://127.0.0.1:{port}/kv/status/missing") as resp:
            assert resp.status == 404
            body = await resp.json()
            assert body["error"]["type"] == "NotFoundError"


def test_duplicate_env_ipc_name_and_trailing_space_match_launcher():
    inst_dup = {
        "name": "inst1",
        "model": "m1",
        "kvcached_env": ["KVCACHED_IPC_NAME=old", "KVCACHED_IPC_NAME=new"],
    }
    env_dup = collect_env_mods(inst_dup)
    assert env_dup["KVCACHED_IPC_NAME"] == "new"
    assert extract_kv_instances({"instances": [inst_dup]}) == {"m1": "new"}

    inst_eng_and_kv = {
        "name": "inst1",
        "model": "m1",
        "engine_env": ["KVCACHED_IPC_NAME=from_eng"],
        "kvcached_env": ["KVCACHED_IPC_NAME=from_kv"],
    }
    assert collect_env_mods(inst_eng_and_kv)["KVCACHED_IPC_NAME"] == "from_kv"
    assert extract_kv_instances({"instances": [inst_eng_and_kv]}) == {
        "m1": "from_kv"
    }

    inst_space = {
        "name": "inst1",
        "model": "m1",
        "kvcached_env": ["KVCACHED_IPC_NAME=foo "],
    }
    launched = collect_env_mods(inst_space)["KVCACHED_IPC_NAME"]
    assert _sanitize_segment(launched) == "foo-"
    assert extract_kv_instances({"instances": [inst_space]}) == {"m1": "foo-"}

    inst_reset = {
        "name": "inst1",
        "model": "m1",
        "kvcached_env": ["KVCACHED_IPC_NAME=old", "KVCACHED_IPC_NAME="],
    }
    assert collect_env_mods(inst_reset)["KVCACHED_IPC_NAME"] == ""
    assert extract_kv_instances({"instances": [inst_reset]}) == {}

    inst_eng_only = {
        "name": "inst1",
        "model": "m1",
        "engine_env": ["KVCACHED_IPC_NAME=eng_only"],
    }
    assert collect_env_mods(inst_eng_only)["KVCACHED_IPC_NAME"] == "eng_only"
    assert extract_kv_instances({"instances": [inst_eng_only]}) == {
        "m1": "eng_only"
    }

    cfg_global = {
        "kvcached": {"kvcached_ipc_name": "global_ipc"},
        "instances": [{"name": "inst1", "model": "m1"}],
    }
    assert extract_global_kvcached_env(cfg_global)["KVCACHED_IPC_NAME"] == "global_ipc"
    assert extract_kv_instances(cfg_global) == {"m1": "global_ipc"}

    cfg_global_null = {
        "kvcached": {"kvcached_ipc_name": None},
        "instances": [{"name": "inst1", "model": "m1"}],
    }
    assert "KVCACHED_IPC_NAME" not in extract_global_kvcached_env(cfg_global_null)
    assert extract_kv_instances(cfg_global_null) == {}


def test_duplicate_model_rejected_when_any_instance_opts_in():
    cfg_first_opts_in = {
        "instances": [
            {"name": "a", "model": "dup/model", "kvcached_control": {"ipc_name": "a"}},
            {"name": "b", "model": "dup/model"},
        ]
    }
    with pytest.raises(ValueError, match="ambiguous model"):
        extract_kv_instances(cfg_first_opts_in)

    cfg_both_opt_in = {
        "instances": [
            {"name": "a", "model": "dup/model", "kvcached_control": {"ipc_name": "a"}},
            {"name": "b", "model": "dup/model", "kvcached_control": {"ipc_name": "b"}},
        ]
    }
    with pytest.raises(ValueError, match="ambiguous model"):
        extract_kv_instances(cfg_both_opt_in)

    cfg_neither_opts_in = {
        "instances": [
            {"name": "a", "model": "dup/model"},
            {"name": "b", "model": "dup/model"},
        ]
    }
    assert extract_kv_instances(cfg_neither_opts_in) == {}


async def test_kv_control_client_concurrent_first_use_is_thread_safe(monkeypatch):
    import kvcached

    entered = threading.Event()
    release = threading.Event()
    fake_control = SimpleNamespace(
        get_instance_memory_limit=lambda ipc: {
            "instance": ipc,
            "status": "converged",
            "converged": True,
            "complete_membership": True,
            "gpus": [{"gpu": "gpu0", "generation": 1, "charged_bytes": 64}],
        }
    )

    real_import = builtins.__import__

    def slow_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kvcached" and fromlist and "control" in fromlist:
            entered.set()
            assert release.wait(timeout=5)
            return SimpleNamespace(control=fake_control)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delattr(kvcached, "control", raising=False)
    monkeypatch.setitem(sys.modules, "kvcached.control", fake_control)
    monkeypatch.setattr(builtins, "__import__", slow_import)

    client = KVControlClient()

    t1 = asyncio.create_task(asyncio.to_thread(client.status, "inst1"))
    assert await asyncio.to_thread(entered.wait, 5)
    t2 = asyncio.create_task(asyncio.to_thread(client.status, "inst2"))
    await asyncio.sleep(0.05)
    release.set()

    r1, r2 = await asyncio.gather(t1, t2)
    assert r1["available"] is True and r1["registered"] is True
    assert r2["available"] is True and r2["registered"] is True
