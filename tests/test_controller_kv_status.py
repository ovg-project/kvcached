# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for controller kvcached ledger status and IPC name resolution."""

import sys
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
from utils import collect_env_mods, extract_kv_instances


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
