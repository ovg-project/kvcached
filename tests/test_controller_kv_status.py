# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for controller kvcached ledger status and IPC name resolution."""

import asyncio
import builtins
import os
import shlex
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
from utils import (
    collect_env_mods,
    extract_global_kvcached_env,
    extract_kv_instances,
    resolve_kv_ledger_dir,
)

from kvcached.utils import _sanitize_segment


@pytest.fixture(autouse=True)
def _clear_kvcached_env(monkeypatch):
    monkeypatch.delenv("KVCACHED_IPC_NAME", raising=False)
    monkeypatch.delenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", raising=False)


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


def test_kv_ledger_dir_matches_managed_workers_and_rejects_split_dirs():
    cfg_global = {
        "kvcached": {"kvcached_physical_growth_lock_dir": "/tmp/kv-global"},
        "instances": [
            {
                "name": "a",
                "model": "m/one",
                "kvcached_control": {"ipc_name": "a"},
            },
            {
                "name": "b",
                "model": "m/two",
                "kvcached_env": [
                    "KVCACHED_IPC_NAME=b",
                    "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=/tmp/kv-global",
                ],
            },
        ],
    }
    assert resolve_kv_ledger_dir(cfg_global) == "/tmp/kv-global"
    assert extract_kv_instances(cfg_global) == {
        "m/one": "a",
        "m/two": "b",
    }

    cfg_instance = {
        "instances": [{
            "name": "a",
            "model": "m/one",
            "kvcached_control": {"ipc_name": "a"},
            "engine_env": [
                "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=/tmp/kv-instance"
            ],
        }],
    }
    assert resolve_kv_ledger_dir(cfg_instance) == "/tmp/kv-instance"

    cfg_default = {
        "instances": [{
            "name": "a",
            "model": "m/one",
            "kvcached_control": {"ipc_name": "a"},
        }],
    }
    assert resolve_kv_ledger_dir(cfg_default) == "/dev/shm"

    cfg_empty = {
        "instances": [{
            "name": "a",
            "model": "m/one",
            "kvcached_control": {"ipc_name": "a"},
            "kvcached_env": ["KVCACHED_PHYSICAL_GROWTH_LOCK_DIR="],
        }],
    }
    assert resolve_kv_ledger_dir(cfg_empty) == "/dev/shm"

    cfg_conflict = {
        "instances": [
            {
                "name": "a",
                "model": "m/one",
                "kvcached_env": [
                    "KVCACHED_IPC_NAME=a",
                    "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=/tmp/kv-a",
                ],
            },
            {
                "name": "b",
                "model": "m/two",
                "kvcached_env": [
                    "KVCACHED_IPC_NAME=b",
                    "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=/tmp/kv-b",
                ],
            },
        ],
    }
    with pytest.raises(ValueError,
                       match="multiple KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"):
        extract_kv_instances(cfg_conflict)


def test_inherited_env_ipc_name_and_ledger_dir(monkeypatch):
    monkeypatch.setenv("KVCACHED_IPC_NAME", "inherited-ipc")
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", "/tmp/inherited")
    inst = {"name": "a", "model": "m/one"}
    assert extract_kv_instances({"instances": [inst]}) == {
        "m/one": "inherited-ipc"
    }
    assert resolve_ipc_name(inst) == "inherited-ipc"
    assert resolve_kv_ledger_dir({"instances": [inst]}) == "/tmp/inherited"

    managed = {
        "name": "a",
        "model": "m/one",
        "kvcached_control": {},
    }
    assert collect_env_mods(managed)["KVCACHED_IPC_NAME"] == "inherited-ipc"

    reset = {
        "name": "a",
        "model": "m/one",
        "kvcached_env": [
            "KVCACHED_IPC_NAME=",
            "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=",
        ],
    }
    assert extract_kv_instances({"instances": [reset]}) == {}
    assert resolve_kv_ledger_dir({"instances": [reset]}) is None

    reset_managed = {
        "name": "a",
        "model": "m/one",
        "kvcached_control": {},
        "kvcached_env": [
            "KVCACHED_IPC_NAME=",
            "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=",
        ],
    }
    assert extract_kv_instances({"instances": [reset_managed]}) == {
        "m/one": "a"
    }
    assert collect_env_mods(reset_managed)["KVCACHED_IPC_NAME"] == "a"
    assert resolve_kv_ledger_dir({"instances": [reset_managed]}) == "/dev/shm"

    reset_global = {
        "kvcached": {
            "kvcached_ipc_name": "",
            "kvcached_physical_growth_lock_dir": "",
        },
        "instances": [inst],
    }
    assert extract_kv_instances(reset_global) == {}
    assert resolve_kv_ledger_dir(reset_global) is None


@pytest.mark.parametrize(
    "kvcached_yaml,instance_env_yaml,inherited,expected",
    [
        (
            "kvcached:\n"
            "  kvcached_physical_growth_lock_dir: /tmp/kv-ledger-test\n",
            "",
            "/wrong",
            "/tmp/kv-ledger-test",
        ),
        ("", "", "/tmp/kv-ledger-test", "/tmp/kv-ledger-test"),
        (
            "",
            "    kvcached_env:\n"
            "      - KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=\n",
            "/tmp/kv-ledger-test",
            "/dev/shm",
        ),
        (
            "kvcached:\n  kvcached_physical_growth_lock_dir: \"\"\n",
            "",
            "/tmp/kv-ledger-test",
            "/dev/shm",
        ),
        ("", "", None, "/dev/shm"),
    ],
)
async def test_frontend_uses_managed_worker_ledger_dir(
    tmp_path,
    monkeypatch,
    kvcached_yaml,
    instance_env_yaml,
    inherited,
    expected,
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        kvcached_yaml +
        "instances:\n"
        "  - name: worker1\n"
        "    model: meta-llama/Llama-3.2-1B\n"
        "    engine: vllm\n"
        "    engine_args:\n"
        "      - --port=12345\n" +
        instance_env_yaml +
        "    kvcached_control:\n"
        "      ipc_name: inst1\n"
    )
    if inherited is None:
        monkeypatch.delenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", raising=False)
    else:
        monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", inherited)
    captured = {}

    class FakeFrontend:
        def __init__(self, **kwargs):
            captured["kv_instances"] = kwargs["kv_instances"]
            captured["ledger_dir"] = os.environ.get(
                "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR")

        async def start(self):
            pass

    real_frontend = frontend_module.MultiLLMFrontend
    monkeypatch.setattr(frontend_module, "MultiLLMFrontend", FakeFrontend)
    monkeypatch.setattr(sys, "argv", [
        "frontend.py", "--config_path", str(config_path), "--port", "8080"
    ])
    await frontend_module.main()
    assert captured["ledger_dir"] == expected
    assert captured["kv_instances"] == {"meta-llama/Llama-3.2-1B": "inst1"}
    monkeypatch.setattr(frontend_module, "MultiLLMFrontend", real_frontend)

    def get_limit(ipc_name):
        if os.environ.get("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR") != expected:
            return {
                "instance": ipc_name,
                "status": "unavailable",
                "gpus": [],
                "complete_membership": False,
            }
        return {
            "instance": ipc_name,
            "status": "converged",
            "converged": True,
            "complete_membership": True,
            "gpus": [{
                "gpu": "gpu0",
                "generation": 1,
                "revision": 1,
                "charged_bytes": 64,
            }],
        }

    client = KVControlClient()
    client._loaded = True
    client._module = SimpleNamespace(get_instance_memory_limit=get_limit)
    instances = captured["kv_instances"]
    encoded = quote("meta-llama/Llama-3.2-1B", safe="")

    async with (
        _kv_frontend(instances, client) as port,
        aiohttp.ClientSession() as session,
        session.get(f"http://127.0.0.1:{port}/kv/status/{encoded}") as resp,
    ):
        assert resp.status == 200
        body = await resp.json()
        assert body["registered"] is True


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


async def test_launcher_propagates_ledger_env_over_stale_tmux(
    monkeypatch, tmp_path
):
    import launch as launch_module
    import utils as utils_module

    captured: dict[str, dict[str, str | None]] = {}
    commands: dict[str, str] = {}

    def fake_run(cmd, check=True, **kwargs):
        if cmd[:2] == ["tmux", "new-window"]:
            commands[cmd[cmd.index("-n") + 1]] = cmd[-1]

    monkeypatch.setattr(launch_module, "ensure_tmux_session", lambda _s: True)
    monkeypatch.setattr(utils_module.subprocess, "run", fake_run)

    real_launch = utils_module.launch_in_tmux

    def spy_launch(session, window_name, cmd, env_mod, inst):
        captured[window_name] = dict(env_mod)
        real_launch(session, window_name, cmd, env_mod, inst)

    monkeypatch.setattr(launch_module, "launch_in_tmux", spy_launch)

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

    # Case 1: launcher has current values while tmux server has stale prior values.
    monkeypatch.setenv("KVCACHED_IPC_NAME", "current")
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", "/tmp/current-dir")
    launch_module._launch_instances(cfg["instances"], {})
    launch_module._maybe_launch_router(cfg["router"], cfg_path)

    assert captured["worker1"]["KVCACHED_IPC_NAME"] == "current"
    assert captured["worker1"]["KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"] == "/tmp/current-dir"
    assert captured["frontend"]["KVCACHED_IPC_NAME"] == "current"
    assert captured["frontend"]["KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"] == "/tmp/current-dir"
    assert "export KVCACHED_IPC_NAME=current;" in commands["frontend"]
    assert "export KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=/tmp/current-dir;" in commands["frontend"]

    # Replaying frontend's pane env over stale tmux env resolves 'current', not 'prior'.
    stale_tmux = {
        "KVCACHED_IPC_NAME": "prior",
        "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR": "/tmp/stale-dir",
    }
    frontend_pane_env = {**stale_tmux, **{k: v for k, v in captured["frontend"].items() if v is not None}}
    monkeypatch.setenv("KVCACHED_IPC_NAME", frontend_pane_env["KVCACHED_IPC_NAME"])
    kv_instances = extract_kv_instances(cfg)
    assert kv_instances == {"repo/m": "current"}

    client = _FakeKVClient({
        "current": {"instance": "current", "available": True, "registered": True, "status": "converged"},
        "prior": {"instance": "prior", "available": True, "registered": True, "status": "converged"},
    })
    encoded = quote("repo/m", safe="")
    async with (
        _kv_frontend(kv_instances, client) as port,
        aiohttp.ClientSession() as session,
        session.get(f"http://127.0.0.1:{port}/kv/status/{encoded}") as resp,
    ):
        assert resp.status == 200
        body = await resp.json()
        assert body["instance"] == "current"

    # Case 2: launcher has neither var set -> tmux pane explicitly unsets stale vars.
    captured.clear()
    commands.clear()
    monkeypatch.delenv("KVCACHED_IPC_NAME", raising=False)
    monkeypatch.delenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", raising=False)
    launch_module._launch_instances(cfg["instances"], {})
    launch_module._maybe_launch_router(cfg["router"], cfg_path)

    assert "unset KVCACHED_IPC_NAME;" in commands["frontend"]
    assert "unset KVCACHED_PHYSICAL_GROWTH_LOCK_DIR;" in commands["frontend"]
    assert "unset KVCACHED_PHYSICAL_GROWTH_LOCK_DIR;" in commands["worker1"]


@pytest.mark.parametrize("using_venv", [False, True])
def test_launcher_starts_vllm_with_and_without_venv(
    monkeypatch, tmp_path, using_venv
):
    import launch as launch_module
    import utils as utils_module

    commands: dict[str, str] = {}

    def fake_run(cmd, check=True, **kwargs):
        if cmd[:2] == ["tmux", "new-window"]:
            commands[cmd[cmd.index("-n") + 1]] = cmd[-1]

    monkeypatch.setattr(launch_module, "ensure_tmux_session", lambda _s: True)
    monkeypatch.setattr(utils_module.subprocess, "run", fake_run)

    vllm: dict[str, object] = {"name": "w1", "model": "repo/a", "engine": "vllm"}
    python = "python"
    if using_venv:
        vllm.update(using_venv=True, venv_path=str(tmp_path))
        python = shlex.quote(str(tmp_path.resolve() / "bin" / "python"))
    instances = launch_module._parse_cfg({
        "instances": [vllm, {"name": "w2", "model": "repo/b", "engine": "sglang"}],
    })

    launched = launch_module._launch_instances(instances, {})

    assert [inst["name"] for inst in launched] == ["w1", "w2"]
    assert f"; {python} -m vllm.entrypoints.openai.api_server --model repo/a;" in commands["w1"]
