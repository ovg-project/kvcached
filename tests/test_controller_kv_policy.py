# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for controller traffic-driven kvcached control policy."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import aiohttp
import pytest
import yaml
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module
from kv_policy import KVControlPolicy, KVPolicyConfig, parse_kv_target
from sleep_manager import SleepConfig
from utils import extract_kv_instances, extract_kv_policy


class _FakeStats:
    def __init__(self, *, inflight=0, rate=0.0):
        self.inflight_requests = inflight
        self._rate = rate

    def get_request_rate(self, window):
        return self._rate


class _FakeTrafficMonitor:
    def __init__(self):
        self.stats = {}

    def get_model_stats(self, model_name):
        return self.stats.get(model_name)


class _FakeSleepManager:
    def __init__(self):
        self.sleeping = set()

    def is_model_sleeping_or_transitioning(self, model_name):
        return model_name in self.sleeping


class _FakePolicyClient:
    def __init__(self):
        self.available = True
        self.registered = True
        self.complete_membership = True
        self.partial_next = False
        self.generation = 1
        self.revision = 1
        self.limit_rev = 1
        self.retention_rev = 1
        self.calls = []

    def status(self, ipc_name):
        if not self.available:
            return {
                "instance": ipc_name,
                "available": False,
                "registered": False,
                "reason": "no _C",
            }
        if not self.registered:
            return {
                "instance": ipc_name,
                "available": True,
                "registered": False,
                "status": "unavailable",
            }
        return {
            "instance": ipc_name,
            "available": True,
            "registered": True,
            "complete_membership": self.complete_membership,
            "status": "converged",
            "generation": self.generation,
            "details": [{
                "gpu": "gpu0",
                "revision": self.revision,
                "limit_revision": self.limit_rev,
                "retention_revision": self.retention_rev,
            }],
        }

    def apply(self, ipc_name, **fields):
        self.calls.append((ipc_name, dict(fields)))
        if self.partial_next:
            self.partial_next = False
            self.revision += 1
            return {
                "instance": ipc_name,
                "available": True,
                "accepted": False,
                "status": "partial",
                "prefix_cache_retention": {
                    "accepted": False,
                    "status": "partial",
                    "gpus": [
                        {
                            "gpu": "gpu0",
                            "status": "accepted",
                            "retention_revision": self.revision,
                        },
                        {"gpu": "gpu1", "status": "rejected"},
                    ],
                },
            }
        res = {
            "instance": ipc_name,
            "available": True,
            "accepted": True,
            "status": "accepted",
        }
        if any(k != "prefix_cache_retention" for k in fields):
            self.revision += 1
            if "limit_bytes" in fields:
                self.limit_rev = self.revision
            res["controls"] = {
                "accepted": True,
                "status": "accepted",
                "gpus": [{"gpu": "gpu0", "revision": self.revision}],
            }
        if "prefix_cache_retention" in fields:
            self.revision += 1
            self.retention_rev = self.revision
            res["prefix_cache_retention"] = {
                "accepted": True,
                "status": "accepted",
                "gpus": [{"gpu": "gpu0", "retention_revision": self.revision}],
            }
        return res


@asynccontextmanager
async def _policy_frontend(kv_instances, kv_targets, client):
    server_obj = frontend_module.MultiLLMFrontend(
        port=0,
        model_config_json={"models": {}},
        sleep_config=SleepConfig(),
        kv_instances=kv_instances,
        kv_client=client,
        kv_targets=kv_targets,
        kv_policy_config=KVPolicyConfig(enabled=True),
    )
    test_server = TestServer(server_obj.app)
    await test_server.start_server()
    try:
        yield test_server.port, server_obj
    finally:
        await test_server.close()


def test_extract_kv_policy_validation():
    cfg = {
        "kvcached_policy": {
            "enabled": True,
            "check_interval_seconds": 15,
            "request_rate_window_seconds": 120,
        },
        "instances": [{
            "name": "inst1",
            "model": "meta-llama/Llama-3.2-1B",
            "kvcached_control": {
                "ipc_name": "inst1",
                "max": "8G",
                "min": "1G",
                "priority": 10,
                "prefix_cache_retention": 4096,
                "idle_prefix_cache_retention": 0,
            },
        }],
    }
    policy_cfg, targets = extract_kv_policy(cfg)
    assert policy_cfg.enabled is True
    assert policy_cfg.check_interval_seconds == 15
    assert targets["meta-llama/Llama-3.2-1B"].desired_fields(active=True) == {
        "limit_bytes": 8 * 1024**3,
        "min_bytes": 1024**3,
        "priority": 10,
        "prefix_cache_retention": 4096,
    }
    assert targets["meta-llama/Llama-3.2-1B"].desired_fields(active=False)[
        "prefix_cache_retention"] == 0

    with pytest.raises(ValueError, match="unknown kvcached_policy keys"):
        extract_kv_policy({"kvcached_policy": {"bogus": 1}})

    with pytest.raises(ValueError, match="unknown kvcached_control keys"):
        parse_kv_target({"model": "m", "kvcached_control": {"bogus": 1}})

    with pytest.raises(ValueError, match="requires kvcached_control.prefix_cache_retention"):
        parse_kv_target({
            "model": "m",
            "kvcached_control": {"ipc_name": "m", "idle_prefix_cache_retention": 0},
        })

    with pytest.raises(ValueError, match="check_interval_seconds must be positive"):
        KVPolicyConfig(check_interval_seconds=0)

    with pytest.raises(ValueError, match="ambiguous model"):
        extract_kv_policy({
            "kvcached_policy": {"enabled": True},
            "instances": [
                {"name": "a", "model": "dup", "kvcached_control": {"ipc_name": "a", "max": "4G"}},
                {"name": "b", "model": "dup", "kvcached_control": {"ipc_name": "b", "max": "4G"}},
            ],
        })

    with pytest.raises(ValueError, match="share ledger name"):
        extract_kv_policy({
            "kvcached_policy": {"enabled": True},
            "instances": [
                {"name": "a", "model": "m1", "kvcached_control": {"ipc_name": "same", "max": "4G"}},
                {"name": "b", "model": "m2", "kvcached_control": {"ipc_name": "same", "max": "4G"}},
            ],
        })

    # Verify controller/example-config.yaml parses cleanly (disabled by default, valid when enabled).
    example_path = Path(__file__).parent.parent / "controller" / "example-config.yaml"
    raw_example = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    assert "idle_empty_cache_enabled" in raw_example["sleep_manager"]
    assert extract_kv_instances(raw_example)
    example_policy, example_targets = extract_kv_policy(raw_example)
    assert example_policy.enabled is False
    assert example_targets == {}
    raw_example["kvcached_policy"]["enabled"] = True
    enabled_policy, enabled_targets = extract_kv_policy(raw_example)
    assert enabled_policy.enabled is True
    assert enabled_targets


async def test_kv_control_policy_traffic_and_cooperative_yield():
    client = _FakePolicyClient()
    traffic = _FakeTrafficMonitor()
    sleep = _FakeSleepManager()
    target = parse_kv_target({
        "model": "m1",
        "kvcached_control": {
            "ipc_name": "inst1",
            "max": "8G",
            "prefix_cache_retention": 2048,
            "idle_prefix_cache_retention": 0,
        },
    })
    assert target is not None
    policy = KVControlPolicy(client, traffic, sleep, {"m1": target})

    assert policy.state("unknown") == {
        "managed": False,
        "released": False,
        "reason": None,
    }

    # Sleeping model is skipped.
    sleep.sleeping.add("m1")
    await policy.run_once()
    assert client.calls == []
    sleep.sleeping.remove("m1")

    # Unavailable ledger is skipped.
    client.available = False
    await policy.run_once()
    assert client.calls == []
    client.available = True

    # Idle pass applies static max + idle retention.
    await policy.run_once()
    assert client.calls == [("inst1", {
        "limit_bytes": 8 * 1024**3,
        "prefix_cache_retention": 0,
    })]

    # Unchanged state does not republish.
    await policy.run_once()
    assert len(client.calls) == 1

    # Active traffic via request rate updates only prefix_cache_retention.
    traffic.stats["m1"] = _FakeStats(rate=0.5)
    await policy.run_once()
    assert client.calls[-1] == ("inst1", {"prefix_cache_retention": 2048})

    # External writer changing only priority/min (revision bumps without limit_revision) -> yields.
    client.revision += 1
    # Incomplete membership snapshot does not falsely release.
    client.complete_membership = False
    await policy.run_once()
    assert policy.state("m1")["released"] is False
    client.complete_membership = True

    traffic.stats["m1"] = _FakeStats(inflight=0)
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert len(client.calls) == 2

    # Resume hands control back to policy and republishes.
    policy.resume("m1")
    await policy.run_once()
    assert policy.state("m1")["managed"] is True
    assert len(client.calls) == 3

    # Unregistered instance forgets state and reapplies once registered again.
    client.registered = False
    await policy.run_once()
    client.registered = True
    await policy.run_once()
    assert len(client.calls) == 4

    # Engine restart (new generation) resets and reapplies.
    client.generation += 1
    await policy.run_once()
    assert len(client.calls) == 5

    # Partial apply bumping gpu0's revision does not falsely release on next tick.
    client.partial_next = True
    traffic.stats["m1"] = _FakeStats(rate=1.0)
    await policy.run_once()
    assert policy.state("m1")["released"] is False

    # Next tick retries cleanly instead of releasing as an external write.
    await policy.run_once()
    assert policy.state("m1")["released"] is False

    # start/stop background loop cleanly.
    policy.config = KVPolicyConfig(enabled=True, check_interval_seconds=0.05)
    await policy.start()
    await policy.stop()


async def test_kv_action_releases_and_resumes_policy():
    client = _FakePolicyClient()
    target = parse_kv_target({
        "model": "meta-llama/Llama-3.2-1B",
        "kvcached_control": {"ipc_name": "inst1", "max": "8G"},
    })
    assert target is not None
    instances = {"meta-llama/Llama-3.2-1B": "inst1"}
    targets = {"meta-llama/Llama-3.2-1B": target}
    encoded = quote("meta-llama/Llama-3.2-1B", safe="")

    async with _policy_frontend(instances, targets, client) as (port, srv), \
            aiohttp.ClientSession() as session:
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"max": "4G"},
        ) as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body["policy"]["released"] is True

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"policy": "auto", "max": "8G"},
        ) as resp:
            assert resp.status == 400

        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"policy": "auto"},
        ) as resp:
            assert resp.status == 200
            body = await resp.json()
            assert body["policy"]["managed"] is True
            assert body["policy"]["released"] is False

        # policy: auto when kv_policy is disabled returns 400.
        srv.kv_policy = None
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"policy": "auto"},
        ) as resp:
            assert resp.status == 400

        # policy: auto for a model not in kv_policy.targets returns 400.
        srv.kv_policy = KVControlPolicy(
            client, srv.traffic_monitor, srv.sleep_manager, {},
            KVPolicyConfig(enabled=True),
        )
        async with session.post(
            f"http://127.0.0.1:{port}/kv/action/{encoded}",
            json={"policy": "auto"},
        ) as resp:
            assert resp.status == 400
