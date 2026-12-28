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
    """In-memory multi-GPU ledger client enforcing per-GPU generation/revision CAS."""

    def __init__(self, gpu_generations=None):
        self.available = True
        self.registered = True
        self.complete_membership = True
        gens = gpu_generations or {"gpu0": 1}
        self.gpus = {
            gpu: {
                "generation": gen,
                "revision": 0,
                "limit": None,
                "limit_revision": 0,
                "priority": 0,
                "retention": None,
                "retention_revision": 0,
            }
            for gpu, gen in gens.items()
        }
        self.fail_gpus: set[str] = set()
        self.calls: list[tuple[str, dict]] = []
        self.before_apply = None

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
        details = [
            {
                "gpu": gpu,
                "generation": state["generation"],
                "revision": state["revision"],
            }
            for gpu, state in self.gpus.items()
        ]
        return {
            "instance": ipc_name,
            "available": True,
            "registered": True,
            "complete_membership": self.complete_membership,
            "status": "converged",
            "generation": details[0]["generation"],
            "details": details,
        }

    def external_write(self, *, limit=None, priority=None, retention=None):
        """Simulate an out-of-band kvctl write incrementing each GPU's revision."""
        for state in self.gpus.values():
            state["revision"] += 1
            if limit is not None:
                state["limit"] = limit
                state["limit_revision"] = state["revision"]
            if priority is not None:
                state["priority"] = priority
            if retention is not None:
                state["retention"] = retention
                state["retention_revision"] = state["revision"]

    def _publish_step(self, rev, generations, *, rev_field,
                      limit=None, priority=None, retention=None):
        gpu_results = []
        for gpu, state in self.gpus.items():
            if gpu in self.fail_gpus:
                gpu_results.append({"gpu": gpu, "status": "not_ready"})
                continue
            if generations is not None and generations.get(gpu) != state["generation"]:
                gpu_results.append({
                    "gpu": gpu,
                    "status": "instance_changed",
                    "generation": state["generation"],
                })
                continue
            gpu_rev = rev[gpu] if isinstance(rev, dict) else rev
            if gpu_rev is not None and state["revision"] > 0:
                if gpu_rev < state["revision"]:
                    gpu_results.append({"gpu": gpu, "status": "stale"})
                    continue
                if gpu_rev == state["revision"]:
                    matches = (
                        (limit is None or (
                            state["limit_revision"] == gpu_rev
                            and state["limit"] == limit
                        ))
                        and (priority is None or state["priority"] == priority)
                        and (retention is None or (
                            state["retention_revision"] == gpu_rev
                            and state["retention"] == retention
                        ))
                    )
                    if matches:
                        gpu_results.append({
                            "gpu": gpu,
                            "status": "idempotent",
                            "generation": state["generation"],
                            rev_field: state["revision"],
                        })
                    else:
                        gpu_results.append({"gpu": gpu, "status": "conflict"})
                    continue
                state["revision"] = gpu_rev
            elif gpu_rev is not None:
                state["revision"] = gpu_rev
            else:
                state["revision"] += 1
            if limit is not None:
                state["limit"] = limit
                state["limit_revision"] = state["revision"]
            if priority is not None:
                state["priority"] = priority
            if retention is not None:
                state["retention"] = retention
                state["retention_revision"] = state["revision"]
            gpu_results.append({
                "gpu": gpu,
                "status": "accepted",
                "generation": state["generation"],
                rev_field: state["revision"],
            })
        accepted = [r["status"] in ("accepted", "idempotent") for r in gpu_results]
        return {
            "accepted": all(accepted),
            "status": (
                "accepted" if all(accepted) else
                "partial" if any(accepted) else
                "rejected"
            ),
            "gpus": gpu_results,
        }

    def apply(self, ipc_name, *, revision=None, generations=None,
              allow_idempotent=True, **fields):
        if self.before_apply is not None:
            hook = self.before_apply
            self.before_apply = None
            hook()
        self.calls.append((ipc_name, dict(fields)))
        cas_conflicts = {"stale", "conflict", "instance_changed"}
        if not allow_idempotent:
            cas_conflicts.add("idempotent")
        res: dict = {"instance": ipc_name, "available": True}
        outcomes: list[bool] = []
        statuses: list[str] = []
        ret_rev = (
            max(revision.values()) if isinstance(revision, dict) and revision
            else revision
        )

        has_controls = any(k != "prefix_cache_retention" for k in fields)
        if has_controls:
            ctrl_res = self._publish_step(
                revision, generations, rev_field="revision",
                limit=fields.get("limit_bytes"),
                priority=fields.get("priority"),
            )
            res["controls"] = ctrl_res
            ctrl_gpu_statuses = {r["status"] for r in ctrl_res["gpus"]}
            if revision is not None and (ctrl_gpu_statuses & cas_conflicts):
                res["accepted"] = False
                res["status"] = (
                    "partial" if "accepted" in ctrl_gpu_statuses else "conflict"
                )
                return res
            outcomes.append(ctrl_res["accepted"])
            statuses.append(ctrl_res["status"])
            if isinstance(ret_rev, int) and (
                ctrl_res["accepted"] or ctrl_res["status"] == "partial"
            ):
                ret_rev += 1

        if "prefix_cache_retention" in fields:
            ret_res = self._publish_step(
                ret_rev,
                generations,
                rev_field="retention_revision",
                retention=fields["prefix_cache_retention"],
            )
            res["prefix_cache_retention"] = ret_res
            ret_gpu_statuses = {r["status"] for r in ret_res["gpus"]}
            ret_accepted = ret_res["accepted"] and not (
                not allow_idempotent and "idempotent" in ret_gpu_statuses
            )
            ret_status = (
                "conflict" if (not allow_idempotent and "idempotent" in ret_gpu_statuses)
                else ret_res["status"]
            )
            outcomes.append(ret_accepted)
            statuses.append(ret_status)

        res["accepted"] = all(outcomes)
        res["status"] = (
            "accepted" if res["accepted"] else
            "partial" if (any(outcomes) or "partial" in statuses) else
            statuses[0]
        )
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
        await server_obj.router.close()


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

    # Sleeping and unavailable instances are skipped.
    sleep.sleeping.add("m1")
    await policy.run_once()
    assert client.calls == []
    sleep.sleeping.remove("m1")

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

    # Active traffic updates only prefix_cache_retention.
    traffic.stats["m1"] = _FakeStats(rate=0.5)
    await policy.run_once()
    assert client.calls[-1] == ("inst1", {"prefix_cache_retention": 2048})

    # External kvctl write followed by a busy/inconclusive read (registered=False)
    # must NOT clear ownership history; the next complete read must yield.
    client.external_write()
    client.registered = False
    await policy.run_once()
    assert policy.state("m1")["released"] is False
    assert len(client.calls) == 2

    client.registered = True
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert len(client.calls) == 2

    # Resume hands control back to policy and republishes.
    policy.resume("m1")
    await policy.run_once()
    assert policy.state("m1")["managed"] is True
    assert len(client.calls) == 3

    # Engine restart (new generation) resets and reapplies.
    client.gpus["gpu0"]["generation"] += 1
    await policy.run_once()
    assert len(client.calls) == 4

    # start/stop background loop cleanly.
    policy.config = KVPolicyConfig(enabled=True, check_interval_seconds=0.05)
    await policy.start()
    await policy.stop()


async def test_multi_gpu_distinct_generations_and_partial_repair():
    client = _FakePolicyClient(
        gpu_generations={"gpu0": 1, "gpu1": 5, "gpu2": 9, "gpu3": 13}
    )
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

    # Initial idle publish succeeds across all 4 GPUs with distinct generations.
    await policy.run_once()
    assert all(s["retention"] == 0 for s in client.gpus.values())

    # Active publish fails on gpu3 (3 GPUs accept 2048, gpu3 stays at 0).
    traffic.stats["m1"] = _FakeStats(inflight=1)
    client.fail_gpus = {"gpu3"}
    await policy.run_once()
    assert policy.state("m1")["released"] is False
    assert client.gpus["gpu0"]["retention"] == 2048
    assert client.gpus["gpu3"]["retention"] == 0

    # Traffic flips back to idle before retry: dirty field must still publish 0
    # so all 4 GPUs converge to matching idle retention (0, 0, 0, 0).
    client.fail_gpus.clear()
    traffic.stats["m1"] = _FakeStats(inflight=0)
    await policy.run_once()
    assert policy.state("m1")["released"] is False
    assert all(s["retention"] == 0 for s in client.gpus.values())


async def test_concurrent_kvctl_between_status_and_apply_yields():
    client = _FakePolicyClient()
    traffic = _FakeTrafficMonitor()
    sleep = _FakeSleepManager()
    target = parse_kv_target({
        "model": "m1",
        "kvcached_control": {
            "ipc_name": "inst1",
            "prefix_cache_retention": 2048,
            "idle_prefix_cache_retention": 0,
        },
    })
    assert target is not None
    policy = KVControlPolicy(client, traffic, sleep, {"m1": target})

    await policy.run_once()
    assert client.gpus["gpu0"]["retention"] == 0

    # Simulate kvctl publishing 777 after status() read and before apply().
    traffic.stats["m1"] = _FakeStats(inflight=1)
    client.before_apply = lambda: client.external_write(retention=777)
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert client.gpus["gpu0"]["retention"] == 777


async def test_two_gpu_partial_retry_guards_each_gpu_revision():
    client = _FakePolicyClient(gpu_generations={"gpu0": 1, "gpu1": 1})
    traffic = _FakeTrafficMonitor()
    sleep = _FakeSleepManager()
    target = parse_kv_target({
        "model": "m1",
        "kvcached_control": {"ipc_name": "inst1", "max": "8G"},
    })
    assert target is not None
    policy = KVControlPolicy(client, traffic, sleep, {"m1": target})

    # Partial 8 GiB write leaves GPU revisions at (1, 0).
    client.fail_gpus = {"gpu1"}
    await policy.run_once()
    client.fail_gpus.clear()
    assert (client.gpus["gpu0"]["revision"], client.gpus["gpu1"]["revision"]) == (1, 0)

    # Before retry, kvctl sets both GPUs to 4 GiB -> revisions (2, 1).
    four_gib = 4 * 1024**3
    client.before_apply = lambda: client.external_write(limit=four_gib)
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert client.gpus["gpu0"]["limit"] == four_gib
    assert client.gpus["gpu1"]["limit"] == four_gib


async def test_unchanged_priority_idempotent_yields_before_retention():
    client = _FakePolicyClient()
    traffic = _FakeTrafficMonitor()
    sleep = _FakeSleepManager()
    target = parse_kv_target({
        "model": "m1",
        "kvcached_control": {
            "ipc_name": "inst1",
            "priority": 0,
            "prefix_cache_retention": 2048,
        },
    })
    assert target is not None
    policy = KVControlPolicy(client, traffic, sleep, {"m1": target})
    traffic.stats["m1"] = _FakeStats(inflight=1)

    # After status() observes revision 0, operator publishes retention 777 at
    # revision 1 (priority stays 0). The priority write hits "idempotent", so
    # the policy must yield before publishing 2048.
    client.before_apply = lambda: client.external_write(retention=777)
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert client.gpus["gpu0"]["retention"] == 777
    assert client.gpus["gpu0"]["revision"] == 1

    # 777 survives the next tick with the policy still released.
    await policy.run_once()
    assert policy.state("m1")["released"] is True
    assert client.gpus["gpu0"]["retention"] == 777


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


def test_kv_control_client_apply_cas_short_circuits_on_conflict():
    from types import SimpleNamespace

    from kv_control import KVControlClient

    ret_calls: list[dict] = []

    def fake_set_retention(tokens, **kw):
        ret_calls.append({"tokens": tokens, **kw})
        return {"accepted": True, "status": "accepted"}

    client = KVControlClient()
    client._loaded = True
    client._module = SimpleNamespace(
        set_instance_controls=lambda **kw: {
            "accepted": False,
            "status": "rejected",
            "gpus": [{"gpu": "gpu0", "status": "conflict"}],
        },
        set_prefix_cache_retention_limit=fake_set_retention,
    )

    res = client.apply(
        "inst1",
        revision=2,
        generations={"gpu0": 1},
        limit_bytes=1024,
        prefix_cache_retention=2048,
    )
    assert res["accepted"] is False
    assert ret_calls == []

    # Fresh policy write (allow_idempotent=False) must yield on idempotent
    # before writing retention.
    client._module.set_instance_controls = lambda **kw: {
        "accepted": True,
        "status": "accepted",
        "gpus": [{"gpu": "gpu0", "status": "idempotent", "revision": 1}],
    }
    res_idem_policy = client.apply(
        "inst1",
        revision={"gpu0": 1},
        generations={"gpu0": 1},
        allow_idempotent=False,
        priority=0,
        prefix_cache_retention=2048,
    )
    assert res_idem_policy["accepted"] is False
    assert res_idem_policy["status"] == "conflict"
    assert ret_calls == []

    # Explicit retry (default allow_idempotent=True) still accepts idempotent
    # and advances retention to the next revision.
    res_idem_retry = client.apply(
        "inst1",
        revision=2,
        generations={"gpu0": 1},
        priority=0,
        prefix_cache_retention=2048,
    )
    assert res_idem_retry["accepted"] is True
    assert ret_calls == [{
        "tokens": 2048,
        "instance_name": "inst1",
        "revision": 3,
        "generations": {"gpu0": 1},
    }]
    ret_calls.clear()

    # When controls succeed at revision 2, retention receives revision 3.
    client._module.set_instance_controls = lambda **kw: {
        "accepted": True,
        "status": "accepted",
        "gpus": [{"gpu": "gpu0", "status": "accepted", "revision": kw["revision"]}],
    }
    res_ok = client.apply(
        "inst1",
        revision=2,
        generations={"gpu0": 1},
        limit_bytes=1024,
        prefix_cache_retention=2048,
    )
    assert res_ok["accepted"] is True
    assert ret_calls == [{
        "tokens": 2048,
        "instance_name": "inst1",
        "revision": 3,
        "generations": {"gpu0": 1},
    }]
