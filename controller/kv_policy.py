# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in traffic-driven kvcached control policy for the controller."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from kv_control import (
    KV_ACTION_KEYS,
    KVControlClient,
    _parse_int64,
    parse_kv_action,
    resolve_ipc_name,
)

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

_TARGET_KEYS = (*KV_ACTION_KEYS, "ipc_name", "idle_prefix_cache_retention")


@dataclass(frozen=True)
class KVInstanceTarget:
    """Configured kvcached controls for one instance."""

    ipc_name: str
    static_fields: dict[str, Any]
    active_retention: int | None = None
    idle_retention: int | None = None

    def desired_fields(self, *, active: bool) -> dict[str, Any]:
        fields = dict(self.static_fields)
        retention = self.active_retention if active else self.idle_retention
        if retention is not None:
            fields["prefix_cache_retention"] = retention
        return fields


def parse_kv_target(
    inst: Mapping[str, Any],
    *,
    global_env: Mapping[str, str] | None = None,
) -> KVInstanceTarget | None:
    """Parse an instance's ``kvcached_control`` block into a policy target."""
    raw = inst.get("kvcached_control")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("'kvcached_control' must be a mapping")
    unknown = sorted(set(raw) - set(_TARGET_KEYS))
    if unknown:
        raise ValueError(
            f"unknown kvcached_control keys: {', '.join(unknown)}; "
            f"allowed keys are {', '.join(_TARGET_KEYS)}")

    ipc_name = resolve_ipc_name(inst, global_env=global_env)
    action_input = {k: raw[k] for k in KV_ACTION_KEYS if raw.get(k) is not None}
    parsed = parse_kv_action(action_input) if action_input else {}
    active_retention = parsed.pop("prefix_cache_retention", None)
    idle_retention = (
        _parse_int64(raw["idle_prefix_cache_retention"],
                     field="idle_prefix_cache_retention", minimum=-1)
        if raw.get("idle_prefix_cache_retention") is not None else None
    )
    if idle_retention is not None and active_retention is None:
        raise ValueError(
            "kvcached_control.idle_prefix_cache_retention requires "
            "kvcached_control.prefix_cache_retention")
    if not parsed and active_retention is None and idle_retention is None:
        return None
    return KVInstanceTarget(
        ipc_name=ipc_name,
        static_fields=parsed,
        active_retention=active_retention,
        idle_retention=idle_retention,
    )


@dataclass(frozen=True)
class KVPolicyConfig:
    """Settings for the traffic-driven kvcached control loop."""

    enabled: bool = False
    check_interval_seconds: float = 30.0
    request_rate_window_seconds: int = 60

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("kvcached_policy.enabled must be a boolean")
        if (isinstance(self.check_interval_seconds, bool)
                or not isinstance(self.check_interval_seconds, (int, float))
                or self.check_interval_seconds <= 0):
            raise ValueError(
                "kvcached_policy.check_interval_seconds must be positive")
        if (isinstance(self.request_rate_window_seconds, bool)
                or not isinstance(self.request_rate_window_seconds, int)
                or self.request_rate_window_seconds <= 0):
            raise ValueError(
                "kvcached_policy.request_rate_window_seconds must be a positive integer")


def _snapshot_owned(status: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """Return per-GPU ``(generation, revision)`` pairs from a status snapshot."""
    owned: dict[str, tuple[int, int]] = {}
    for gpu_state in status.get("details") or ():
        gpu = gpu_state.get("gpu")
        gen = gpu_state.get("generation")
        rev = gpu_state.get("revision")
        if gpu and gen is not None and rev is not None:
            owned[gpu] = (int(gen), int(rev))
    return owned


def _apply_accepted_owned(
    res: Mapping[str, Any],
    fallback_gens: Mapping[str, int],
) -> dict[str, tuple[int, int]]:
    """Extract per-GPU ``(generation, revision)`` pairs accepted by ``apply()``."""
    owned: dict[str, tuple[int, int]] = {}
    for key, rev_field in (("controls", "revision"),
                           ("prefix_cache_retention", "retention_revision")):
        sub = res.get(key)
        if not isinstance(sub, Mapping):
            continue
        for gpu_state in sub.get("gpus") or ():
            gpu_status = gpu_state.get("status")
            if gpu_status is not None and gpu_status != "accepted":
                continue
            gpu = gpu_state.get("gpu")
            if not gpu:
                continue
            raw_gen = gpu_state.get("generation")
            gen = int(raw_gen) if raw_gen is not None else fallback_gens.get(gpu)
            raw_rev = gpu_state.get(rev_field)
            if raw_rev is None:
                raw_rev = gpu_state.get("revision")
            if gen is None or raw_rev is None:
                continue
            rev = int(raw_rev)
            prev = owned.get(gpu)
            if prev is None or (prev[0] == gen and rev > prev[1]):
                owned[gpu] = (gen, rev)
    return owned


def _has_gpu_status(res: Mapping[str, Any], statuses: set[str]) -> bool:
    for key in ("controls", "prefix_cache_retention"):
        sub = res.get(key)
        if not isinstance(sub, Mapping):
            continue
        for gpu_state in sub.get("gpus") or ():
            if gpu_state.get("status") in statuses:
                return True
    return False


class KVControlPolicy:
    """Publish configured kvcached controls as traffic changes.

    Only changed fields are written, conditioned on the per-GPU generation and
    revision observed before publishing. If an external writer (such as
    ``kvctl`` or ``POST /kv/action``) changes an instance's ledger revision,
    the policy yields ownership until ``resume()`` is called.
    """

    def __init__(self,
                 client: KVControlClient,
                 traffic_monitor: Any,
                 sleep_manager: Any,
                 targets: Mapping[str, KVInstanceTarget],
                 config: KVPolicyConfig | None = None) -> None:
        self.client = client
        self.traffic_monitor = traffic_monitor
        self.sleep_manager = sleep_manager
        self.targets = dict(targets)
        self.config = config or KVPolicyConfig()
        self._applied: dict[str, dict[str, Any]] = {}
        self._owned: dict[str, dict[str, tuple[int, int]]] = {}
        self._released: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._running = False
        self._task: asyncio.Task[None] | None = None

    def lock_for(self, model_name: str) -> asyncio.Lock:
        """Return the per-model lock serializing policy ticks and manual actions."""
        lock = self._locks.get(model_name)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[model_name] = lock
        return lock

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("kvcached control policy started (%d instance(s))",
                    len(self.targets))

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def release(self, model_name: str, reason: str = "manual override") -> None:
        """Stop managing an instance until ``resume()`` is called."""
        if model_name in self.targets and model_name not in self._released:
            self._released[model_name] = reason
            self._forget(model_name)
            logger.info("kvcached policy released %s: %s", model_name, reason)

    def resume(self, model_name: str) -> None:
        """Return an instance to policy management."""
        if model_name in self._released:
            del self._released[model_name]
            self._forget(model_name)
            logger.info("kvcached policy resumed %s", model_name)

    def state(self, model_name: str) -> dict[str, Any]:
        if model_name not in self.targets:
            return {"managed": False, "released": False, "reason": None}
        released = model_name in self._released
        return {
            "managed": not released,
            "released": released,
            "reason": self._released.get(model_name),
        }

    def _forget(self, model_name: str) -> None:
        self._applied.pop(model_name, None)
        self._owned.pop(model_name, None)

    def _is_active(self, model_name: str) -> bool:
        stats = self.traffic_monitor.get_model_stats(model_name)
        if not stats:
            return False
        return (stats.inflight_requests > 0
                or stats.get_request_rate(
                    self.config.request_rate_window_seconds) > 0.0)

    async def run_once(self) -> dict[str, dict[str, Any]]:
        """Evaluate all managed instances once and apply changed controls."""
        results: dict[str, dict[str, Any]] = {}
        for model_name, target in self.targets.items():
            async with self.lock_for(model_name):
                if model_name in self._released:
                    continue
                if self.sleep_manager.is_model_sleeping_or_transitioning(model_name):
                    continue
                status = await asyncio.to_thread(self.client.status, target.ipc_name)
                if (not status.get("available")
                        or not status.get("registered")
                        or not status.get("complete_membership", True)):
                    continue

                current = _snapshot_owned(status)
                if not current:
                    continue

                owned = self._owned.get(model_name)
                if owned:
                    common = set(owned) & set(current)
                    if not common or any(current[g][0] != owned[g][0] for g in common):
                        self._forget(model_name)
                    elif any(current[g][1] != owned[g][1] for g in common):
                        self.release(model_name, "external writer changed ledger revision")
                        continue

                desired = target.desired_fields(active=self._is_active(model_name))
                previous = self._applied.get(model_name, {})
                diff = {k: v for k, v in desired.items() if previous.get(k) != v}
                if not diff:
                    continue

                generations = {gpu: gen for gpu, (gen, _) in current.items()}
                next_revs = {gpu: rev + 1 for gpu, (_, rev) in current.items()}
                res = await asyncio.to_thread(
                    lambda ipc=target.ipc_name, d=diff, r=next_revs, g=generations:
                        self.client.apply(
                            ipc,
                            revision=r,
                            generations=g,
                            allow_idempotent=False,
                            **d,
                        )
                )
                results[model_name] = res
                if res.get("accepted"):
                    self._applied[model_name] = dict(desired)
                    updated = _apply_accepted_owned(res, generations)
                    if updated:
                        self._owned[model_name] = {**current, **updated}
                    else:
                        after = await asyncio.to_thread(
                            self.client.status, target.ipc_name)
                        if after.get("registered") and after.get("complete_membership", True):
                            self._owned[model_name] = _snapshot_owned(after)
                elif _has_gpu_status(res, {"stale", "conflict", "idempotent"}):
                    self.release(model_name, "concurrent external write detected")
                elif _has_gpu_status(res, {"instance_changed"}):
                    self._forget(model_name)
                else:
                    applied = self._applied.get(model_name)
                    if applied is not None:
                        for key in diff:
                            applied.pop(key, None)
                    if res.get("status") == "partial":
                        partial_owned = _apply_accepted_owned(res, generations)
                        if partial_owned:
                            self._owned[model_name] = {
                                **self._owned.get(model_name, current),
                                **partial_owned,
                            }
                    err = str(res.get("reason") or res.get("status") or "rejected")
                    logger.warning("kvcached policy apply failed for %s: %s",
                                   model_name, err)
        return results

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001
                logger.warning("kvcached policy pass failed: %s", error)
            await asyncio.sleep(self.config.check_interval_seconds)
