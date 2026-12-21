# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Read-only kvcached ledger client and instance-name helpers for controller."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from typing import Any

from kvcached.utils import _sanitize_segment, get_kvcached_logger

logger = get_kvcached_logger()


def _sanitize_ipc_name(raw_name: str, *, field: str) -> str:
    """Normalize an IPC name the same way kvcached's engine runtime does."""
    if not raw_name.strip():
        raise ValueError(f"{field} must not be empty")
    sanitized = _sanitize_segment(raw_name)
    if sanitized != raw_name:
        logger.warning("%s %r is registered by kvcached as %r", field,
                       raw_name, sanitized)
    return sanitized


def parse_instance_env(inst: Mapping[str, Any]) -> dict[str, str]:
    """Parse ``engine_env`` then ``kvcached_env`` into one env mapping.

    Last entry wins and raw values are preserved without stripping so launcher
    and lookup always agree on the effective environment.
    """
    env: dict[str, str] = {}
    for env_key in ("engine_env", "kvcached_env"):
        for kv in inst.get(env_key) or []:
            if not isinstance(kv, str) or "=" not in kv:
                raise ValueError(
                    f"Invalid env entry (expected KEY=VALUE): {kv}")
            key, value = kv.split("=", 1)
            env[key] = value
    return env


def effective_instance_env(
        inst: Mapping[str, Any],
        *,
        global_env: Mapping[str, str] | None = None,
        inherited_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Merge inherited, global YAML, and instance env (last wins).

    Explicit empty values are preserved so callers can distinguish a reset
    from an absent setting.
    """
    env = dict(os.environ if inherited_env is None else inherited_env)
    if global_env:
        env.update(global_env)
    env.update(parse_instance_env(inst))
    return env


def extract_env_ipc_name(
        inst: Mapping[str, Any],
        *,
        global_env: Mapping[str, str] | None = None,
        inherited_env: Mapping[str, str] | None = None) -> str | None:
    """Return the effective ``KVCACHED_IPC_NAME`` for an instance, or ``None``."""
    env = effective_instance_env(inst,
                                 global_env=global_env,
                                 inherited_env=inherited_env)
    return env.get("KVCACHED_IPC_NAME") or None


def resolve_ipc_name(
        inst: Mapping[str, Any],
        *,
        global_env: Mapping[str, str] | None = None,
        inherited_env: Mapping[str, str] | None = None) -> str:
    """Resolve the kvcached ledger IPC name for a configured instance.

    Precedence: ``kvcached_control.ipc_name``, effective ``KVCACHED_IPC_NAME``
    from inherited environment / global ``kvcached`` / instance env, ``name``,
    then the model basename.
    """
    control = inst.get("kvcached_control")
    if control is not None:
        if not isinstance(control, Mapping):
            raise ValueError("'kvcached_control' must be a mapping")
        explicit = control.get("ipc_name")
        if explicit is not None:
            return _sanitize_ipc_name(str(explicit),
                                      field="kvcached_control.ipc_name")

    env_ipc = extract_env_ipc_name(inst,
                                   global_env=global_env,
                                   inherited_env=inherited_env)
    if env_ipc is not None:
        sanitized = _sanitize_segment(env_ipc)
        if sanitized != env_ipc:
            logger.warning("KVCACHED_IPC_NAME %r is registered by kvcached as %r",
                           env_ipc, sanitized)
        return sanitized

    if inst.get("name"):
        return _sanitize_ipc_name(str(inst["name"]), field="instance name")

    return _sanitize_ipc_name(str(inst["model"]).split("/")[-1],
                              field="instance name")


def check_unique_ipc_names(instances: Mapping[str, str]) -> None:
    """Reject two managed models that resolve to the same ledger IPC name."""
    owners: dict[str, str] = {}
    for model_name, ipc_name in instances.items():
        owner = owners.setdefault(ipc_name, model_name)
        if owner != model_name:
            raise ValueError(
                f"models {owner!r} and {model_name!r} share ledger name "
                f"{ipc_name!r}; set distinct 'kvcached_control.ipc_name' values"
            )


class KVControlClient:
    """Thin wrapper around ``kvcached.control`` with lazy import.

    Controller hosts without the compiled ``kvcached._C`` extension can still
    start; ``status()`` reports ``available: False`` instead of failing at
    import time.
    """

    def __init__(self) -> None:
        self._module: Any = None
        self._reason: str | None = None
        self._loaded = False
        self._lock = threading.Lock()

    def _control_module(self) -> Any:
        if self._loaded:
            return self._module
        with self._lock:
            if self._loaded:
                return self._module
            try:
                from kvcached import control as module
            except Exception as error:  # noqa: BLE001
                self._reason = f"{type(error).__name__}: {error}"
                logger.warning("kvcached control API unavailable: %s",
                               self._reason)
            else:
                self._module = module
            self._loaded = True
            return self._module

    @property
    def available(self) -> bool:
        return self._control_module() is not None

    def _unavailable(self, ipc_name: str, reason: str | None = None) -> dict[str, Any]:
        return {
            "instance": ipc_name,
            "available": False,
            "registered": False,
            "reason": reason or self._reason or "kvcached control API unavailable",
        }

    def status(self, ipc_name: str) -> dict[str, Any]:
        """Return a flat summary of one instance's ledger record."""
        module = self._control_module()
        if module is None:
            return self._unavailable(ipc_name)
        try:
            snapshot = module.get_instance_memory_limit(ipc_name)
        except Exception as error:  # noqa: BLE001
            return self._unavailable(ipc_name,
                                     f"{type(error).__name__}: {error}")

        states = list(snapshot.get("gpus") or [])
        instance = snapshot.get("instance", ipc_name)
        if not states:
            return {
                "instance": instance,
                "available": True,
                "registered": False,
                "status": snapshot.get("status", "unavailable"),
                "complete_membership": bool(snapshot.get("complete_membership")),
                "discovery_errors": snapshot.get("discovery_errors") or [],
            }

        def total(key: str) -> int:
            return sum(int(state.get(key) or 0) for state in states)

        first = states[0]
        return {
            "instance": instance,
            "available": True,
            "registered": True,
            "status": snapshot.get("status"),
            "converged": bool(snapshot.get("converged")),
            "complete_membership": bool(snapshot.get("complete_membership")),
            "gpus": len(states),
            "generation": first.get("generation"),
            "revision": first.get("revision"),
            "limit_revision": first.get("limit_revision"),
            "retention_revision": first.get("retention_revision"),
            "charged_bytes": total("charged_bytes"),
            "shortfall_bytes": total("shortfall_bytes"),
            "available_bytes": total("available_bytes"),
            "watermark_bytes": total("watermark_bytes"),
            "limit_bytes": first.get("limit_bytes"),
            "effective_limit_bytes": first.get("effective_limit_bytes"),
            "min_bytes": first.get("min_bytes"),
            "priority": first.get("priority"),
            "headroom_bytes": first.get("headroom_bytes"),
            "retention_tokens": first.get("retention_tokens"),
            "pool_capacity_bytes": total("pool_capacity_bytes"),
            "can_shrink": all(bool(state.get("can_shrink")) for state in states),
            "details": states,
        }
