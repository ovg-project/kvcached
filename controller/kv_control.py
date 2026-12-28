# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""KVCached ledger client and instance-name helpers for controller."""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from kvcached.utils import _sanitize_segment, get_kvcached_logger

logger = get_kvcached_logger()

_SIZE_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}
_SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([A-Z]*)$")
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
KV_ACTION_KEYS = (
    "max",
    "min",
    "priority",
    "headroom",
    "allow_running_reclaim",
    "prefix_cache_retention",
)


def parse_size_bytes(value: Any, *, field: str = "size") -> int:
    """Parse a non-negative byte count from an int or string like ``"8G"``."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a byte count, not a boolean")
    if isinstance(value, int):
        if not 0 <= value <= _UINT64_MAX:
            raise ValueError(f"{field} must be a uint64 byte count")
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an integer or a size string like '8G'")
    # Bound work on the frontend event loop before decimal conversion.
    if len(value) > 128:
        raise ValueError(f"{field} size string exceeds 128 characters")
    match = _SIZE_RE.match(value.strip().upper())
    if match is None or match.group(2) not in _SIZE_UNITS:
        raise ValueError(f"{field} is not a valid size: {value!r}")
    size = int(Decimal(match.group(1)) * _SIZE_UNITS[match.group(2)])
    if not 0 <= size <= _UINT64_MAX:
        raise ValueError(f"{field} must be a uint64 byte count")
    return size


def _parse_int64(value: Any, *, field: str, minimum: int = _INT64_MIN) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if not minimum <= value <= _INT64_MAX:
        raise ValueError(f"{field} must be between {minimum} and {_INT64_MAX}")
    return value


def parse_kv_action(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a ``POST /kv/action/{model_name}`` body."""
    unknown = sorted(set(payload) - set(KV_ACTION_KEYS))
    if unknown:
        raise ValueError(
            f"unknown control keys: {', '.join(unknown)}; "
            f"allowed keys are {', '.join(KV_ACTION_KEYS)}")

    parsed: dict[str, Any] = {}
    for src, dst in (("max", "limit_bytes"), ("min", "min_bytes"),
                     ("headroom", "headroom_bytes")):
        if payload.get(src) is not None:
            parsed[dst] = parse_size_bytes(payload[src], field=src)

    if payload.get("priority") is not None:
        parsed["priority"] = _parse_int64(payload["priority"], field="priority")

    if payload.get("allow_running_reclaim") is not None:
        val = payload["allow_running_reclaim"]
        if not isinstance(val, bool):
            raise ValueError("allow_running_reclaim must be a boolean")
        parsed["allow_running_reclaim"] = val

    if payload.get("prefix_cache_retention") is not None:
        parsed["prefix_cache_retention"] = _parse_int64(
            payload["prefix_cache_retention"],
            field="prefix_cache_retention",
            minimum=-1)

    if not parsed:
        raise ValueError(
            f"nothing to update; pass at least one of {', '.join(KV_ACTION_KEYS)}")

    return parsed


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
        self._publish_locks: dict[str, threading.Lock] = {}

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

    def apply(
        self,
        ipc_name: str,
        *,
        revision: int | Mapping[str, int] | None = None,
        generations: Mapping[str, int] | None = None,
        allow_idempotent: bool = True,
        **fields: Any,
    ) -> dict[str, Any]:
        """Keep the two ledger calls in one update ordered per instance."""
        with self._lock:
            lock = self._publish_locks.setdefault(ipc_name, threading.Lock())
        with lock:
            return self._apply_locked(
                ipc_name,
                fields,
                revision=revision,
                generations=generations,
                allow_idempotent=allow_idempotent,
            )

    def _apply_locked(
        self,
        ipc_name: str,
        fields: dict[str, Any],
        *,
        revision: int | Mapping[str, int] | None = None,
        generations: Mapping[str, int] | None = None,
        allow_idempotent: bool = True,
    ) -> dict[str, Any]:
        module = self._control_module()
        if module is None:
            return self._unavailable(ipc_name)

        retention_tokens = fields.pop("prefix_cache_retention", None)
        control_fields = {k: v for k, v in fields.items() if v is not None}
        if not control_fields and retention_tokens is None:
            raise ValueError("apply() requires at least one control field")

        cas_kwargs: dict[str, Any] = {}
        if revision is not None:
            cas_kwargs["revision"] = revision
        if generations is not None:
            cas_kwargs["generations"] = generations

        cas_conflict_statuses = {"stale", "conflict", "instance_changed"}
        if not allow_idempotent:
            cas_conflict_statuses.add("idempotent")
        ok_gpu_statuses = ("accepted", "idempotent") if allow_idempotent else ("accepted",)

        result: dict[str, Any] = {"instance": ipc_name, "available": True}
        outcomes: list[bool] = []
        statuses: list[str] = []
        observed_revs: dict[str, int] | None = (
            {gpu: rev - 1 for gpu, rev in revision.items()}
            if isinstance(revision, Mapping) else None
        )
        ret_revision: int | None = (
            max(revision.values()) if isinstance(revision, Mapping) and revision
            else revision if isinstance(revision, int) else None
        )

        if control_fields:
            try:
                ctrl_res = module.set_instance_controls(
                    instance_name=ipc_name, **cas_kwargs, **control_fields)
            except (ValueError, TypeError):
                raise
            except Exception as error:  # noqa: BLE001
                return self._unavailable(ipc_name,
                                         f"{type(error).__name__}: {error}")
            result["controls"] = ctrl_res
            ctrl_status = str(ctrl_res.get("status", "rejected"))
            ctrl_gpu_statuses = {
                str(g.get("status")) for g in (ctrl_res.get("gpus") or ())
            }
            if ctrl_status == "unavailable" or (
                revision is not None and (ctrl_gpu_statuses & cas_conflict_statuses)
            ):
                result["accepted"] = False
                result["status"] = (
                    "unavailable" if ctrl_status == "unavailable" else
                    "partial" if "accepted" in ctrl_gpu_statuses else
                    "conflict"
                )
                return result
            outcomes.append(bool(ctrl_res.get("accepted")))
            statuses.append(ctrl_status)
            if observed_revs is not None:
                for g in ctrl_res.get("gpus") or ():
                    if (g.get("status") in ok_gpu_statuses
                            and g.get("gpu") and g.get("revision") is not None):
                        observed_revs[g["gpu"]] = int(g["revision"])
                if observed_revs and (
                    ctrl_res.get("accepted") or ctrl_status == "partial"
                ):
                    ret_revision = max(observed_revs.values()) + 1
            elif ret_revision is not None and (
                ctrl_res.get("accepted") or ctrl_status == "partial"
            ):
                ret_revision += 1

        if retention_tokens is not None:
            ret_cas: dict[str, Any] = {}
            if ret_revision is not None:
                ret_cas["revision"] = ret_revision
            if generations is not None:
                ret_cas["generations"] = generations
            if observed_revs is not None:
                ret_cas["expected_revisions"] = observed_revs
            try:
                ret_res = module.set_prefix_cache_retention_limit(
                    retention_tokens, instance_name=ipc_name, **ret_cas)
            except Exception as error:
                if not result.get("controls"):
                    if isinstance(error, (ValueError, TypeError)):
                        raise
                    return self._unavailable(ipc_name,
                                             f"{type(error).__name__}: {error}")
                ret_res = {
                    "status": "error",
                    "accepted": False,
                    "error": f"{type(error).__name__}: {error}",
                }
            result["prefix_cache_retention"] = ret_res
            ret_gpu_statuses = {
                str(g.get("status")) for g in (ret_res.get("gpus") or ())
            }
            ret_accepted = bool(ret_res.get("accepted")) and not (
                not allow_idempotent and "idempotent" in ret_gpu_statuses
            )
            ret_status = (
                "conflict" if (not allow_idempotent and "idempotent" in ret_gpu_statuses)
                else str(ret_res.get("status", "rejected"))
            )
            outcomes.append(ret_accepted)
            statuses.append(ret_status)

        accepted = all(outcomes)
        result["accepted"] = accepted
        result["status"] = (
            "accepted" if accepted else
            "partial" if (any(outcomes) or "partial" in statuses) else
            statuses[0]
        )
        return result
