# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Read-only kvcached ledger client and instance-name helpers for controller."""

from __future__ import annotations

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


def resolve_ipc_name(inst: Mapping[str, Any]) -> str:
    """Resolve the kvcached ledger IPC name for a configured instance.

    Precedence: ``kvcached_control.ipc_name``, ``KVCACHED_IPC_NAME`` in
    ``kvcached_env``, ``name``, then the model basename.
    """
    control = inst.get("kvcached_control")
    if control is not None:
        if not isinstance(control, Mapping):
            raise ValueError("'kvcached_control' must be a mapping")
        explicit = control.get("ipc_name")
        if explicit is not None:
            return _sanitize_ipc_name(str(explicit),
                                      field="kvcached_control.ipc_name")

    for entry in inst.get("kvcached_env") or []:
        key, sep, value = str(entry).partition("=")
        if sep and key.strip() == "KVCACHED_IPC_NAME" and value.strip():
            return _sanitize_ipc_name(value.strip(),
                                      field="KVCACHED_IPC_NAME")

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

    def _control_module(self) -> Any:
        if not self._loaded:
            self._loaded = True
            try:
                from kvcached import control as module
            except Exception as error:  # noqa: BLE001
                self._reason = f"{type(error).__name__}: {error}"
                logger.warning("kvcached control API unavailable: %s",
                               self._reason)
                return None
            self._module = module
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
