# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import resource
import shlex
import subprocess
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Mapping, Optional, Set, TypeVar

from kv_control import (
    check_unique_ipc_names,
    effective_instance_env,
    extract_env_ipc_name,
    parse_instance_env,
    resolve_ipc_name,
)
from kv_policy import KVInstanceTarget, KVPolicyConfig, parse_kv_target

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

T = TypeVar("T")

# The event loop only keeps weak references to tasks.
_detached_tasks: Set[asyncio.Task] = set()


async def run_to_completion(coro: Coroutine[Any, Any, T]) -> T:
    """Await ``coro``, but let it finish in the background if the caller is cancelled."""
    task = asyncio.ensure_future(coro)
    _detached_tasks.add(task)
    task.add_done_callback(_detached_tasks.discard)
    return await asyncio.shield(task)


def extract_models_mapping(
        raw_cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Build the model→endpoint mapping consumed by the router frontend.

    This mirrors the logic in controller.launch so that the frontend can run
    standalone given only the master YAML config file.
    """

    models_mapping: Dict[str, Dict[str, Any]] = {}

    for inst in raw_cfg.get("instances", []):
        model_name = inst["model"]
        engine_name = inst["engine"]

        # Defaults
        host: str = "localhost"
        port: Optional[int] = None

        raw_args = inst.get("engine_args", inst.get("args", []))

        # Normalize args to a flat list of strings
        if isinstance(raw_args, str):
            arg_list: List[str] = shlex.split(raw_args)
        else:
            arg_list: List[str] = []
            for item in raw_args:
                if isinstance(item, (list, tuple)):
                    arg_list.extend(map(str, item))
                else:
                    arg_list.extend(shlex.split(str(item)))

        # Detect --host / --port options
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--host")
        parser.add_argument("--port", type=int)
        parser.add_argument("--enable-weights-cpu-backup", action="store_true")

        known_args, _ = parser.parse_known_args(arg_list)

        if known_args.host:
            host = known_args.host
        if known_args.port is not None:
            port = known_args.port

        if port is None:
            logger.warning(
                "Could not determine port for model %s – skipping in router mapping",
                model_name,
            )
            continue

        models_mapping[model_name] = {
            "endpoint": {
                "host": host,
                "port": port,
                "engine": engine_name
            }
        }

        if engine_name.lower() in {"sgl", "sglang"}:
            models_mapping[model_name]["weights_cpu_backup"] = known_args.enable_weights_cpu_backup

    return models_mapping


def extract_global_kvcached_env(raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    """Extract upper-cased global ``kvcached`` env vars, skipping null values."""
    global_cfg = raw_cfg.get("kvcached") or {}
    if not isinstance(global_cfg, dict):
        return {}
    return {
        str(key).upper(): str(value)
        for key, value in global_cfg.items()
        if value is not None
    }


_LEDGER_DIR_ENV = "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"
_DEFAULT_LEDGER_DIR = "/dev/shm"


def resolve_kv_ledger_dir(
        raw_cfg: Dict[str, Any],
        *,
        managed_models: Optional[List[str]] = None) -> Optional[str]:
    """Return the single ledger directory required by managed workers.

    Returns ``None`` when no instance is managed by the controller. Raises
    ``ValueError`` if managed instances resolve to different directories, since
    the frontend can only inspect one ledger directory.
    """
    if managed_models is None:
        managed_models = list(extract_kv_instances(raw_cfg))
    managed = set(managed_models)
    if not managed:
        return None

    global_env = extract_global_kvcached_env(raw_cfg)
    dirs: Dict[str, str] = {}
    for inst in raw_cfg.get("instances", []):
        model = inst["model"]
        if model not in managed:
            continue
        env = effective_instance_env(inst, global_env=global_env)
        directory = env.get(_LEDGER_DIR_ENV) or _DEFAULT_LEDGER_DIR
        dirs.setdefault(directory, model)

    if len(dirs) > 1:
        details = ", ".join(
            f"{_LEDGER_DIR_ENV}={directory!r} ({model})"
            for directory, model in sorted(dirs.items()))
        raise ValueError(
            f"managed instances require multiple {_LEDGER_DIR_ENV} values: "
            f"{details}")
    return next(iter(dirs), None)


_POLICY_KEYS = ("enabled", "check_interval_seconds",
                "request_rate_window_seconds")


def extract_kv_policy(
    raw_cfg: Dict[str, Any]
) -> tuple[KVPolicyConfig, Dict[str, KVInstanceTarget]]:
    """Parse ``kvcached_policy`` and per-instance policy targets from YAML."""
    section = raw_cfg.get("kvcached_policy") or {}
    if not isinstance(section, dict):
        raise ValueError("'kvcached_policy' must be a mapping")
    unknown = sorted(set(section) - set(_POLICY_KEYS))
    if unknown:
        raise ValueError(
            f"unknown kvcached_policy keys: {', '.join(unknown)}; "
            f"allowed keys are {', '.join(_POLICY_KEYS)}")
    config = KVPolicyConfig(
        enabled=section.get("enabled", False),
        check_interval_seconds=section.get(
            "check_interval_seconds", KVPolicyConfig.check_interval_seconds),
        request_rate_window_seconds=section.get(
            "request_rate_window_seconds",
            KVPolicyConfig.request_rate_window_seconds),
    )
    if not config.enabled:
        return config, {}
    global_env = extract_global_kvcached_env(raw_cfg)
    targets: Dict[str, KVInstanceTarget] = {}
    for inst in raw_cfg.get("instances", []):
        target = parse_kv_target(inst, global_env=global_env)
        if target is not None:
            model = inst["model"]
            if model in targets:
                raise ValueError(
                    f"ambiguous model {model!r}: multiple instances define "
                    "'kvcached_control' targets")
            targets[model] = target
    check_unique_ipc_names({m: t.ipc_name for m, t in targets.items()})
    return config, targets


def extract_kv_instances(raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    """Map model name to its kvcached ledger IPC name for configured instances.

    Includes instances that define ``kvcached_control`` or have an effective
    ``KVCACHED_IPC_NAME`` in ``engine_env`` / ``kvcached_env`` / global
    ``kvcached``, rejects ambiguous duplicate ``model`` entries when any
    instance opts in, and rejects IPC name collisions.
    """
    global_env = extract_global_kvcached_env(raw_cfg)
    raw_instances = list(raw_cfg.get("instances", []))

    model_counts: Dict[str, int] = {}
    for inst in raw_instances:
        model = inst["model"]
        model_counts[model] = model_counts.get(model, 0) + 1

    instances: Dict[str, str] = {}
    for inst in raw_instances:
        env_ipc = extract_env_ipc_name(inst, global_env=global_env)
        if inst.get("kvcached_control") is not None or env_ipc is not None:
            model = inst["model"]
            if model_counts[model] > 1:
                raise ValueError(
                    f"ambiguous model {model!r}: multiple instances share "
                    "this model name")
            instances[model] = resolve_ipc_name(inst, global_env=global_env)
    check_unique_ipc_names(instances)
    resolve_kv_ledger_dir(raw_cfg, managed_models=list(instances))
    return instances


# Ensure this process has a sufficiently high file-descriptor limit.
def set_ulimit(target_soft_limit=1048576):
    try:
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft_nofile < target_soft_limit:
            new_soft = min(target_soft_limit, hard_nofile)
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard_nofile))
            logger.info("Raised RLIMIT_NOFILE from %s to %s", soft_nofile,
                        new_soft)
    except Exception as _e:
        logger.warning("Could not raise RLIMIT_NOFILE: %s", _e)


def ensure_tmux_session(session: str) -> bool:
    """Ensure a detached tmux session named *session* exists.

    If the session already exists, interactively ask the user whether to kill
    and restart it.  Returns *True* if the session is ready to use, *False* if
    the user chose to skip.
    """

    try:
        subprocess.run(
            ["tmux", "has-session", "-t", session],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Session exists – prompt user
        response = input(
            f"Tmux session '{session}' already exists. Kill it and restart? (y/N): "
        )
        if response.lower() == "y":
            logger.info("Killing existing tmux session: %s", session)
            subprocess.run(["tmux", "kill-session", "-t", session], check=True)
        else:
            logger.info("Skipping launch for session: %s", session)
            return False
    except subprocess.CalledProcessError:
        # Session does not exist – we'll create it below
        pass

    # Create new detached session with a decent window size
    subprocess.run(
        [
            "tmux",
            "new-session",
            "-d",
            "-s",
            session,
            "-x",
            "120",
            "-y",
            "30",
        ],
        check=True,
    )

    # Configure helpful defaults
    subprocess.run(
        ["tmux", "set-option", "-t", session, "history-limit", "999999"],
        check=True)
    subprocess.run(["tmux", "set-option", "-t", session, "mouse", "on"],
                   check=True)

    return True


def collect_env_mods(inst: Dict[str, Any],
                     *,
                     global_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Collect environment overrides from an *instance* configuration dict."""
    env = parse_instance_env(inst)

    if inst.get("kvcached_control") is not None:
        env["KVCACHED_IPC_NAME"] = resolve_ipc_name(
            inst, global_env=global_env)

    return env


def launch_in_tmux(
    session: str,
    window_name: str,
    cmd: List[str],
    env_mod: Mapping[str, Optional[str]],
    inst: Dict[str, Any],
) -> None:
    """Launch *cmd* inside its own tmux window with optional env overrides."""

    # Prepare environment exports (None unsets stale tmux-inherited vars)
    env_exports = "".join(
        f"unset {k}; " if v is None else f"export {k}={shlex.quote(str(v))}; "
        for k, v in env_mod.items()
    )

    cmd_str = shlex.join(cmd)

    # If virtualenv activation is requested, prepend the activation command
    if inst.get("using_venv") and inst.get("venv_path"):
        venv_activate = Path(
            inst["venv_path"]).expanduser().resolve() / "bin" / "activate"
        activate_cmd = f"source {shlex.quote(str(venv_activate))}; "
    else:
        activate_cmd = ""

    # Bump the per-process file-descriptor limit inside the tmux pane.  We
    # regularly hit the default soft limit (1024) when the router handles
    # many concurrent streaming connections.
    ulimit_cmd = "ulimit -n 1048576; "

    full_cmd = f"{ulimit_cmd}{activate_cmd}{env_exports}{cmd_str}"

    logger.debug("Command for %s: %s", window_name, full_cmd)

    # Create new window in the session
    subprocess.run(
        [
            "tmux",
            "new-window",
            "-t",
            session,
            "-n",
            window_name,
            "bash",
            "-c",
            f"echo 'Starting {window_name}...'; {full_cmd}; echo 'Press Enter to close...'; read",
        ],
        check=True,
    )

    # Remove the default window (index 0) if it still exists to keep the session tidy
    try:
        subprocess.run(["tmux", "kill-window", "-t", f"{session}:0"],
                       check=True)
    except subprocess.CalledProcessError:
        pass
