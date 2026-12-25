# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from utils import (
    collect_env_mods,
    ensure_tmux_session,
    extract_global_kvcached_env,
    extract_kv_instances,
    extract_kv_policy,
    launch_in_tmux,
)

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

# Tmux session name prefix for kvcached sessions
TMUX_SESSION_PREFIX = "kvcached-"
_LEDGER_ENV_KEYS = ("KVCACHED_IPC_NAME", "KVCACHED_PHYSICAL_GROWTH_LOCK_DIR")


def _launcher_ledger_env() -> Dict[str, Optional[str]]:
    """Snapshot launcher ledger env vars (None means unset in tmux pane)."""
    return {key: os.environ.get(key) for key in _LEDGER_ENV_KEYS}


def _list_kvcached_sessions() -> List[str]:
    """List all running kvcached tmux sessions."""
    try:
        result = subprocess.run(
            ["tmux", "list-sessions", "-F", "#{session_name}"],
            capture_output=True,
            text=True,
            check=True
        )
        sessions = [s for s in result.stdout.strip().split('\n') if s.startswith(TMUX_SESSION_PREFIX)]
        return sessions
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def _kill_all_kvcached_sessions() -> None:
    """Kill all running kvcached tmux sessions."""
    sessions = _list_kvcached_sessions()
    if not sessions:
        logger.info("No kvcached tmux sessions found.")
        return

    for session in sessions:
        logger.info("Killing tmux session: %s", session)
        try:
            subprocess.run(["tmux", "kill-session", "-t", session], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error("Failed to kill session %s: %s", session, e)


def _parse_cfg(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse and validate the YAML configuration.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Raw YAML dict.

    Returns
    -------
    List[Dict[str, Any]]
        A list of instances_config.
    """
    if "instances" not in cfg or not isinstance(cfg["instances"], list):
        raise ValueError(
            "Configuration must contain a top-level 'instances' list.")

    parsed: List[Dict[str, Any]] = []
    for inst in cfg["instances"]:
        if not isinstance(inst, dict):
            raise ValueError(
                "Each element of 'instances' must be a mapping (dictionary).")

        # Required keys
        missing = {"model", "engine"} - set(inst)
        if missing:
            raise ValueError(
                f"Instance is missing required keys: {', '.join(missing)} - {inst}"
            )

        raw_args = inst.get("engine_args", inst.get("args", []))

        # Parse args: allow each list element to contain spaces which should be split
        if isinstance(raw_args, list):
            args_list: List[str] = []
            for item in raw_args:
                if isinstance(item, (list, tuple)):
                    args_list.extend(map(str, item))
                else:
                    # Use shlex.split to respect quoting
                    args_list.extend(shlex.split(str(item)))
        else:
            # Single string provided
            args_list = shlex.split(str(raw_args))

        inst_cfg: Dict[str, Any] = {
            "name": inst.get("name", inst['model'].split('/')[-1]),
            "model": inst["model"],
            "engine": inst["engine"].lower(),
            "args": args_list,
            "engine_env": inst.get("engine_env", []),
            "kvcached_env": inst.get("kvcached_env", []),
            "using_venv": bool(inst.get("using_venv", False)),
            "venv_path": inst.get("venv_path"),
            "kvcached_control": inst.get("kvcached_control"),
        }

        # Validate env lists
        for _field in ("engine_env", "kvcached_env"):
            if not isinstance(inst_cfg[_field], list):
                raise ValueError(
                    f"'{_field}' must be a list of KEY=VALUE strings")

        # Validate venv settings
        if inst_cfg["using_venv"]:
            if not inst_cfg["venv_path"]:
                raise ValueError(
                    "'venv_path' must be provided when 'using_venv' is true")
            inst_cfg["venv_path"] = Path(
                inst_cfg["venv_path"]).expanduser().resolve()

        parsed.append(inst_cfg)

    extract_kv_instances(cfg)
    extract_kv_policy(cfg)
    return parsed


def _build_command(inst: Dict[str, Any]) -> List[str]:
    engine = inst["engine"]

    # Determine which virtualenv to use
    if inst.get("using_venv") and inst.get("venv_path"):
        venv_dir = Path(inst["venv_path"]).expanduser().resolve()

    def _vbin(program: str) -> Path:
        return venv_dir / "bin" / program

    if engine == "vllm":
        python_exec = _vbin("python")
        # Always launch via module to avoid relying on the 'vllm' CLI entrypoint script
        cmd = [
            str(python_exec),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            inst["model"],
        ] + inst["args"]
    elif engine in {"sgl", "sglang"}:
        python_exec = "python"  # Use system Python or venv-activated Python from PATH per user preference

        # Pass through all args from YAML config
        sgl_args = inst["args"]

        cmd = [
            str(python_exec),
            "-m",
            "sglang.launch_server",
            "--model-path",
            inst["model"],
        ] + sgl_args
    else:
        raise ValueError(f"Unsupported engine: {engine}")

    return cmd


def _launch_instances(instances_cfg: List[Dict[str, Any]],
                      global_env: Dict[str, str],
                      launch_delay: int = 0) -> List[Dict[str, Any]]:
    """Launch each configured model instance in its own dedicated tmux session."""
    launched: List[Dict[str, Any]] = []

    for idx, inst in enumerate(instances_cfg):
        session_name = f"{TMUX_SESSION_PREFIX}{inst['name']}"

        # Ensure tmux session exists (detached)
        if not ensure_tmux_session(session_name):
            logger.info("Skipping launch for %s", inst["name"])
            continue

        cmd = _build_command(inst)
        env_mod: Dict[str, Optional[str]] = {
            **_launcher_ledger_env(),
            **global_env,
            **collect_env_mods(inst, global_env=global_env),
        }
        try:
            launch_in_tmux(session_name, inst["name"], cmd, env_mod, inst)
            logger.info(
                "Launched %s in tmux session '%s'. tmux attach -t %s to attach",
                inst["name"], session_name, session_name)
            launched.append(inst)

            # Add delay between launches if specified and not the last instance
            if launch_delay > 0 and idx < len(instances_cfg) - 1:
                logger.info(
                    "Waiting %d seconds before launching next instance...",
                    launch_delay)
                time.sleep(launch_delay)

        except subprocess.CalledProcessError as e:
            logger.error("Failed to launch %s: %s", inst["name"], e)

    return launched


def _maybe_launch_router(router_cfg: Dict[str, Any],
                         config_path: Path) -> None:
    """Conditionally launch the router/frontend if enabled in the config."""
    if not router_cfg.get("enable_router", False):
        logger.info("Router launch disabled via configuration.")
        return

    frontend_session = f"{TMUX_SESSION_PREFIX}frontend"
    if not ensure_tmux_session(frontend_session):
        return

    frontend_port = router_cfg.get("router_port", 8080)

    frontend_cmd = [
        "python",
        "-u",
        str(Path(__file__).parent / "frontend.py"),
        "--config_path",
        str(config_path),
        "--port",
        str(frontend_port),
    ]

    try:
        launch_in_tmux(frontend_session, "frontend", frontend_cmd,
                       _launcher_ledger_env(), {})
        logger.info(
            "Launched frontend in tmux session '%s' (port %s). tmux attach -t %s  to attach",
            frontend_session, frontend_port, frontend_session)
    except subprocess.CalledProcessError as e:
        logger.error("Failed to launch frontend: %s", e)


def main() -> None:
    """Entry point for the KVCached controller CLI."""
    parser = argparse.ArgumentParser(
        description="KVCached controller launcher")
    parser.add_argument("--config",
                        type=Path,
                        default="example-config.yaml",
                        help="Path to YAML config file")
    session_group = parser.add_mutually_exclusive_group()
    session_group.add_argument("--kill-all",
                               action="store_true",
                               help="Kill all existing kvcached tmux sessions and exit")
    session_group.add_argument("--list-sessions",
                               action="store_true",
                               help="List all running kvcached tmux sessions and exit")
    args = parser.parse_args()

    cfg_path = args.config.expanduser().resolve()
    if not cfg_path.is_file():
        logger.error("Config file not found: %s", cfg_path)
        sys.exit(1)

    with cfg_path.open("r") as f:
        raw_cfg = yaml.safe_load(f)

    # Extract global env and router configuration
    global_kvcached_env = extract_global_kvcached_env(raw_cfg)
    router_cfg: Dict[str, Any] = raw_cfg.get("router", {}) or {}

    try:
        instances_cfg = _parse_cfg(raw_cfg)
    except Exception as e:
        logger.error("Invalid configuration: %s", e)
        sys.exit(1)

    # Handle special command flags
    if args.kill_all:
        _kill_all_kvcached_sessions()
        return

    if args.list_sessions:
        sessions = _list_kvcached_sessions()
        if sessions:
            logger.info("Running kvcached tmux sessions: %s", ", ".join(sessions))
        else:
            logger.info("No kvcached tmux sessions found.")
        return

    # Extract launch delay from top-level configuration
    launch_delay = raw_cfg.get("launch_delay_seconds", 0)

    _launch_instances(instances_cfg, global_kvcached_env, launch_delay)
    _maybe_launch_router(router_cfg, cfg_path)


if __name__ == "__main__":
    main()
