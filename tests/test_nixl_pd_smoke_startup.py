# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""What tools/run_vllm_nixl_pd_smoke.sh records for a server that did not start."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/run_vllm_nixl_pd_smoke.sh"
WAIT = ("[kvcached][WARNING][2026-12-24 09:36:41][kv_cache_manager.py:722] Waiting for physical "
        "KV capacity to reserve null block: reason=no_effective_capacity, elapsed=10.0s\n")
RESERVED = ("[kvcached][INFO][2026-12-24 09:36:55][kv_cache_manager.py:771] Reserved null block "
            "after waiting for physical KV capacity: elapsed=14.0s, loops=1300\n")
MAP_ERROR = "RuntimeError: state_inconsistency: KV map failed: injected fault"
MAP_FAILURE = f"(EngineCore pid=71) ERROR 12-24 09:36:52 [core.py:1100] {MAP_ERROR}\n"
ZERO_PAGE = "RuntimeError: capacity_exhausted: no headroom for KV zero page\n"
EXITED = "server process exited before becoming ready"


@pytest.mark.parametrize(("log", "alive", "reason", "waited"), [
    (WAIT + MAP_FAILURE, False, f"{EXITED}: {MAP_ERROR}", True),
    (WAIT, False, EXITED, True),
    (WAIT, True, "Timed out waiting for server; log: {log}", True),
    (WAIT + RESERVED, False, EXITED, False),
    (ZERO_PAGE, False, "server: kvcached found no GPU memory it may use for its KV cache "
                       "(capacity_exhausted); free memory on the GPU and rerun", False),
])
def test_startup_failure_reason(tmp_path, log, alive, reason, waited):
    """A capacity wait is context: the reason stays the exit or the timeout,
    with the error that followed the wait when there is one."""
    server_log = tmp_path / "server.log"
    server_log.write_text(log)
    # No server answers; one that is still up is timed out at once.
    shell = f"""
        source "{SCRIPT}"
        curl() {{ return 1; }}
        dump_runtime_state() {{ :; }}
        stop_servers() {{ :; }}
        REQUEST_TIMEOUT=-1
        wait_for_server 1 server "{server_log}" {"$$" if alive else 2147483646}
    """
    env = {**os.environ, "LOG_DIR": str(tmp_path),
           "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    assert subprocess.run(["bash", "-c", shell], env=env, capture_output=True).returncode == 1
    record = json.loads((tmp_path / "summary.jsonl").read_text())
    assert record["reason"] == reason.format(log=server_log)
    assert ("waiting for GPU memory" in record["context"]) is waited
