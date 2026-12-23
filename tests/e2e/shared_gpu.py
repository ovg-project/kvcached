# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Place the second TP pair in reverse order so both PP links cross GPUs."""

import runpy
import sys
from unittest.mock import patch

PLACEMENT = (0, 1, 1, 0)


def main() -> None:
    import torch

    if torch.cuda.device_count() != 2 or torch.cuda.nccl.version()[:2] < (2, 30):
        raise RuntimeError("Shared TP2 × PP2 requires two visible GPUs and NCCL >= 2.30")

    # Only change the test launcher's device placement. Keep rank IDs, group
    # creation, memory accounting, and the number of visible devices intact.
    sys.argv.pop(0)
    if sys.argv[0] == "vllm":
        from vllm.engine.arg_utils import EngineArgs
        from vllm.entrypoints.cli.main import main as serve
        from vllm.platforms import current_platform

        devices = [current_platform.visible_device_id_to_physical_device_id(i) for i in PLACEMENT]
        with patch.object(EngineArgs, "_resolve_device_ids", return_value=devices):
            serve()
    else:
        from sglang.srt.entrypoints import engine

        choose = engine.maybe_reindex_device_id
        with patch.object(engine, "maybe_reindex_device_id", lambda i: choose(PLACEMENT[i])):
            runpy.run_module("sglang.launch_server", run_name="__main__")


if __name__ == "__main__":
    main()
