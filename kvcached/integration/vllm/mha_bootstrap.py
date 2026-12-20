# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Explicit prototype startup. Never auto-imported by the normal integration."""

import os
from importlib.metadata import version

from packaging.version import Version
from wrapt.importer import when_imported


@when_imported("vllm")
def install(module):
    from kvcached.integration.patch_base import PatchManager, enable_kvcached
    from kvcached.integration.vllm.model_runner_v2 import ExtensibleKVConfigPatch, KVLayoutV2Patch
    from kvcached.integration.vllm.patches import (
        VLLM_ALL_RANGE,
        CoreEngineProcManagerPatch,
        EngineCorePatch,
        GPUWorkerPatch,
        MPClientPatch,
        SchedulerDemandPatch,
    )

    if not enable_kvcached() or os.getenv("KVCACHED_AUTOPATCH", "").lower() in ("true", "1"):
        raise RuntimeError("Enable KVCached and disable the default autopatch for this connector")
    if Version(version("vllm")).public not in ("0.34.0", "0.35.0"):
        raise ValueError("This integration requires vLLM 0.34.0 or 0.35.0")
    manager = PatchManager("vllm")
    selected = [
        ExtensibleKVConfigPatch(),
        KVLayoutV2Patch(),
        EngineCorePatch(),
        MPClientPatch(),
        CoreEngineProcManagerPatch(),
        GPUWorkerPatch(),
        SchedulerDemandPatch(),
    ]
    manager.register_patches_with_versions([(entry, VLLM_ALL_RANGE) for entry in selected])
    results = manager.apply_all_patches()
    if len(results) != len(selected) or not all(results.values()):
        raise RuntimeError("Failed to install the MHA connector integration")
