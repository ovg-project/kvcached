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
    from kvcached.integration.vllm import mha_offload
    from kvcached.integration.vllm.mha_metrics import publish_idle_stats
    from kvcached.integration.vllm.model_runner_v2 import ExtensibleKVConfigPatch, KVLayoutV2Patch
    from kvcached.integration.vllm.patches import (
        VLLM_ALL_RANGE,
        CoreEngineProcManagerPatch,
        EngineCorePatch,
        GPUWorkerPatch,
        MPClientPatch,
    )

    if not enable_kvcached() or os.getenv("KVCACHED_AUTOPATCH", "").lower() in ("true", "1"):
        raise RuntimeError("Enable KVCached and disable the default autopatch for this connector")
    if Version(version("vllm")).public not in ("0.34.0", "0.35.0"):
        raise ValueError("This integration requires vLLM 0.34.0 or 0.35.0")
    manager = PatchManager("vllm")
    config_patch = ExtensibleKVConfigPatch()
    config_patch.compose_offload = mha_offload.compose_offload
    engine_core = EngineCorePatch()
    engine_core.offload_hooks = mha_offload
    engine_core.publish_idle_stats = publish_idle_stats
    # Preempting a request cannot return its backing until vLLM exposes
    # safe release. Leave priority reclamation out of this entry.
    selected = [
        config_patch,
        KVLayoutV2Patch(),
        engine_core,
        MPClientPatch(),
        CoreEngineProcManagerPatch(),
        GPUWorkerPatch(),
    ]
    manager.register_patches_with_versions([(entry, VLLM_ALL_RANGE) for entry in selected])
    results = manager.apply_all_patches()
    if len(results) != len(selected) or not all(results.values()):
        raise RuntimeError("Failed to install the MHA connector integration")

    # MultiConnector reconstructs stats by registered class name in the
    # logger process, even when the child was loaded from a module path.
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    KVConnectorFactory.register_connector(
        "MHAConnector", "kvcached.integration.vllm.mha_connector", "MHAConnector"
    )
