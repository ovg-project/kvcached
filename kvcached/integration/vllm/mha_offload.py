# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""CPU copy fencing for the explicit, single-GPU MHA bootstrap only."""

from copy import copy
from typing import Any

from packaging.version import Version

from kvcached.integration.vllm import offload_pins
from kvcached.utils import KVCachedConfigError

_MHA_MODULE = "kvcached.integration.vllm.mha_connector"
_BACKING_VERSIONS = ("0.34.0", "0.35.0", "0.36.0")


def supports_backing_version(version: str | None) -> bool:
    # The experimental entry also needs the RFC worker and scheduler hooks.
    return version is not None and Version(version).public in _BACKING_VERSIONS


def compose_offload(config: Any, finalize: Any) -> Any:
    """Keep explicit MHA backing when vLLM resolves --kv-offloading-size."""
    transfer = config.kv_transfer_config
    if config.cache_config.kv_offloading_size is None:
        return finalize(config)
    if (getattr(transfer, "kv_connector", None) != "MHAConnector"
            or transfer.kv_connector_module_path not in (None, _MHA_MODULE)
            or transfer.kv_role != "kv_both" or transfer.kv_connector_extra_config):
        raise KVCachedConfigError("Set --kv-offloading-size with the plain MHAConnector (kv_both)")

    # Let vLLM choose the backend and convert GiB into bytes. Its initializer
    # otherwise overwrites the existing connector in place.
    native = copy(config)
    native.kv_transfer_config = None
    result = finalize(native)
    offload = native.kv_transfer_config
    if offload is None or offload.kv_connector != "OffloadingConnector":
        raise KVCachedConfigError("MHA backing requires native CPU offloading with VLLM_USE_SIMPLE_KV_OFFLOAD=0")
    multi = copy(transfer)
    multi.kv_connector = "MultiConnector"
    multi.kv_connector_module_path = None
    multi.kv_connector_extra_config = {"connectors": [
        {"kv_connector": "MHAConnector", "kv_role": "kv_both"},
        {"kv_connector": offload.kv_connector, "kv_role": offload.kv_role,
         "kv_connector_extra_config": offload.kv_connector_extra_config},
    ]}
    config.kv_transfer_config = multi
    return result


def check_offloading_config(config: Any, version: str | None) -> None:
    transfer = config.kv_transfer_config
    name = getattr(transfer, "kv_connector", None)
    module = getattr(transfer, "kv_connector_module_path", None)
    if name == "MHAConnector" and module in (None, _MHA_MODULE):
        return

    # Keep the native connector's config and job protocol intact. Only the
    # backing child may provide a memory pool; no arbitrary transfer peers.
    p = config.parallel_config
    if (name != "MultiConnector" or module is not None
            or not version or not supports_backing_version(version)
            or p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1):
        raise KVCachedConfigError("Expected MHAConnector alone or with native CPU offload on TP1/PP1")
    children = transfer.kv_connector_extra_config.get("connectors", [])
    if (not isinstance(children, list) or len(children) != 2
            or not all(isinstance(child, dict) for child in children)
            or [c.get("kv_connector") for c in children] != ["MHAConnector", "OffloadingConnector"]
            or children[0].get("kv_connector_module_path") not in (None, _MHA_MODULE)
            or children[1].get("kv_connector_module_path") is not None):
        raise KVCachedConfigError("Expected MHAConnector followed by the native OffloadingConnector")
    extra = children[1].get("kv_connector_extra_config", {})
    if extra.get("spec_name", "CPUOffloadingSpec") != "CPUOffloadingSpec" or extra.get("spec_module_path"):
        raise KVCachedConfigError("Only the native CPUOffloadingSpec is supported")

    # Apply the ordinary runner, executor and topology checks to the actual
    # transfer child without modifying the config used by scheduler or workers.
    child = copy(config)
    child.kv_transfer_config = copy(transfer)
    child.kv_transfer_config.kv_connector = "OffloadingConnector"
    child.kv_transfer_config.kv_connector_extra_config = extra
    offload_pins.check_offloading_config(child, version)


def install_offload_copy_pins(engine_core: Any, manager: Any) -> bool:
    from kvcached.integration.vllm.mha_connector import MHAConnector

    connector = engine_core.scheduler.connector
    native = getattr(engine_core.scheduler, "kv_cache_manager", None)
    if engine_core.vllm_config.kv_transfer_config.kv_connector == "MHAConnector":
        if type(connector) is not MHAConnector or not connector.has_backing(native, manager):
            raise KVCachedConfigError("Expected a bound MHA backing provider on the native scheduler")
        return False

    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    if type(connector) is not MultiConnector:
        raise KVCachedConfigError("Expected the native MultiConnector")
    children = connector.sub_connectors
    if [type(c) for c in children] != [MHAConnector, OffloadingConnector]:
        raise KVCachedConfigError("Cannot identify the CPU offloading child")
    if not children[0].has_backing(native, manager):
        raise KVCachedConfigError("Expected a bound MHA backing provider on the native scheduler")
    # MultiConnector unwraps its metadata separately for each child.
    return offload_pins._pin_connector(engine_core, manager, children[1])
