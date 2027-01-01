# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
vLLM-specific patches using unified patch infrastructure.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
import sys
import threading
import time
import types
from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from copy import copy
from functools import wraps
from itertools import chain
from queue import Queue
from typing import TYPE_CHECKING, Any, Collection, Iterable, Mapping, Optional, Sequence

from kvcached import prefix_cache_retention
from kvcached.control import get_prefix_cache_retention_limit
from kvcached.cross_page import block_pages
from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.version_utils import (
    VersionAwarePatch,
    VersionManager,
    VersionRange,
    version_range,
)
from kvcached.prefix_cache_retention import (
    _apply_prefix_cache_retention_update,
    _read_prefix_cache_retention_update,
)
from kvcached.utils import (
    PAGE_SIZE,
    KVCachedConfigError,
    KVCachePoolExhausted,
    get_kvcached_logger,
    normalize_gpu_device,
    replica_ipc_name as _replica_name,
)

if TYPE_CHECKING:
    # These types are imported from vLLM at runtime via getattr()
    # Import them here for type checking only
    try:
        from vllm.v1.core.block_pool import KVCacheBlock  # type: ignore[import-untyped]
        from vllm.v1.core.block_pool import KVCacheEvent  # type: ignore[import-untyped]
        from vllm.v1.core.scheduler import Request  # type: ignore[import-untyped]
    except ImportError:
        # Fallback if vLLM is not available during type checking
        KVCacheBlock = Any  # type: ignore[misc,assignment]
        KVCacheEvent = Any  # type: ignore[misc,assignment]
        Request = Any  # type: ignore[misc,assignment]


logger = get_kvcached_logger()


def _worker_physical_release_barrier(worker: Any) -> bool:
    """Finish earlier worker RPCs and their CUDA work before retiring pages."""
    import torch

    device = getattr(worker, "device", None)
    if device is None:
        device = getattr(worker, "local_rank", None)
    if device is None:
        raise RuntimeError("Cannot determine the vLLM worker CUDA device")

    with torch.cuda.device(device):
        torch.cuda.synchronize()
    return True


def _batch_queue_size(batch_queue: Any) -> int:
    if batch_queue is None:
        return 0
    # Older PP schedulers use Queue; newer schedulers use deque.
    # Only the engine thread adds/removes batches on either path.
    if isinstance(batch_queue, Queue):
        return batch_queue.qsize()
    return len(batch_queue)


def _release_retired_pages_if_idle(engine_core: Any, manager: Any) -> None:
    """Drain retired pages when no later batch step will do it."""
    if not getattr(manager, "defer_physical_release", False):
        return
    batch_queue = getattr(engine_core, "batch_queue", None)
    if batch_queue is not None and _batch_queue_size(batch_queue) == 0:
        marker = manager.capture_physical_release_marker()
        manager.release_retired_pages_through(marker)


_EMPTY_CACHE_RECLAIM_MIN_PEAK_TOKENS = 256
_EMPTY_CACHE_RECLAIM_COOLDOWN_S = 1.0


def _get_vllm_kv_cache_manager(engine_core: Any) -> Any:
    scheduler = getattr(engine_core, "scheduler", None)
    vllm_manager = getattr(scheduler, "kv_cache_manager", None)
    block_pool = getattr(vllm_manager, "block_pool", None)
    return getattr(block_pool, "kv_cache_manager", None)


def _invalidate_manager_physical_capacity(manager: Any) -> None:
    growth = getattr(manager, "_worker_growth", None)
    if growth is not None:
        growth.missed_at = None
    control = getattr(manager, "_runtime_control", None)
    if control is not None and hasattr(control, "current"):
        control.current = ()
    invalidate = getattr(manager, "invalidate_physical_capacity", None)
    if callable(invalidate):
        invalidate()


def _can_grow_physically(manager: Any) -> bool:
    if bool(getattr(manager, "in_shrink", False)):
        return False
    page_allocator = getattr(manager, "page_allocator", None)
    get_free = getattr(page_allocator, "get_num_free_pages", None)
    if callable(get_free) and int(get_free()) <= 0:
        return False
    return True


def _reclaim_worker_cache_if_needed(engine_core: Any) -> None:
    """Return unused worker PyTorch allocator cache after a KV capacity miss.

    PyTorch frees cached segments only when one of its own allocations fails,
    whereas kvcached maps KV pages directly through driver VMM calls. After a
    prefill burst, unused segments held in the workers' PyTorch allocator can
    starve or deadlock KV page growth on the same engine.
    """
    if not enable_kvcached():
        return
    if getattr(engine_core, "deferred_step", None) is not None:
        return
    scheduler = getattr(engine_core, "scheduler", None)
    vllm_manager = getattr(scheduler, "kv_cache_manager", None)
    if vllm_manager is None or not getattr(vllm_manager, "_kvcached_reclaim_pending", False):
        return
    primary = _get_vllm_kv_cache_manager(engine_core)
    if primary is None or not _can_grow_physically(primary):
        vllm_manager._kvcached_reclaim_pending = False
        return
    scheduled_tokens = int(getattr(vllm_manager, "_kvcached_last_scheduled_tokens", 0) or 0)
    in_flight = bool(getattr(scheduler, "running", None)) or (
        _batch_queue_size(getattr(engine_core, "batch_queue", None)) > 0
    )
    now = time.monotonic()
    if (scheduled_tokens > 0 or in_flight) and now < getattr(
        engine_core, "_kvcached_next_empty_cache_ts", 0.0
    ):
        vllm_manager._kvcached_reclaim_pending = False
        return
    vllm_manager._kvcached_reclaim_pending = False
    executor = getattr(engine_core, "model_executor", None)
    collective_rpc = getattr(executor, "collective_rpc", None)
    if not callable(collective_rpc):
        return
    engine_core._kvcached_next_empty_cache_ts = now + _EMPTY_CACHE_RECLAIM_COOLDOWN_S
    vllm_manager._kvcached_peak_tokens = scheduled_tokens
    try:
        responses = collective_rpc("kvcached_empty_cache", args=(PAGE_SIZE,))
    except Exception as error:
        logger.warning(
            "Could not release worker PyTorch cache after KV capacity miss: %s",
            error,
        )
        return
    freed_bytes = max(
        (
            int(resp.get("reserved_before_bytes", 0)) - int(resp.get("reserved_after_bytes", 0))
            for resp in (responses or ())
            if isinstance(resp, Mapping)
        ),
        default=0,
    )
    if freed_bytes > 0:
        managers = list(getattr(engine_core, "_kvcached_control_managers", ()) or ())
        if primary not in managers:
            managers.append(primary)
        for mgr in managers:
            _invalidate_manager_physical_capacity(mgr)
        logger.info(
            "Released %.1f MiB from worker PyTorch cache after KV capacity miss",
            freed_bytes / (1 << 20),
        )


def _release_after_recovery(engine_core: Any) -> None:
    for manager in engine_core._kvcached_control_managers:
        _release_retired_pages_if_idle(engine_core, manager)


def _publish_kv_cache_events_if_idle(engine_core: Any) -> None:
    """Publish control-path cache mutations without waiting for model output."""
    scheduler = engine_core.scheduler
    manager = scheduler.kv_cache_manager
    if not getattr(manager.block_pool, "enable_kv_cache_events", False):
        return
    # Preserve the native output boundary while requests or queued batches can
    # still mutate cache state. Callers run on the engine thread, not the watcher.
    if scheduler.has_requests() or _batch_queue_size(getattr(engine_core, "batch_queue", None)):
        return
    from vllm.distributed.kv_events import KVEventBatch

    # The native manager annotates group/spec metadata before events reach the
    # native publisher (which also supplies data-parallel rank metadata).
    events = manager.take_events()
    if events:
        scheduler.kv_event_publisher.publish(KVEventBatch(ts=time.time(), events=events))


def _is_attention_spec(spec: Any) -> bool:
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    # MLAAttentionSpec inherits FullAttentionSpec.
    return isinstance(spec, (FullAttentionSpec, SlidingWindowSpec))


def _is_mamba_spec(spec: Any) -> bool:
    from vllm.v1.kv_cache_interface import MambaSpec

    return isinstance(spec, MambaSpec)


def _get_first_attention_group(kv_cache_config: Any) -> Any:
    """Return the first attention-type KV cache group, or None."""
    for grp in kv_cache_config.kv_cache_groups:
        if _is_attention_spec(grp.kv_cache_spec):
            return grp
    return None


def _get_runner_only_attn_layers(model_runner: Any) -> frozenset:
    """Return layer names that appear in KV cache groups without a KV tensor.

    vLLM's ``maybe_add_kv_sharing_layers_to_kv_cache_groups`` appends
    cross-layer KV sharing layers (e.g. gemma E2B) to
    ``kv_cache_groups[*].layer_names`` and records them in the runner's
    ``runner_only_attn_layers`` WITHOUT adding them to any
    ``kv_cache_tensors[*].shared_by`` (issue #417). vLLM versions without
    the attribute have no such layers; treat that as empty.
    """
    return frozenset(getattr(model_runner, "runner_only_attn_layers", None) or ())


def _tensor_backed_layer_names(
    kv_cache_group: Any, runner_only_attn_layers: Collection[str] = ()
) -> list:
    """Return the group layer names that own a slot in a KVCacheTensor.

    Skips runner-only layers, mirroring vanilla vLLM's
    ``_allocate_kv_cache_tensors`` / ``_reshape_kv_cache_tensors``: those
    layers are registered for attention-metadata assignment only and are
    aliased to their KV-sharing target's cache after allocation.
    """
    if not runner_only_attn_layers:
        return list(kv_cache_group.layer_names)
    return [
        ln for ln in kv_cache_group.layer_names if ln not in runner_only_attn_layers
    ]


def _get_group_size(
    kv_cache_config: Any, runner_only_attn_layers: Collection[str] = ()
) -> int:
    """Return the maximum number of tensor-backed layers across all groups.

    This matches vLLM's shared memory pool count: ``group_size`` pools
    are created, each shared by one layer from every group. Runner-only
    layers (cross-layer KV sharing) own no pool and are excluded so the
    worker-side pool count stays equal to the scheduler-side ``num_layers``
    (the scheduler's config never contains the appended sharing layers).
    """
    return max(
        len(_tensor_backed_layer_names(g, runner_only_attn_layers))
        for g in kv_cache_config.kv_cache_groups
    )


def _alias_shared_kv_layers(
    kv_caches: dict, shared_kv_cache_layers: Mapping[str, str]
) -> None:
    """Bind cross-layer KV sharing layers to their target layer's cache.

    Mirrors the aliasing loop in vanilla vLLM's
    ``initialize_kv_cache_tensors``. On vLLM versions where that loop also
    runs after the patched reshape returns, it re-assigns the same objects,
    which is harmless.
    """
    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        if target_layer_name not in kv_caches:
            raise RuntimeError(
                f"KV sharing target layer {target_layer_name!r} (shared by "
                f"{layer_name!r}) has no allocated KV cache to alias."
            )
        kv_caches[layer_name] = kv_caches[target_layer_name]


def _validate_kv_cache_groups(kv_cache_config: Any) -> None:
    """Validate KV cache groups for kvcached compatibility.

    Checks that all groups use supported spec types and that all attention
    groups share the same block geometry (block_size and cell_size).
    MambaSpec groups are accepted but not managed by kvcached.
    Raises ValueError on mismatch.
    """
    kv_groups = kv_cache_config.kv_cache_groups

    for idx, grp in enumerate(kv_groups):
        grp_spec = grp.kv_cache_spec
        if not _is_attention_spec(grp_spec) and not _is_mamba_spec(grp_spec):
            raise ValueError(
                f"kvcached only supports FullAttentionSpec, SlidingWindowSpec, "
                f"MLAAttentionSpec, and MambaSpec, got {type(grp_spec).__name__} in group {idx}"
            )

    first_attn_group = _get_first_attention_group(kv_cache_config)
    if first_attn_group is None:
        return

    first_spec = first_attn_group.kv_cache_spec
    block_size = first_spec.block_size
    cell_size, num_kv_buffers = _get_kv_cache_params(first_spec, block_size)
    block_mem_size = block_size * cell_size

    for idx, grp in enumerate(kv_groups):
        grp_spec = grp.kv_cache_spec
        if not _is_attention_spec(grp_spec):
            continue
        grp_block_size = grp_spec.block_size
        grp_cell_size, grp_num_kv_buffers = _get_kv_cache_params(grp_spec, grp_block_size)
        grp_block_mem_size = grp_block_size * grp_cell_size
        # kvcached needs one uniform physical block stride (block_mem_size =
        # bytes/block per K-or-V) and one K/V buffer count. It does NOT require
        # identical block_size/cell_size individually: attention groups that split
        # a block into different token counts (e.g. Gemma's sliding-window
        # block_size=64/cell=1024 vs full-attention block_size=16/cell=4096, both
        # block_mem_size=65536) share one physical pool and get a per-group
        # as_strided view. Reject only when the physical block stride or the K/V
        # buffer count actually differ (a genuine single-pool violation, e.g.
        # mixing MLA num_kv_buffers=1 with MHA num_kv_buffers=2).
        if grp_block_mem_size != block_mem_size or grp_num_kv_buffers != num_kv_buffers:
            raise ValueError(
                "kvcached requires all attention KV cache groups to share one "
                "physical block geometry (block_mem_size and num_kv_buffers). "
                f"First attention group: block_mem_size={block_mem_size}, "
                f"num_kv_buffers={num_kv_buffers}; group {idx}: "
                f"block_mem_size={grp_block_mem_size}, "
                f"num_kv_buffers={grp_num_kv_buffers}"
            )


def _count_kv_cache_layers(kv_cache_config: Any) -> int:
    """Return the total number of KV cache layers across all groups."""
    return sum(len(g.layer_names) for g in kv_cache_config.kv_cache_groups)


def _infer_attention_type(kv_cache_config: Any) -> str:
    """Pick the kvcached attention_type for this KV cache config.

    Returns one of: "MLA", "HYBRID_LINEAR", "MHA". HYBRID_LINEAR
    requires both a FullAttentionSpec group and a linear-attention
    (mamba/SSM) group to be present.
    """
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    has_full_attn = False
    has_mla = False
    has_mamba = False
    for grp in kv_cache_config.kv_cache_groups:
        spec = grp.kv_cache_spec
        if _is_mla_kv_cache_spec(spec):
            has_mla = True
        elif isinstance(spec, FullAttentionSpec):
            has_full_attn = True
        elif _is_mamba_spec(spec):
            has_mamba = True

    if has_mla:
        return "MLA"
    if has_full_attn and has_mamba:
        return "HYBRID_LINEAR"
    return "MHA"


def _should_enable_async_sched(vllm_config: Any) -> bool:
    """Enable kvcached async scheduling whenever vLLM async scheduling is on."""
    if vllm_config is None:
        return False
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    return bool(getattr(scheduler_config, "async_scheduling", False))


def _reshape_mamba_page_tensor(
    mamba_info: dict, kv_cache_spec: Any, pool_idx: int,
) -> Any:
    """Expose raw per-block state bytes for vLLM 0.27+'s native Mamba binding."""
    import torch

    page_size = int(kv_cache_spec.page_size_bytes)
    if page_size != mamba_info["page_size_bytes"] or page_size <= 0:
        raise ValueError("Mamba page size does not match the shared KV pool")
    if mamba_info.get("is_contiguous"):
        raw = mamba_info["buffers"][0]
        block_stride = mamba_info["block_stride_bytes"]
        offset = pool_idx * page_size
    else:
        raw = mamba_info["buffers"][pool_idx]
        block_stride = page_size
        offset = 0
    if raw.dtype != torch.int8 or raw.ndim != 1 or raw.stride(0) != 1:
        raise ValueError("Mamba backing storage must be a flat int8 byte buffer")
    # Interleaved layers need a strided page view, not a compact reshape.
    # Include the backing view's offset: as_strided offsets are storage-relative.
    result = torch.as_strided(
        raw,
        size=(mamba_info["num_blocks"], 1, 1, page_size),
        stride=(block_stride, page_size, page_size, 1),
        storage_offset=raw.storage_offset() + offset,
    )
    from kvcached.integration.vllm.interfaces import _set_block_copy_view

    _set_block_copy_view(result, raw, mamba_info["num_blocks"], block_stride)
    return result


def _reshape_mamba_non_contiguous(
    raw_int8: Any, kv_cache_spec: Any, get_dtype_size: Any,
) -> list:
    """Create strided mamba state views from a per-pool flat int8 buffer.

    Mirrors vLLM's native ``_reshape_kv_cache_tensors`` for MambaSpec:
    the raw int8 buffer is reinterpreted via ``torch.as_strided`` into
    the shapes/dtypes declared by the spec.
    """
    import torch

    raw_tensor = raw_int8
    num_blocks = raw_tensor.numel() // kv_cache_spec.page_size_bytes
    state_tensors: list = []
    storage_offset_bytes = 0
    for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
        dtype_size = get_dtype_size(dtype)
        num_element_per_page = kv_cache_spec.page_size_bytes // dtype_size
        target_shape = (num_blocks, *shape)
        stride = torch.empty(target_shape).stride()
        target_stride = (num_element_per_page, *stride[1:])
        assert storage_offset_bytes % dtype_size == 0
        tensor = torch.as_strided(
            raw_tensor.view(dtype),
            size=target_shape,
            stride=target_stride,
            storage_offset=storage_offset_bytes // dtype_size,
        )
        state_tensors.append(tensor)
        storage_offset_bytes += stride[0] * dtype_size
    return state_tensors


def _reshape_mamba_contiguous(
    mamba_info: dict, kv_cache_spec: Any, pool_idx: int, get_dtype_size: Any,
) -> list:
    """Create strided mamba state views from a contiguous interleaved buffer.

    In contiguous layout there is a single base buffer shared by all pools.
    Block N for pool L sits at byte offset
    ``(N * num_pools + L) * page_size_bytes`` inside that base buffer, so the
    inter-block stride is ``block_stride_bytes == num_pools * page_size_bytes``
    (not ``page_size_bytes`` as in the non-contiguous per-pool case), and the
    per-pool base offset is ``pool_idx * page_size_bytes``. This aliases exactly
    the same cell the contiguous attention view (contiguous_tensor[:, L]) reads,
    so a hybrid model's attention and mamba layers share one physical block.
    """
    import torch

    base_buffer = mamba_info["buffers"][0]  # flat int8 buffer
    num_blocks = mamba_info["num_blocks"]
    page_size_bytes = mamba_info["page_size_bytes"]
    block_stride_bytes = mamba_info["block_stride_bytes"]

    layer_offset_bytes = pool_idx * page_size_bytes

    state_tensors: list = []
    inner_offset_bytes = 0
    for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
        dtype_size = get_dtype_size(dtype)
        block_stride_elems = block_stride_bytes // dtype_size
        target_shape = (num_blocks, *shape)
        inner_stride = torch.empty(target_shape).stride()
        target_stride = (block_stride_elems, *inner_stride[1:])
        assert (layer_offset_bytes + inner_offset_bytes) % dtype_size == 0
        storage_offset = (layer_offset_bytes + inner_offset_bytes) // dtype_size
        tensor = torch.as_strided(
            base_buffer.view(dtype),
            size=target_shape,
            stride=target_stride,
            storage_offset=storage_offset,
        )
        state_tensors.append(tensor)
        inner_offset_bytes += inner_stride[0] * dtype_size
    return state_tensors


# Version ranges for vLLM support
# All supported versions. Autopatch leaves any other vLLM unpatched, so raise
# the upper bound when a new release is supported. "<X.dev0" also keeps out
# pre-release builds of X.
_MANAGER_GROUP_RELEASES = ("0.35.0rc0", "0.35.0", "0.36.0")
_SUPPORTED_CEILING = " || ".join(("<0.35.0.dev0", *_MANAGER_GROUP_RELEASES))
VLLM_ALL_RANGE = f">=0.20.0,{_SUPPORTED_CEILING}"
VLLM_DENSE_DSA_RANGE = ">=0.20.0,<0.29.0.dev0"
VLLM_MRV2_RANGE = f">=0.29.0,{_SUPPORTED_CEILING}"
VLLM_NATIVE_LIFETIME_RANGE = f">=0.34.0,{_SUPPORTED_CEILING}"
VLLM_EXTENSIBLE_KV_RANGE = f">=0.34.0.dev0,{_SUPPORTED_CEILING}"


def stage_worker_count(parallel_config: Any) -> int:
    """Workers in one PP stage. Prefill context parallelism (PCP) replicates
    the TP group, so every PCP rank owns a KV cache that must be mapped too."""
    return int(parallel_config.tensor_parallel_size) * int(
        getattr(parallel_config, "prefill_context_parallel_size", 1))


def _bind_replica(parallel_config: Any) -> dict[str, str]:
    # vLLM resets rank and size to 0/1 for independent dense engines. The
    # index still identifies the scheduler, regardless of MoE collectives.
    index = getattr(parallel_config, "data_parallel_index", None)
    if index is None:
        index = getattr(parallel_config, "data_parallel_rank", 0)
    if not index:
        return {}
    from kvcached import tp_ipc_util, utils

    name = _replica_name(utils.DEFAULT_IPC_NAME, index)
    # EngineCore owns one scheduler for its process lifetime. Spawned workers
    # inherit the environment; the core and forked workers already imported
    # the IPC modules, so bind their namespace before creating any pools.
    os.environ["KVCACHED_IPC_NAME"] = name
    utils.DEFAULT_IPC_NAME = name
    tp_ipc_util.SOCKET_DIR = utils.get_tp_socket_dir(name)
    # A TP1 in-process worker reuses the core's allocator. Match its device
    # before Worker.init_device() selects it, even when cuda:0 is current.
    local_gpu = getattr(parallel_config, "get_local_gpu_index", None)
    if local_gpu is not None:
        from vllm.platforms import current_platform

        visible = current_platform.logical_device_id_to_visible_device_id(local_gpu(0))
        return {"device": f"cuda:{visible}"}
    return {}


def _worker_device(runner: Any) -> str:
    """Use the runner's binding, never the listener thread's current device."""
    import torch

    device = getattr(runner, "device", None)
    if device is not None:
        name = normalize_gpu_device(str(device))
        parsed = torch.device(name)
        if parsed.type == "cuda" and parsed.index is not None:
            return name
    raise ValueError(f"Expected an explicitly indexed worker GPU, got {device!r}")


def stage_rank_and_size(parallel_config: Any) -> tuple[int, int]:
    """This worker's rank within its PP stage, and the stage's worker count."""
    from vllm.distributed.parallel_state import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    if pcp_size > 1:
        from vllm.distributed.parallel_state import get_pcp_group

        # TP ranks repeat in every PCP rank.
        rank += get_pcp_group().rank_in_group * tp_size
    return rank, tp_size * pcp_size


def _uses_packed_attention_kv() -> bool:
    """Whether vLLM's Triton/CUDA backends use the 0.26+ packed attention API."""
    version = VersionManager.get_instance().detect_version("vllm")
    return version is not None and VersionRange(">=0.26.0").contains(version)


def _uses_packed_engine_geometry() -> bool:
    # ROCM_ATTN retains split K/V in 0.28. Keep its existing geometry; packed
    # ROCm backends need separate validation before enabling them here.
    import torch

    return _uses_packed_attention_kv() and torch.version.hip is None


def _get_packed_kv_layout(attn_backend: Any) -> str:
    try:
        order = tuple(attn_backend.get_kv_cache_stride_order())
    except NotImplementedError:
        # vLLM defines an unimplemented stride order as the logical ordering.
        order = (0, 1, 2, 3)
    if order == (0, 2, 1, 3):
        return "NHD"
    if order == (0, 1, 2, 3):
        return "HND"
    raise NotImplementedError(f"Unsupported packed KV stride order: {order}")


def _get_kv_cache_params(
    kv_cache_spec: Any,
    block_size: int,
    attention_type: str = "MHA",
) -> tuple:
    """Determine cell_size and num_kv_buffers from a KV cache spec.

    Returns:
        (cell_size, num_kv_buffers)
    """
    if (attention_type in ("MLA", "HYBRID_LINEAR")
            or _is_mla_kv_cache_spec(kv_cache_spec) or _uses_packed_engine_geometry()):
        # MLA: single combined KV buffer per layer
        # HYBRID_LINEAR (full attention + linear attention): K and V are
        # interleaved into one buffer per layer, so it shares MLA's
        # single-buffer math. vLLM 0.26+ on CUDA also packs ordinary attention's K/V
        # into a single block; the worker checks its backend shape and strides.
        # page_size_bytes = block_size * num_kv_heads * head_size * dtype_size
        cell_size = kv_cache_spec.page_size_bytes // block_size
        num_kv_buffers = 1
    else:
        # MHA/GQA: separate K and V buffers
        # page_size_bytes = 2 * block_size * num_kv_heads * head_size * dtype_size
        cell_size = kv_cache_spec.page_size_bytes // block_size // 2
        num_kv_buffers = 2
    return cell_size, num_kv_buffers


def _is_mla_kv_cache_spec(kv_cache_spec: Any) -> bool:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return isinstance(kv_cache_spec, MLAAttentionSpec)


def _max_cached_blocks_for_tokens(
    max_cached_tokens: int, block_size: int, num_kv_cache_groups: int = 1
) -> int:
    """Convert one logical token retention limit to vLLM block units."""
    if max_cached_tokens < 0:
        return -1
    if max_cached_tokens == 0:
        return 0
    max_cached_blocks = max_cached_tokens // block_size
    if max_cached_blocks == 0:
        logger.warning(
            "prefix cache retention limit %d is smaller than the KV block size "
            "(%d tokens); flooring max cached blocks to 1 so prefix caching "
            "stays enabled. Set the limit to 0 to disable caching explicitly.",
            max_cached_tokens,
            block_size,
        )
        max_cached_blocks = 1
    return max_cached_blocks * max(1, num_kv_cache_groups)


def _count_prefix_cacheable_groups(groups: Iterable[Any]) -> int:
    """Count groups that retain a computed prefix in the local block pool."""
    return sum(
        getattr(group.kv_cache_spec, "prefix_cacheable", True)
        if hasattr(group, "kv_cache_spec") else group.prefix_cacheable
        for group in groups
    )


def _get_max_cached_blocks(block_size: int, num_kv_cache_groups: int = 1) -> int:
    """Derive max cached blocks from the unified MAX_CACHED_TOKENS config.

    Returns -1 (unlimited) when MAX_CACHED_TOKENS < 0.
    Returns 0  (disabled — evict on free) when MAX_CACHED_TOKENS == 0.
    Otherwise returns ``max(1, MAX_CACHED_TOKENS // block_size)`` times the
    number of cacheable KV groups: each group holds its own blocks for the same
    cached tokens, and all of them count against one pool-wide cap.

    The floor matters: a *positive* ``MAX_CACHED_TOKENS`` smaller than
    ``block_size`` (e.g. 8 tokens with a 16-token block) integer-divides to
    ``0``, which is indistinguishable from the ``== 0`` "disabled" sentinel and
    would silently turn prefix caching off. Flooring at one block keeps caching
    enabled for the smallest non-zero budget, matching the user's intent; a
    warning is logged so the effective granularity is not silent.
    """
    return _max_cached_blocks_for_tokens(
        get_prefix_cache_retention_limit(), block_size, num_kv_cache_groups)


def _cache_dtype_str(model_runner: Any) -> Optional[str]:
    """Extract the KV cache dtype string from a GPUModelRunner, if available."""
    cache_config = getattr(model_runner, "cache_config", None)
    if cache_config is None:
        vllm_config = getattr(model_runner, "vllm_config", None)
        cache_config = getattr(vllm_config, "cache_config", None)
    return getattr(cache_config, "cache_dtype", None)


def _get_kv_cache_shape_compat(attn_backend: Any, num_blocks: int,
                               block_size: int, num_kv_heads: int,
                               head_size: int,
                               cache_dtype_str: Optional[str]) -> Any:
    """Call ``get_kv_cache_shape``, forwarding ``cache_dtype_str`` when the
    backend's signature accepts it.

    Per-token-head quantization modes (fp8_per_token_head,
    int8_per_token_head, nvfp4) widen ``head_size`` by a few elements to
    inline per-head scales into the KV page. Omitting ``cache_dtype_str``
    makes the backend compute the un-widened shape, so every page stride is
    wrong and output is garbled (#424). Older vLLM versions do not take the
    parameter, so it is only forwarded when declared.

    Module-level so it is unit-testable without an installed vLLM or a GPU.
    """
    if cache_dtype_str is not None:
        try:
            declares_dtype = "cache_dtype_str" in inspect.signature(
                attn_backend.get_kv_cache_shape).parameters
        except (TypeError, ValueError):
            declares_dtype = False
        if declares_dtype:
            return attn_backend.get_kv_cache_shape(
                num_blocks,
                block_size,
                num_kv_heads,
                head_size,
                cache_dtype_str=cache_dtype_str,
            )
    return attn_backend.get_kv_cache_shape(num_blocks, block_size,
                                           num_kv_heads, head_size)


def _make_cache_key(block_hash: Any, group_id: int) -> bytes:
    """Pack block_hash + group_id into a composite cache key.

    Mirrors vLLM's make_block_hash_with_group_id: appends a 4-byte big-endian
    group_id so the same content hash is distinct across KV cache groups
    (e.g. full attention vs sliding window). ``block_hash`` may arrive as
    ``bytes`` (the common case) or ``str`` (some vLLM versions pass a hex
    digest); a str is encoded to bytes so both inputs produce identical keys.

    Module-level (rather than a nested staticmethod) so it is unit-testable
    without applying the vLLM patch or holding a GPU.
    """
    if isinstance(block_hash, str):
        block_hash = block_hash.encode()
    return bytes(block_hash) + group_id.to_bytes(4, "big", signed=False)


def _set_block_hash(block: Any, key: Any) -> None:
    """Set vLLM's cached block hash across API versions.

    vLLM 0.24 and later expose a read-only property plus set_block_hash().
    Older supported versions expose a writable block_hash property instead.
    """
    set_block_hash = getattr(block, "set_block_hash", None)
    if callable(set_block_hash):
        set_block_hash(key)
    else:
        block.block_hash = key


def _get_native_hash_block_size(block_pool: Any) -> int:
    """Preserve the prefix hash granularity of the native block pool."""
    if block_pool is None:
        raise RuntimeError("vLLM coordinator is missing its native BlockPool")
    if not hasattr(block_pool, "hash_block_size"):
        raise RuntimeError("Native BlockPool.hash_block_size is missing")
    hash_block_size = block_pool.hash_block_size
    if not isinstance(hash_block_size, int) or hash_block_size <= 0:
        raise RuntimeError("vLLM BlockPool.hash_block_size must be a positive integer")
    return hash_block_size


def _convert_block_hashes(
    block_hashes: Any,
    hash_block_size: int,
    target_block_size: int,
) -> Any:
    if target_block_size == hash_block_size:
        return block_hashes

    try:
        from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize
    except ImportError as exc:
        raise RuntimeError(
            "This vLLM version does not support heterogeneous block-hash conversion"
        ) from exc
    return BlockHashListWithBlockSize(block_hashes, hash_block_size, target_block_size)


class ElasticBlockPoolPatch(VersionAwarePatch, BasePatch):
    """Inject ElasticBlockPool into vLLM's block pool module"""

    library = "vllm"
    target_module = "vllm.v1.core.block_pool"
    patch_name = "elastic_block_pool"

    def apply(self, block_pool_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        return self.inject_elastic_block_pool(block_pool_mod)

    @version_range(VLLM_ALL_RANGE)
    def inject_elastic_block_pool(self,
                                  block_pool_mod: types.ModuleType) -> bool:
        """Inject ElasticBlockPool"""
        if hasattr(block_pool_mod, "ElasticBlockPool"):
            self.logger.debug("ElasticBlockPool already exists")
            return True

        BlockPool = getattr(block_pool_mod, "BlockPool")
        # NOTE: use a different local name than ``KVCacheBlock`` so the stub
        # class declared in the TYPE_CHECKING block above stays visible for
        # type annotations inside the nested ``ElasticBlockPool`` class.
        KVCacheBlockClass = getattr(block_pool_mod, "KVCacheBlock")
        from kvcached.integration.vllm.dense_dsa import DenseEvictionIndex
        from kvcached.integration.vllm.page_eviction import PageEvictionIndex

        logger = self.logger  # Capture logger in closure

        native_metadata = bool(
            self.detected_version
            and VersionRange(f">=0.26.0,{_SUPPORTED_CEILING}").contains(self.detected_version)
        )
        native_kv_events = bool(
            self.detected_version
            and VersionRange(f">=0.30.0,{_SUPPORTED_CEILING}").contains(self.detected_version)
        )

        class ElasticBlockPool(BlockPool):  # type: ignore
            """ElasticBlockPool that manages KVCacheBlocks using kvcached."""

            def __init__(
                self,
                num_gpu_blocks: int,
                block_size: int,
                cell_size: int,
                num_layers: int,
                enable_caching: bool,
                enable_kv_cache_events: bool = False,
                num_kv_buffers: int = 2,
                max_cached_blocks: int = 1000,
                hash_block_size: Optional[int] = None,
                num_kv_cache_groups: int = 1,
                num_hash_lookahead_tokens: int = 0,
                mrv2_geometry=None,
                dense_layout=None,
            ) -> None:
                assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
                self.enable_prefix_cache = enable_caching
                self.enable_caching = enable_caching
                # -1 = unlimited, 0 = disabled (evict on free), >0 = cap
                self.max_cached_blocks = max_cached_blocks
                self._retention_block_size = block_size
                self._retention_kv_cache_groups = max(1, num_kv_cache_groups)
                if enable_caching:
                    logger.info("Prefix caching enabled for ElasticBlockPool")

                if enable_kv_cache_events and not native_kv_events:
                    raise KVCachedConfigError(
                        "Elastic KV cache events require vLLM 0.30.x through 0.36.0")

                self.num_gpu_blocks = num_gpu_blocks
                self._qsa_allocatable_blocks = (
                    mrv2_geometry.allocatable_blocks(num_gpu_blocks)
                    if mrv2_geometry is not None and mrv2_geometry.has_qsa_ring else None
                )
                # Request.block_hashes are computed at hash_block_size, which
                # can be smaller than a heterogeneous KV group's physical
                # block_size. Keep this distinct from block_size, which is also
                # used to configure kvcached's physical allocation geometry.
                self.hash_block_size = (
                    block_size if hash_block_size is None else int(hash_block_size)
                )
                self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
                self.enable_kv_cache_events = enable_kv_cache_events
                self.kv_event_queue = []  # type: ignore[var-annotated]
                self.kv_block_pool = [KVCacheBlockClass(i) for i in range(num_gpu_blocks)]

                self._dense_blocks = None
                if mrv2_geometry is not None:
                    from kvcached.integration.vllm.model_runner_v2 import create_cache_manager

                    self.kv_cache_manager = create_cache_manager(num_gpu_blocks, mrv2_geometry)
                elif dense_layout is not None:
                    from kvcached.integration.vllm.dense_dsa import DenseBlocks
                    from kvcached.integration.vllm.interfaces import get_kv_cache_manager

                    self.kv_cache_manager = get_kv_cache_manager(
                        dense_layout.num_pages, 1, dense_layout.page_size, 1, num_kv_buffers=1,
                        permanent_block_ids=tuple(dense_layout.null_pages()[1:]), pool_name="block_pool")
                    self._dense_blocks = DenseBlocks(dense_layout, self.kv_cache_manager)
                else:
                    from kvcached.integration.vllm.interfaces import get_kv_cache_manager

                    self.kv_cache_manager = get_kv_cache_manager(
                        num_gpu_blocks, block_size, cell_size, num_layers,
                        num_kv_buffers=num_kv_buffers, pool_name="block_pool")

                # Allocate a dedicated null block – a placeholder for skipped
                # positions (e.g. sliding-window / chunked-local attention).
                # The original vLLM BlockPool pops block 0 from its free queue;
                # we mirror that by allocating one real block from kvcached so
                # the block_id is valid on the GPU (the attention kernel may
                # read from it, but results are masked out).
                # vLLM hard-codes null == block 0: native BlockPool pops
                # block 0 as the null block, NULL_BLOCK_ID = 0, block tables
                # are fill_(0) so padded/unused slots read 0, and mamba/GDN
                # state kernels skip index 0 on both read and write. If any
                # real request owns block 0, its GDN state is silently
                # skipped as "null" and its output garbles. The manager is
                # created with reserve_null_block=True (see get_kv_cache_manager),
                # which reserves and maps block 0 synchronously before the
                # page-prealloc thread starts (and fails loud if it cannot),
                # so block 0 never enters circulation. Just wrap it here.
                self.null_block = self.kv_block_pool[0]
                self.null_block.is_null = True

                if not native_metadata:
                    # Older pools need their own prefix lookup and reverse index.
                    self._cached_blocks: dict[Any, dict[int, KVCacheBlock]] = {}
                    self._block_id_to_key: dict[int, Any] = {}
                # LRU evictable pool: blocks with ref_cnt==0 retained for
                # cross-request prefix reuse. Insertion order = LRU order.
                self._evictable_blocks: OrderedDict[int, KVCacheBlock] = OrderedDict()
                self._early_evictions: OrderedDict[int, None] = OrderedDict()
                self._page_eviction: DenseEvictionIndex | PageEvictionIndex | None = None
                if enable_caching and self._dense_blocks is not None:
                    self._page_eviction = DenseEvictionIndex(self._dense_blocks)
                elif enable_caching and getattr(self.kv_cache_manager, "page_allocator", None) is not None:
                    self._page_eviction = PageEvictionIndex(self.kv_cache_manager)
                register_reclaimer = getattr(
                    self.kv_cache_manager, "_register_shrink_reclaimer", None)
                if self._page_eviction is not None and register_reclaimer is not None:
                    register_reclaimer(self._reclaim_for_shrink)
                register_owner = getattr(
                    self.kv_cache_manager, "_register_cache_owner", None)
                if self._page_eviction is not None and register_owner is not None:
                    register_owner(self._reclaimable_cache_pages,
                                   self._evict_cache_pages)
                prefix_cache_retention._policy.register(self)

            def _enforce_prefix_cache_retention(self, limit_tokens: int) -> None:
                self.max_cached_blocks = _max_cached_blocks_for_tokens(
                    limit_tokens,
                    self._retention_block_size,
                    self._retention_kv_cache_groups,
                )
                if (self.enable_prefix_cache and self.max_cached_blocks >= 0
                        and len(self._evictable_blocks) > self.max_cached_blocks):
                    self._evict_blocks_from_pool(
                        len(self._evictable_blocks) - self.max_cached_blocks)

            def _remove_evictable(self, block_id: int) -> Optional[KVCacheBlock]:
                self._early_evictions.pop(block_id, None)
                block = self._evictable_blocks.pop(block_id, None)
                if block is not None and self._page_eviction is not None:
                    self._page_eviction.remove(block_id)
                return block

            def _free_block_ids(self, block_ids: list[int]) -> None:
                self._block_allocator.free(block_ids)
                if self._page_eviction is not None:
                    self._page_eviction.changed(block_ids)

            def _get_one_cached_block(self, key: Any) -> Optional[KVCacheBlock]:
                blocks = self._cached_blocks.get(key)
                if not blocks:
                    return None
                return next(iter(blocks.values()))

            def _remove_cached_block(
                self, key: Any, block_id: int
            ) -> Optional[KVCacheBlock]:
                blocks = self._cached_blocks.get(key)
                if not blocks:
                    return None
                block = blocks.pop(block_id, None)
                if not blocks:
                    self._cached_blocks.pop(key, None)
                return block

            def get_cached_block(
                self,
                block_hash: Any,
                kv_cache_group_ids: list[int],
            ) -> Optional[list[KVCacheBlock]]:
                if not self.enable_prefix_cache:
                    return None

                cached_blocks: list[KVCacheBlock] = []
                for group_id in kv_cache_group_ids:
                    key = _make_cache_key(block_hash, int(group_id))
                    block = self._get_one_cached_block(key)
                    if block is None:
                        # Atomic: all groups must hit or return None
                        return None
                    cached_blocks.append(block)
                if not cached_blocks:
                    return None
                return cached_blocks

            def cache_full_blocks(
                self,
                request: "Request",
                blocks: list[KVCacheBlock],
                num_cached_blocks: int,
                num_full_blocks: int,
                block_size: int,
                kv_cache_group_id: int,
                block_mask: Optional[list[bool]] = None,
            ) -> None:
                if not self.enable_prefix_cache:
                    return

                if num_cached_blocks >= num_full_blocks:
                    return

                new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
                assert block_mask is None or len(block_mask) == len(new_full_blocks)

                block_hashes = _convert_block_hashes(
                    request.block_hashes, self.hash_block_size, block_size,
                )
                assert len(block_hashes) >= num_full_blocks, \
                    f"Request has {len(block_hashes)} hashes but need {num_full_blocks}"

                for i, block in enumerate(new_full_blocks):
                    if (
                        getattr(block, "is_null", False)
                        or (block_mask is not None and not block_mask[i])
                    ):
                        continue

                    block_idx = num_cached_blocks + i
                    block_hash = block_hashes[block_idx]
                    key = _make_cache_key(block_hash, kv_cache_group_id)

                    # ElasticBlockPool tracks cached blocks through its own maps,
                    # but vLLM manager code may still read KVCacheBlock.block_hash
                    # after cache_full_blocks. Preserve that metadata contract and
                    # clear it before the block is evicted or reused.
                    previous_key = self._block_id_to_key.get(block.block_id)
                    if previous_key is not None and previous_key != key:
                        self._remove_cached_block(previous_key, block.block_id)
                        block.reset_hash()
                    if getattr(block, "block_hash", None) is None:
                        _set_block_hash(block, key)
                    self._cached_blocks.setdefault(key, {})[block.block_id] = block
                    self._block_id_to_key[block.block_id] = key

            def _page_aligned_victims(self, num_to_evict: int) -> list[int]:
                """Order evictable blocks so whole pages come free.

                kvcached only returns physical memory once every block on a page
                is freed, so evicting in LRU order can free no memory at all when
                the survivors stay scattered across pages. Prefer pages this pool
                can empty outright, cheapest first; draining a page only part of
                the way costs hit rate and frees nothing.
                """
                if (self._page_eviction is None
                        or getattr(self.kv_cache_manager, "page_allocator", None) is None):
                    return []
                return self._page_eviction.victims(num_to_evict)

            def _eviction_order(self) -> Iterable[int]:
                ordinary = (bid for bid in self._evictable_blocks if bid not in self._early_evictions)
                return chain(self._early_evictions, ordinary)

            def _evict_blocks_from_pool(self,
                                        num_to_evict: int,
                                        page_aware: bool = True) -> int:
                """Evict blocks from evictable pool, free to kvcached.

                With page_aware set, prefers victims that empty whole pages so
                freeing them returns physical memory, then falls back to LRU
                order for the remainder. Use it only when the goal is physical
                release (cap trimming): a page returns memory only once every
                block on it is free.

                With page_aware clear, honors early evictions, then LRU order. Callers that
                reuse the freed logical slot immediately (allocation shortage)
                get no page benefit -- the page is neither unmapped nor
                remapped -- so reordering victims by page only trades away a
                newer prefix for an older one.

                Returns the number of blocks actually evicted.
                """
                num_to_evict = min(num_to_evict, len(self._evictable_blocks))
                if num_to_evict <= 0:
                    return 0

                ordered = (self._page_aligned_victims(num_to_evict)
                           if page_aware and num_to_evict < len(self._evictable_blocks) else [])
                chosen = set(ordered)
                # Stop as soon as the budget is filled, including for pure LRU
                # allocation shortages. Never copy the whole evictable pool.
                if len(ordered) < num_to_evict:
                    for bid in self._eviction_order():
                        if bid not in chosen:
                            ordered.append(bid)
                            if len(ordered) == num_to_evict:
                                break

                return self._evict_block_ids(ordered)

            def _evict_prefix(self, block_id: int) -> bool:
                key = self._block_id_to_key.pop(block_id, None)
                if key is None:
                    return False
                block = self._remove_cached_block(key, block_id)
                if block is not None:
                    block.reset_hash()
                return True

            def _forget_prefixes(self, block_ids: list[int]) -> None:
                for bid in block_ids:
                    self._remove_evictable(bid)
                    self._evict_prefix(bid)

            def _evict_block_ids(self, block_ids: list[int]) -> int:
                """Drop evictable blocks from the prefix cache, free to kvcached."""
                self._forget_prefixes(block_ids)
                if block_ids:
                    self._free_block_ids(block_ids)
                if not self._evictable_blocks and self._page_eviction is not None:
                    self._page_eviction.clear()
                return len(block_ids)

            def _reclaim_for_shrink(self) -> None:
                """Evict the cached pages a lower kvcached limit waits for.

                A shrink only completes once enough pages are empty, and
                pages holding nothing but cached prefixes never empty on their
                own: allocations reuse their slots one LRU victim at a time.
                Evict whole pages, cheapest first. Pages that running requests
                still use stay until those requests finish.
                """
                if self._page_eviction is None or not self._evictable_blocks:
                    return
                excess = self.kv_cache_manager.shrink_excess_pages()
                if excess > 0:
                    self._evict_block_ids(self._page_eviction.victims(
                        len(self._evictable_blocks), max_pages=excess))

            def _reclaimable_cache_pages(self) -> int:
                """Pages holding nothing but evictable prefix blocks."""
                if self._page_eviction is None or not self._evictable_blocks:
                    return 0
                return self._page_eviction.whole_pages()

            def _evict_cache_pages(self, pages: int) -> int:
                """Evict up to `pages` whole pages of prefix cache, cheapest
                first, for a higher priority's demand (#585)."""
                if pages <= 0 or self._page_eviction is None or not self._evictable_blocks:
                    return 0
                victims = self._page_eviction.victims(
                    len(self._evictable_blocks), max_pages=pages)
                if isinstance(self._page_eviction, DenseEvictionIndex):
                    backing = self._page_eviction.blocks
                    before = backing.unclaimed_pages
                    self._evict_block_ids(victims)
                    return backing.unclaimed_pages - before
                touched = {p for bid in victims for p in self._page_eviction.pages_for(bid)}
                self._evict_block_ids(victims)
                return sum(n == 0 for n in self.kv_cache_manager.get_page_occupancy(list(touched)).values())

            def get_new_blocks(
                self, num_blocks: int
            ) -> list[KVCacheBlock]:
                if self._dense_blocks is not None:
                    self.kv_cache_manager.apply_resize_target()
                    self.kv_cache_manager.reclaim_for_shrink()
                if num_blocks > self.get_num_free_blocks():
                    # Scheduler preflight is a snapshot, not a reservation:
                    # a colocated engine may have consumed physical capacity.
                    raise KVCachePoolExhausted(
                        f"Cannot get {num_blocks} free blocks from the pool")

                blocks = []
                for bid in self._allocate_block_ids(num_blocks):
                    block = self.kv_block_pool[bid]
                    block.ref_cnt = 1
                    blocks.append(block)
                return blocks

            def _allocate_block_ids(self, num_blocks: int) -> list[int]:
                block_ids: Optional[list[int]] = None
                for attempt in range(2):
                    if self._dense_blocks is not None:
                        # Reuse cached IDs only after all new backing is secured.
                        # A rejected map must leave their native prefix keys live.
                        from itertools import islice

                        fresh = (max(0, num_blocks - len(self._evictable_blocks)) if attempt
                                 else min(num_blocks, self._dense_blocks.available_size()))
                        reused = list(islice(self._eviction_order(), num_blocks - fresh))
                        if fresh + len(reused) == num_blocks:
                            block_ids = self._dense_blocks.alloc(fresh)
                            if block_ids is not None:
                                self._forget_prefixes(reused)
                                block_ids.extend(reused)
                                self._dense_blocks.step_blocks += num_blocks
                                break
                        continue
                    if self.enable_prefix_cache:
                        kvcached_free = self.kv_cache_manager.available_size()
                        if kvcached_free < num_blocks and self._evictable_blocks:
                            # Allocation shortage: the freed slot is reused
                            # immediately, so page-aware selection buys no
                            # memory and would evict a newer prefix over the
                            # LRU victim. Keep pure LRU here.
                            self._evict_blocks_from_pool(
                                num_blocks - kvcached_free, page_aware=False)
                    block_ids = self.kv_cache_manager.alloc(num_blocks)
                    if block_ids is not None:
                        break

                if block_ids is None:
                    # Transient, not a defect: a colocated engine took the last
                    # physical pages. KVCacheManagerAllocateSlotsPatch turns
                    # this into the scheduler's own "cannot allocate now"
                    # signal, so keep it a distinct type the patch can catch
                    # without also swallowing real contract violations.
                    raise KVCachePoolExhausted(
                        "Unable to allocate KV cache blocks from physical pool; "
                        f"requested={num_blocks}, available={self._block_allocator.available_size()}"
                    )

                # alloc() returns either None or exactly num_blocks ids
                # (see KVCacheManager._alloc), so a different length is a
                # contract violation rather than a recoverable runtime state.
                assert len(block_ids) == num_blocks, (
                    f"alloc returned {len(block_ids)} blocks, expected {num_blocks}")
                if self._page_eviction is not None:
                    self._page_eviction.changed(block_ids)

                return block_ids

            def touch(
                self, blocks: Iterable[KVCacheBlock]
            ) -> None:
                if not self.enable_prefix_cache:
                    return
                for block in blocks:
                    block.ref_cnt += 1
                    self._remove_evictable(block.block_id)

            def free_blocks(
                self,
                ordered_blocks: Iterable[KVCacheBlock],
                prepend: bool = False,
                *, evict_first: bool = False,
            ) -> None:
                # vLLM >= 0.23 passes ``prepend`` to put freed blocks at the
                # front of its free queue for reuse priority. kvcached has no
                # linear free queue: reuse order is governed by
                # KVCacheManager's page-affine allocation, so the hint is
                # accepted for signature compatibility and unused (#438).
                if not self.enable_prefix_cache:
                    block_ids = [
                        block.block_id
                        for block in ordered_blocks
                        if block is not None and not getattr(block, "is_null", False)
                    ]
                    if block_ids:
                        self._block_allocator.free(block_ids)
                    return

                self._release_blocks(ordered_blocks, evict_first, drop_ref=True)

            def _release_blocks(self, ordered_blocks: Iterable[KVCacheBlock],
                                evict_first: bool, *, drop_ref: bool = False) -> None:
                # The native queue receives only blocks whose last reference
                # vLLM has already dropped. Older pools still drop it here.
                uncached_to_free: list[int] = []
                priority_ids: list[int] = []
                for block in ordered_blocks:
                    if drop_ref:
                        if block is None or getattr(block, "is_null", False):
                            continue
                        block.ref_cnt -= 1
                        if block.ref_cnt != 0:
                            continue
                    cached = (block.block_hash is not None if native_metadata
                              else block.block_id in self._block_id_to_key)
                    if cached:
                        self._evictable_blocks[block.block_id] = block
                        if evict_first:
                            priority_ids.append(block.block_id)
                        if self._page_eviction is not None:
                            self._page_eviction.add(block.block_id)
                    else:
                        block.reset_hash()
                        uncached_to_free.append(block.block_id)
                for block_id in reversed(priority_ids):
                    self._early_evictions[block_id] = None
                    self._early_evictions.move_to_end(block_id, last=False)
                if uncached_to_free:
                    self._free_block_ids(uncached_to_free)

                if (self.max_cached_blocks >= 0
                        and len(self._evictable_blocks) > self.max_cached_blocks):
                    excess = len(self._evictable_blocks) - self.max_cached_blocks
                    self._evict_blocks_from_pool(excess)
                if getattr(self.kv_cache_manager, "in_shrink", False) is True:
                    # Finished requests may leave whole pages to cached prefixes.
                    self._reclaim_for_shrink()


            def evict_blocks(self, block_ids: set[int]) -> None:
                if not self.enable_prefix_cache:
                    return

                removed = 0
                ids_to_free: list[int] = []
                for bid in block_ids:
                    if not 0 <= bid < self.num_gpu_blocks:
                        continue
                    if self._evict_prefix(bid):
                        removed += 1
                    if self._remove_evictable(bid) is not None:
                        ids_to_free.append(bid)

                if ids_to_free:
                    self._free_block_ids(ids_to_free)
                if removed:
                    logger.debug(f"Evicted {removed} blocks from prefix cache")

            def reset_prefix_cache(self) -> bool:
                if not self.enable_prefix_cache:
                    return True

                # Free all evictable blocks back to kvcached
                if self._evictable_blocks:
                    for block in self._evictable_blocks.values():
                        block.reset_hash()
                    ids_to_free = list(self._evictable_blocks.keys())
                    self._evictable_blocks.clear()
                    self._early_evictions.clear()
                    self._free_block_ids(ids_to_free)

                if self._page_eviction is not None:
                    self._page_eviction.clear()

                self._cached_blocks.clear()
                self._block_id_to_key.clear()
                logger.info("Prefix cache reset")
                return True

            @property
            def _block_allocator(self):
                return self._dense_blocks or self.kv_cache_manager

            def get_num_free_blocks(self) -> int:
                free = self._block_allocator.available_size()
                return free + len(self._evictable_blocks) if self.enable_prefix_cache else free

            def begin_demand_step(self) -> None:
                # vLLM checks the full prompt before allocating. Once a smaller
                # limit has converged, a waiting request can fail that check
                # forever and prevent idle callbacks from applying a raise.
                self.kv_cache_manager.apply_resize_target()
                self.kv_cache_manager.take_step_alloc_blocks()
                if self._dense_blocks is not None:
                    self._dense_blocks.step_blocks = 0

            def post_demand_blocks(self, unfit_blocks: int) -> None:
                # The step's need: what it allocated, including blocks freed
                # by evicting this pool's own prefix cache, plus what did not
                # fit. It forecasts the next step (#585).
                manager = self.kv_cache_manager
                unfit = max(0, unfit_blocks)
                need = manager.take_step_alloc_blocks() + unfit
                if self._dense_blocks is not None:
                    need = self._dense_blocks.missing_pages(self._dense_blocks.step_blocks + unfit)
                    manager.post_demand(manager.dense_demand_pages(need))
                else:
                    manager.post_demand(manager.demand_pages(need))

            def get_usage(self) -> float:
                capacity = self.num_gpu_blocks if self._qsa_allocatable_blocks is None else self._qsa_allocatable_blocks
                return 1.0 - (self.get_num_free_blocks() / capacity)

            def take_events(
                self,
            ) -> list["KVCacheEvent"]:
                return []

        elastic_block_pool_cls: type = ElasticBlockPool
        if native_metadata:
            from kvcached.integration.vllm.native_block_pool import NativeBlockPoolMixin

            elastic_block_pool_cls = type("ElasticBlockPool", (NativeBlockPoolMixin, ElasticBlockPool), {})
        setattr(block_pool_mod, "ElasticBlockPool", elastic_block_pool_cls)
        return True


def _selects_v2_model_runner(vllm_config: Any) -> bool:
    """Whether vLLM will run Model Runner V2 for this config.

    From 0.22 ``VllmConfig.use_v2_model_runner`` also resolves vLLM's default
    choice; older releases only honour ``VLLM_USE_V2_MODEL_RUNNER``.
    """
    selected = getattr(vllm_config, "use_v2_model_runner", None)
    if selected is not None:
        return bool(selected)
    try:
        import vllm.envs as envs

        return bool(getattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False))
    except Exception:
        return False


class EngineCorePatch(VersionAwarePatch, BasePatch):
    """Patch EngineCore initialization, async batch ordering, and shutdown."""

    library = "vllm"
    target_module = "vllm.v1.engine.core"
    target_class = "EngineCore"
    patch_name = "engine_core"

    def apply(self, engine_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        init_patched = self.patch_engine_init(engine_mod)
        lifetime_patched = self.patch_async_batch_lifetime(engine_mod)
        shutdown_patched = self.patch_engine_shutdown(engine_mod)
        return init_patched and lifetime_patched and shutdown_patched

    @version_range(VLLM_ALL_RANGE)
    def patch_engine_init(self, engine_mod: types.ModuleType) -> bool:
        """Patch EngineCore.__init__"""
        EngineCore = self._get_target_class(engine_mod)
        if EngineCore is None:
            return False

        if self._is_already_patched(EngineCore.__init__, "init"):
            self.logger.debug("EngineCore.__init__ already patched")
            return True

        original_init = EngineCore.__init__
        detected_version = self.detected_version
        # With the unified planner every rank, including the scheduler,
        # receives the maximum stage stride for native CPU offload sizing.
        if not hasattr(engine_mod, "plan_kv_cache"):
            from kvcached.integration.vllm.offload_config import patch_offload_initialization

            patch_offload_initialization(EngineCore)

        release = getattr(EngineCore, "release_kv_cache_memory", None)
        if release is not None:
            @wraps(release)
            def release_kv_cache_memory(self, *args, **kwargs):
                if enable_kvcached():
                    raise KVCachedConfigError("Selective KV memory release is not supported with elastic KV backing")
                return release(self, *args, **kwargs)

            setattr(EngineCore, "release_kv_cache_memory", release_kv_cache_memory)

        engine_proc = getattr(engine_mod, "EngineCoreProc", None)
        prepare = getattr(engine_proc, "checkpoint_prepare", None)
        if prepare is not None:
            @wraps(prepare)
            def checkpoint_prepare(self, *args, **kwargs):
                if enable_kvcached():
                    return "Checkpoint preparation is not supported with elastic KV backing"
                return prepare(self, *args, **kwargs)

            setattr(engine_proc, "checkpoint_prepare", checkpoint_prepare)

        if detected_version and VersionRange(VLLM_MRV2_RANGE).contains(detected_version):
            scheduler_config = getattr(engine_mod, "generate_scheduler_kv_cache_config", None)
            unified = hasattr(engine_mod, "plan_kv_cache")
            if unified or scheduler_config is not None:
                if VersionRange(">=0.33.0.dev0").contains(detected_version):
                    from vllm.v1.core import kv_cache_planning as planning
                else:
                    from vllm.v1.core import kv_cache_utils as planning

                block_bytes = getattr(planning, "_get_kv_cache_bytes_per_block", None)
                if block_bytes is not None and not self._is_already_patched(block_bytes, "packed_dsa"):
                    from kvcached.integration.vllm.model_runner_v2 import (
                        with_packed_dsa_block_bytes,
                    )

                    aligned_block_bytes = with_packed_dsa_block_bytes(block_bytes)

                    self._mark_as_patched(aligned_block_bytes, "packed_dsa")
                    planning._get_kv_cache_bytes_per_block = aligned_block_bytes
                entry = "plan_kv_cache" if unified else "get_kv_cache_configs"
                plan = getattr(engine_mod, entry, None)
                initialize = getattr(EngineCore, "_initialize_kv_caches", None)
                if plan is not None and block_bytes is not None and initialize is not None:
                    from kvcached.integration.vllm.model_runner_v2 import (
                        with_pipeline_dsa_geometry,
                        with_pipeline_executor,
                    )

                    setattr(EngineCore, "_initialize_kv_caches", with_pipeline_executor(initialize))
                    plan = with_pipeline_dsa_geometry(plan)
                if unified:
                    from kvcached.integration.vllm.model_runner_v2 import with_scheduler_geometry

                    plan = with_scheduler_geometry(plan)
                if plan is not None:
                    setattr(engine_mod, entry, plan)

            if not unified and scheduler_config is not None:

                native_lifetimes = VersionRange(VLLM_NATIVE_LIFETIME_RANGE).contains(detected_version)

                @wraps(scheduler_config)
                def checked_scheduler_config(kv_cache_configs):
                    if not enable_kvcached() or not kv_cache_configs:
                        return scheduler_config(kv_cache_configs)

                    from kvcached.integration.vllm.model_runner_v2 import (
                        check_worker_geometry,
                        native_block_plan,
                        validate_stage_mappings,
                    )

                    groups = [cfg.kv_cache_groups for cfg in kv_cache_configs]
                    manager_groups = any(hasattr(g, "manager_config") for local in groups for g in local)
                    if manager_groups:
                        check_worker_geometry(kv_cache_configs)

                    # The scheduler keeps rank zero and 0.34 reduces uniform groups
                    # to one layer even on a single GPU. Check every spec first.
                    plan = native_block_plan(groups[0]) if native_lifetimes else ()
                    compatible = bool(plan) and all(native_block_plan(local) == plan for local in groups[1:])
                    if not manager_groups:
                        validate = validate_stage_mappings if compatible else check_worker_geometry
                        validate(kv_cache_configs)

                    config = scheduler_config(kv_cache_configs)
                    if native_lifetimes:
                        config._kvcached_native_workers = len(groups) if compatible else 0
                    return config

                setattr(engine_mod, "generate_scheduler_kv_cache_config", checked_scheduler_config)

        planner = getattr(engine_mod, "get_kv_cache_configs", None)
        if planner is not None and VersionRange(VLLM_MRV2_RANGE).contains(detected_version or "0"):
            from kvcached.integration.vllm.model_runner_v2 import (
                cache_geometry,
                has_qsa_ring,
                validate_qsa_cache_plan,
            )

            @wraps(planner)
            def plan_caches(vllm_config, *args, **kwargs):
                configs = planner(vllm_config, *args, **kwargs)
                if enable_kvcached() and any(has_qsa_ring(config) for config in configs):
                    validate_qsa_cache_plan(vllm_config, configs)
                return configs

            setattr(engine_mod, "get_kv_cache_configs", plan_caches)

        if (planner is not None or hasattr(engine_mod, "plan_kv_cache")) and VersionRange(
                VLLM_MRV2_RANGE).contains(detected_version or "0"):
            from kvcached.integration.vllm.model_runner_v2 import cache_geometry, has_qsa_ring

            report = getattr(engine_mod, "update_kv_cache_capacity", None)
            if report is not None:
                @wraps(report)
                def report_capacity(vllm_config, kv_cache_config):
                    if enable_kvcached() and has_qsa_ring(kv_cache_config):
                        from dataclasses import replace

                        capacity = cache_geometry(kv_cache_config).allocatable_blocks(kv_cache_config.num_blocks)
                        kv_cache_config = replace(kv_cache_config, num_blocks=capacity)
                    return report(vllm_config, kv_cache_config)

                setattr(engine_mod, "update_kv_cache_capacity", report_capacity)


        def _patched_engine_init(self, vllm_config, *args: Any, **kwargs: Any):
            if enable_kvcached():
                parallel_config = vllm_config.parallel_config
                pp_size = int(parallel_config.pipeline_parallel_size)
                if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1 and (
                        pp_size > 1
                        or (detected_version
                            and VersionRange("<0.28.0").contains(detected_version))):
                    # vLLM implements PCP only in Model Runner V2, which
                    # kvcached adapts from 0.28. PCP with PP is not validated.
                    raise KVCachedConfigError(
                        "kvcached supports prefill context parallelism only on vLLM 0.28 or "
                        "newer and without pipeline parallelism; set "
                        "--prefill-context-parallel-size 1 or disable kvcached"
                    )

                # Before 0.29 OffloadingConnector allocates cross-layer KV
                # tensors outside kvcached's VMM path (issue #267); from 0.29
                # its copies need the pins installed below. Reject the rest.
                from kvcached.integration.vllm.offload_pins import check_offloading_config

                check_offloading_config(vllm_config, detected_version)
                # Reject a partial integration before either allocator or the
                # native executor starts. vLLM can select V1 automatically.
                if detected_version and VersionRange(">=0.29.0").contains(detected_version):
                    if not VersionRange(VLLM_MRV2_RANGE).contains(detected_version):
                        raise KVCachedConfigError(
                            f"kvcached has no runner adapter for vLLM {detected_version}; "
                            "use a supported engine version or disable kvcached"
                        )
                    if (VersionRange("<0.34.0.dev0").contains(detected_version)
                            and not vllm_config.use_v2_model_runner):
                        raise KVCachedConfigError(
                            f"kvcached on vLLM {detected_version} requires Model Runner V2, "
                            "but this configuration falls back to the V1 runner; "
                            "use a supported configuration or disable kvcached"
                        )
                    attention_config = getattr(vllm_config, "attention_config", None)
                    if getattr(attention_config, "hisparse_config", None) is not None:
                        # HiSparse allocates its KV tensors through vLLM's own
                        # allocator and pins blocks kvcached cannot release.
                        raise KVCachedConfigError(
                            "kvcached does not support HiSparse; "
                            "remove the HiSparse config or disable kvcached"
                        )
                elif (detected_version and VersionRange("<0.28.0").contains(detected_version)
                        and _selects_v2_model_runner(vllm_config)):
                    # From 0.22 vLLM picks Model Runner V2 by default for many
                    # models; kvcached only adapts it from 0.28. Without an
                    # adapter the workers never create kvcached KV tensors and
                    # the engine dies on its first request.
                    raise KVCachedConfigError(
                        f"kvcached does not support the vLLM {detected_version} Model Runner V2 "
                        "yet; set VLLM_USE_V2_MODEL_RUNNER=0 to use the V1 model runner, "
                        "or disable kvcached"
                    )
                from kvcached.integration.vllm.interfaces import init_kvcached

                if (
                    getattr(parallel_config, "distributed_executor_backend", None)
                    == "external_launcher"
                    and (
                        pp_size > 1
                        or (
                            stage_worker_count(parallel_config) > 1
                            and _should_enable_async_sched(vllm_config)
                        )
                    )
                ):
                    # Each external launcher owns only its local worker. Its
                    # RPC cannot fence every rank reached by the IPC unmap.
                    raise KVCachedConfigError(
                        "kvcached cannot order multi-rank queued KV release with "
                        "external_launcher; use the mp executor or disable kvcached"
                    )
                os.environ["KVCACHED_PP_SIZE"] = str(pp_size)
                replica = _bind_replica(parallel_config)

                # Keep worker ranks local to each PP stage. A negative PP rank
                # marks coordinator operations that must reach every stage.
                init_kvcached(
                    tp_rank=0,
                    world_size=stage_worker_count(parallel_config),
                    pp_rank=-1 if pp_size > 1 else 0,
                    is_worker=False,
                    async_sched=_should_enable_async_sched(vllm_config),
                    **replica,
                )
            result = original_init(self, vllm_config, *args, **kwargs)
            if enable_kvcached():
                from kvcached.runtime_control import initialize_runtime_controls

                self._kvcached_control_managers = initialize_runtime_controls("vllm")
                self._kvcached_install_ordered_unmap()
                primary = _get_vllm_kv_cache_manager(self)
                for manager in self._kvcached_control_managers:
                    if primary is not None and manager is not primary:
                        manager.defer_physical_release = primary.defer_physical_release
                        if hasattr(primary, "physical_release_barrier"):
                            manager.physical_release_barrier = primary.physical_release_barrier
                from kvcached.integration.vllm.offload_pins import install_offload_copy_pins

                install_offload_copy_pins(self, primary)
                self._kvcached_start_limit_watch()
            return result

        patch_logger = self.logger

        def _kvcached_install_ordered_unmap(self) -> None:
            manager = _get_vllm_kv_cache_manager(self)
            if manager is None:
                return
            # PP can queue batches without async scheduling, while a single
            # synchronous batch has no later queued work to fence. Use the
            # initialized executor queue, not the scheduler flag, as authority.
            manager.defer_physical_release = getattr(self, "batch_queue", None) is not None
            if not manager.defer_physical_release:
                return
            executor = getattr(self, "model_executor", None)
            collective_rpc = getattr(executor, "collective_rpc", None)
            if not callable(collective_rpc):
                raise RuntimeError(
                    "Cannot install ordered KVCached unmap without the vLLM "
                    "worker collective RPC"
                )

            parallel_config = self.vllm_config.parallel_config
            configured_workers = stage_worker_count(parallel_config) * int(
                parallel_config.pipeline_parallel_size
            )
            expected_workers = int(
                getattr(executor, "world_size", configured_workers)
            )

            def physical_release_barrier() -> None:
                responses = collective_rpc(
                    _worker_physical_release_barrier,
                    args=(),
                )
                if len(responses) != expected_workers or not all(responses):
                    raise RuntimeError(
                        "KV release barrier failed on one or more vLLM workers: "
                        f"expected={expected_workers}, responses={responses}"
                    )

            # Only the engine's retired-page drain may submit worker RPCs.
            # Keep the allocator's transactional IPC callback for unmap, including
            # background trimming, rather than replacing it with worker RPCs.
            manager.physical_release_barrier = physical_release_barrier
            patch_logger.info(
                "Installed physical release barrier for %d vLLM workers",
                expected_workers,
            )

        def _kvcached_start_limit_watch(self) -> None:
            """Apply lowered limits while the engine is idle.

            `kvctl limit` and set_memory_limit() only record a limit; the next
            allocation applies it and evicts cached prefixes. An idle engine
            never allocates, so wake its input loop instead: idle-state
            callbacks run on the engine thread, the only thread that may
            change the block pool.
            """
            managers = getattr(self, "_kvcached_control_managers", ())
            callbacks = getattr(self, "_idle_state_callbacks", None)
            if not managers or not isinstance(callbacks, list):
                return
            try:
                from vllm.v1.engine import EngineCoreRequestType
            except ImportError:
                return
            # Older engines have no WAKEUP. An empty abort only unblocks the
            # input queue; it leaves requests untouched and runs idle callbacks.
            wakeup: tuple[EngineCoreRequestType, list[str] | None] = (
                (EngineCoreRequestType.WAKEUP, None)
                if hasattr(EngineCoreRequestType, "WAKEUP")
                else (EngineCoreRequestType.ABORT, []))

            def apply_limit(engine_core: Any) -> None:
                _apply_prefix_cache_retention_update(_read_prefix_cache_retention_update(throttle=True))
                for manager in managers:
                    manager.apply_resize_target()
                    manager.reclaim_for_shrink()
                    reclaim = getattr(manager, "reclaim_for_priority", None)
                    if reclaim is not None:
                        # An idle engine holds no running requests; its empty
                        # pages and cache go to a higher priority (#585). The
                        # last step posted its levels before its last requests
                        # finished, so post them again first.
                        try:
                            manager.post_reclaimable_levels()
                            reclaim()
                        except Exception as error:
                            patch_logger.warning(
                                "Could not release KV memory for a higher "
                                "priority: %s", error)
                    _release_retired_pages_if_idle(engine_core, manager)
                    if reclaim is not None:
                        # Retired pages are unmapped now; an idle engine posts
                        # no more steps, so stop counting them as releasing.
                        try:
                            manager.post_reclaimable_levels()
                        except Exception as error:
                            patch_logger.warning(
                                "Could not post KV reclaimable levels: %s", error)
                _publish_kv_cache_events_if_idle(engine_core)

            stop = threading.Event()

            def watch() -> None:
                # Read ledger metadata here; physical work stays on the engine.
                from kvcached import _C  # type: ignore[attr-defined]

                reclaiming = False
                # An idle engine releases one step of a higher priority's
                # demand per wakeup, so poll faster while one asks.
                while not stop.wait(0.05 if reclaiming else 0.2):
                    pending = reclaiming = False
                    try:
                        pending = _read_prefix_cache_retention_update() is not None
                        for manager in managers:
                            runtime = manager._runtime_control
                            states = [_C.query_instance_control(source["gpu"], source["instance"],
                                                               source["pool_slot"])
                                      for source in runtime.sources]
                            pending |= any(state["published"] and
                                           state["convergence"] == "pending" for state in states)
                            # A higher priority asks this instance for memory.
                            reclaiming |= any(state.get("reclaim_bytes", 0)
                                              for state in states)
                        pending |= reclaiming
                    except (RuntimeError, OSError):
                        # Engine-side polling surfaces participant failures.
                        pending = True
                    if not pending:
                        continue
                    input_queue = getattr(self, "input_queue", None)
                    if input_queue is None:
                        continue
                    if apply_limit not in callbacks:
                        callbacks.append(apply_limit)
                        input_queue.put_nowait(wakeup)

            thread = threading.Thread(target=watch, name="kvcached-limit-watch", daemon=True)
            self._kvcached_limit_watch = (stop, thread)
            thread.start()

        generate = getattr(engine_mod, "generate_scheduler_kv_cache_config", None)
        if generate is not None and detected_version and VersionRange(VLLM_DENSE_DSA_RANGE).contains(detected_version):
            @wraps(generate)
            def generate_with_dense_layout(kv_cache_configs):
                config = generate(kv_cache_configs)
                if enable_kvcached():
                    from kvcached.integration.vllm.dense_dsa import scheduler_layout

                    layout = scheduler_layout(kv_cache_configs)
                    if layout is not None:
                        config._kvcached_dense_layout = layout
                return config

            setattr(engine_mod, "generate_scheduler_kv_cache_config", generate_with_dense_layout)

        self._mark_as_patched(_patched_engine_init, "init")
        EngineCore.__init__ = _patched_engine_init  # type: ignore[assignment]
        EngineCore._kvcached_install_ordered_unmap = _kvcached_install_ordered_unmap
        EngineCore._kvcached_start_limit_watch = _kvcached_start_limit_watch

        def wrap_step(
            original: Callable[..., Any], *, reclaim_after_step: bool
        ) -> Callable[..., Any]:
            @wraps(original)
            def wrapped(engine_self: Any, *args: Any, **kwargs: Any) -> Any:
                if enable_kvcached():
                    _apply_prefix_cache_retention_update(_read_prefix_cache_retention_update(throttle=True))
                result = original(engine_self, *args, **kwargs)
                if reclaim_after_step:
                    _reclaim_worker_cache_if_needed(engine_self)
                return result

            return wrapped

        for name in ("step", "step_with_batch_queue"):
            original_step = getattr(EngineCore, name, None)
            marker = "__kvcached_prefix_retention_step__"
            if original_step is None or self._is_already_patched(original_step, marker):
                continue

            wrapped_step = wrap_step(
                original_step, reclaim_after_step=(name == "step")
            )
            self._mark_as_patched(wrapped_step, marker)
            setattr(EngineCore, name, wrapped_step)
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_async_batch_lifetime(self, engine_mod: types.ModuleType) -> bool:
        """Order physical page release after prior async worker batches."""
        EngineCore = self._get_target_class(engine_mod)
        if EngineCore is None:
            return False

        original_step = getattr(EngineCore, "step_with_batch_queue", None)
        if original_step is None:
            return True
        if self._is_already_patched(original_step, "async_batch_lifetime"):
            self.logger.debug("EngineCore.step_with_batch_queue already patched")
            return True

        def _patched_step_with_batch_queue(self, *args: Any, **kwargs: Any):
            manager = _get_vllm_kv_cache_manager(self)
            if manager is None or not getattr(manager, "defer_physical_release", False):
                result = original_step(self, *args, **kwargs)
                _reclaim_worker_cache_if_needed(self)
                return result

            result = original_step(self, *args, **kwargs)
            # With overlapping requests vLLM 0.36 can defer sampling across
            # queue steps. Keep retirements pending until sampling is submitted.
            if getattr(self, "deferred_step", None) is not None:
                return result
            # The manager drains only pending retirements, after every worker
            # has crossed the ordered barrier; no batch countdown is needed.
            marker = manager.capture_physical_release_marker()
            manager.release_retired_pages_through(marker)
            _reclaim_worker_cache_if_needed(self)
            return result

        self._mark_as_patched(
            _patched_step_with_batch_queue, "async_batch_lifetime"
        )
        EngineCore.step_with_batch_queue = _patched_step_with_batch_queue

        # vLLM 0.27+ can abort requests outside step_with_batch_queue.
        # There may be no next step to drain retired pages. The engine
        # thread only runs idle callbacks after recovery has resumed it.
        sentinel = getattr(engine_mod, "EngineCoreSentinel", None)
        on_fault = getattr(sentinel, "on_fault", None)
        if sentinel is not None and on_fault is not None and not self._is_already_patched(on_fault):

            @wraps(on_fault)
            def _patched_on_fault(self, *args: Any, **kwargs: Any) -> Any:
                result = on_fault(self, *args, **kwargs)
                engine = self.engine
                if (getattr(engine, "_kvcached_control_managers", ())
                        and engine.batch_queue is not None):
                    callbacks = engine._idle_state_callbacks
                    if _release_after_recovery not in callbacks:
                        callbacks.append(_release_after_recovery)
                return result

            self._mark_as_patched(_patched_on_fault)
            sentinel.on_fault = _patched_on_fault

        original_reset = getattr(EngineCore, "reset_prefix_cache", None)
        if original_reset is not None:

            def _patched_reset_prefix_cache(self, *args: Any, **kwargs: Any):
                result = original_reset(self, *args, **kwargs)
                manager = _get_vllm_kv_cache_manager(self)
                if manager is not None:
                    # Idle control operations have no subsequent batch step to
                    # drain retirements. Busy engines drain at the next step.
                    _release_retired_pages_if_idle(self, manager)
                    _publish_kv_cache_events_if_idle(self)
                return result

            self._mark_as_patched(_patched_reset_prefix_cache, "async_batch_lifetime")
            EngineCore.reset_prefix_cache = _patched_reset_prefix_cache
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_engine_shutdown(self, engine_mod: types.ModuleType) -> bool:
        """Release kvcached resources after the engine's own teardown.

        Stop the limit reader before releasing the allocator it accesses.
        Tracker teardown closes usage descriptors; control files remain for
        explicit deletion after their last user exits.
        """
        EngineCore = self._get_target_class(engine_mod)
        if EngineCore is None:
            return False

        original_shutdown = getattr(EngineCore, "shutdown", None)
        if original_shutdown is None:
            self.logger.warning(
                "EngineCore.shutdown not found; kvcached state is not released on engine exit")
            return True

        if self._is_already_patched(original_shutdown, "shutdown"):
            self.logger.debug("EngineCore.shutdown already patched")
            return True

        logger = self.logger  # Capture logger in closure

        def _patched_engine_shutdown(self, *args: Any, **kwargs: Any):
            try:
                return original_shutdown(self, *args, **kwargs)
            finally:
                limit_watch = getattr(self, "_kvcached_limit_watch", None)
                if limit_watch is not None:
                    # It reads the page allocator, which shutdown_kvcached() frees.
                    stop, thread = limit_watch
                    stop.set()
                    thread.join(timeout=5)
                if enable_kvcached():
                    try:
                        from kvcached.integration.vllm.interfaces import shutdown_kvcached

                        shutdown_kvcached()
                    except Exception as e:
                        logger.warning("Failed to shut down kvcached: %s", e)

        self._mark_as_patched(_patched_engine_shutdown, "shutdown")
        EngineCore.shutdown = _patched_engine_shutdown  # type: ignore[assignment]
        return True


def _client_engine_processes(client: Any) -> tuple[Any, ...]:
    """Capture engine processes owned by this MPClient before teardown.

    Multi-frontend clients have no engine_manager and must not claim the
    supervisor's workers or sockets. Older versions expose proc_handle through
    core_engines. Unknown ownership shapes conservatively return no processes.
    """
    resources = getattr(client, "resources", None)
    if resources is None:
        return ()
    manager = getattr(resources, "engine_manager", None)
    if manager is not None:
        return tuple(getattr(manager, "processes", ()) or ())
    core_engines = getattr(resources, "core_engines", None) or ()
    return tuple(engine.proc_handle for engine in core_engines
                 if getattr(engine, "proc_handle", None) is not None)


def _capture_engine_resources(owner: Any, processes: tuple[Any, ...],
                            parallel_config: Any = None) -> None:
    """Remember worker/socket ownership at readiness, never control files.

    Keep the existing hook boundary for #543 and owner SIGTERM. Control lifetime
    is now entirely tracker-owned; no identity fd or per-engine unlink remains.
    """
    if not enable_kvcached() or hasattr(owner, "_kvcached_owner_captured"):
        return
    owner._kvcached_owner_captured = False
    owner._kvcached_engine_processes = processes
    owner._kvcached_worker_sockets = None
    try:
        if not processes or any(process.exitcode is not None for process in processes):
            return
        owner._kvcached_owner_captured = True
        from kvcached.utils import register_owner_sigterm_cleanup
        shutdown = getattr(owner, "shutdown", None)
        if getattr(shutdown, "__self__", None) is owner:
            register_owner_sigterm_cleanup(shutdown)
    except Exception as error:
        logger.warning("Cannot remember engine ownership: %s", error)
        return
    # Socket discovery is best effort; it must not disable child shutdown on
    # SIGTERM when a directory is missing or its identity cannot be captured.
    try:
        directories = getattr(owner, "_kvcached_headless_socket_dir", None)
        if directories is None:
            sockets = _capture_worker_sockets(parallel_config)
        else:
            from kvcached.utils import WorkerSocketCleanup
            sockets = WorkerSocketCleanup.for_paths(
                _owned_worker_paths(parallel_config, directories))
        if all(process.exitcode is None for process in processes):
            owner._kvcached_worker_sockets = sockets
    except Exception as error:
        logger.warning("Cannot remember worker socket ownership: %s", error)


def _worker_socket_dirs(parallel_config: Any) -> tuple[str, ...]:
    from kvcached.utils import DEFAULT_IPC_NAME, get_tp_socket_dir

    start = getattr(parallel_config, "data_parallel_rank", 0)
    count = getattr(parallel_config, "data_parallel_size_local", 1)
    return tuple(get_tp_socket_dir(_replica_name(DEFAULT_IPC_NAME, index))
                 for index in range(start, start + count))


def _owned_worker_paths(parallel_config: Any, directories: tuple[str, ...]) -> list[str]:
    from kvcached.utils import get_tp_worker_socket_path

    return [get_tp_worker_socket_path(path, rank, pp_rank)
            for path in directories
            for pp_rank in range(max(int(parallel_config.pipeline_parallel_size), 1))
            for rank in range(max(stage_worker_count(parallel_config), 1))]


def _capture_worker_sockets(parallel_config: Any) -> Any:
    """Remember the ready deployment's worker sockets, w<rank>.sock for its
    workers in each PP stage directory; None without a parallel config."""
    if parallel_config is None:
        return None
    from kvcached.utils import WorkerSocketCleanup

    return WorkerSocketCleanup.for_paths(
        _owned_worker_paths(parallel_config, _worker_socket_dirs(parallel_config)))


def _cleanup_stopped_engine_sockets(processes: tuple[Any, ...],
                                   sockets: Any = None) -> None:
    """A shutdown return (or exception) does not prove the engines stopped.

    Once confirmed, remove only the remembered unused worker sockets (#510).
    An engine-exit record is no longer used to unlink control segments."""
    try:
        # vLLM can return immediately after SIGKILL without reaping children.
        # Bound the extra wait across the whole group, including error paths.
        deadline = time.monotonic() + 1.0
        for process in processes:
            if process.exitcode is None:
                process.join(timeout=max(0.0, deadline - time.monotonic()))
        if not processes or any(
                not isinstance(process.exitcode, int) for process in processes):
            logger.warning("Keeping worker sockets: engine exit is unconfirmed")
            return
    except Exception as e:
        logger.warning("Keeping worker sockets: cannot check engine exit: %s", e)
        return
    if sockets is None:
        return
    try:
        sockets.unlink()
    except Exception as e:
        logger.warning("Failed to remove the worker socket directory: %s", e)


def _stop_headless_socket_watch(manager: Any) -> None:
    watch = getattr(manager, "_kvcached_socket_watch", None)
    if watch is None:
        return
    try:
        stop, thread = watch
        stop.set()
        thread.join(timeout=1.0)
        if thread.is_alive():
            logger.warning("Socket identity capture is still stopping; "
                           "parent cleanup may require a retry")
    except Exception as e:
        logger.warning("Failed to stop socket identity capture: %s", e)


class MPClientPatch(VersionAwarePatch, BasePatch):
    """Preserve owner shutdown and clean up sockets after confirmed worker exit."""

    library = "vllm"
    target_module = "vllm.v1.engine.core_client"
    target_class = "MPClient"
    patch_name = "mp_client"

    def apply(self, client_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        return self.patch_client_shutdown(client_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_client_shutdown(self, client_mod: types.ModuleType) -> bool:
        """Retain worker ownership at readiness and verify exits before socket cleanup.

        A client reuses its supervisor's capture when available. Frontends that
        own no engine processes cannot delete shared worker sockets. Captured
        ownership survives teardown clearing vLLM resource fields.
        """
        MPClient = self._get_target_class(client_mod)
        if MPClient is None:
            return False

        original_shutdown = getattr(MPClient, "shutdown", None)
        if original_shutdown is None:
            self.logger.warning(
                "MPClient.shutdown not found; worker socket cleanup unavailable")
            return True

        if self._is_already_patched(original_shutdown, "shutdown"):
            self.logger.debug("MPClient.shutdown already patched")
            return True

        original_init = MPClient.__init__

        @wraps(original_init)
        def _patched_client_init(self, *args: Any, **kwargs: Any):
            original_init(self, *args, **kwargs)
            manager = getattr(getattr(self, "resources", None), "engine_manager", None)
            if manager is not None and hasattr(manager, "_kvcached_owner_captured"):
                self._kvcached_owner_captured = manager._kvcached_owner_captured
                self._kvcached_engine_processes = manager._kvcached_engine_processes
                self._kvcached_worker_sockets = getattr(manager, "_kvcached_worker_sockets", None)
            else:
                parallel_config = getattr(getattr(self, "vllm_config", None),
                                          "parallel_config", None)
                _capture_engine_resources(self, _client_engine_processes(self), parallel_config)

        def _patched_client_shutdown(self, *args: Any, **kwargs: Any):
            captured = getattr(self, "_kvcached_owner_captured", False) if enable_kvcached() else False
            try:
                return original_shutdown(self, *args, **kwargs)
            finally:
                if captured:
                    _cleanup_stopped_engine_sockets(
                        self._kvcached_engine_processes,
                        getattr(self, "_kvcached_worker_sockets", None))

        self._mark_as_patched(_patched_client_shutdown, "shutdown")
        MPClient.__init__ = _patched_client_init  # type: ignore[assignment]
        MPClient.shutdown = _patched_client_shutdown  # type: ignore[assignment]
        return True


class CoreEngineProcManagerPatch(VersionAwarePatch, BasePatch):
    """Preserve supervisor shutdown and cleanup of its stopped workers' sockets."""

    library = "vllm"
    target_module = "vllm.v1.engine.utils"
    target_class = "CoreEngineProcManager"
    patch_name = "core_engine_proc_manager"

    def apply(self, utils_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        return self.patch_manager_shutdown(utils_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_manager_shutdown(self, utils_mod: types.ModuleType) -> bool:
        """Capture supervisor worker ownership at the READY boundary.

        Multi-frontend and headless deployments have no owning MPClient. Their
        manager must confirm engine exit before removing captured sockets.
        Headless has no parent READY handshake: its existing startup observer
        captures newly created sockets only when the directory was absent at
        construction and every owned engine is still live.
        """
        CoreEngineProcManager = self._get_target_class(utils_mod)
        if CoreEngineProcManager is None:
            return False

        original_shutdown = getattr(CoreEngineProcManager, "shutdown", None)
        if original_shutdown is None:
            self.logger.warning(
                "CoreEngineProcManager.shutdown not found; worker socket cleanup unavailable")
            return True

        if self._is_already_patched(original_shutdown, "shutdown"):
            self.logger.debug("CoreEngineProcManager.shutdown already patched")
            return True

        logger = self.logger  # Capture logger in closure

        original_init = CoreEngineProcManager.__init__
        init_signature = inspect.signature(original_init)
        spawn_lock = threading.RLock()

        @wraps(original_init)
        def _patched_manager_init(self, *args: Any, **kwargs: Any):
            self._kvcached_headless_socket_dir = None
            self._kvcached_parallel_config = None
            if enable_kvcached():
                try:
                    arguments = init_signature.bind(self, *args, **kwargs).arguments
                    self._kvcached_parallel_config = getattr(
                        arguments.get("vllm_config"), "parallel_config", None)
                    if arguments.get("local_client") is False:
                        # A pre-existing socket directory cannot be adopted by a
                        # new headless owner. Preserve its conservative fallback.
                        paths = _worker_socket_dirs(self._kvcached_parallel_config)
                        self._kvcached_headless_socket_dir = tuple(
                            path for path in paths if not os.path.exists(path))
                except Exception as e:
                    logger.warning("Cannot prepare headless socket capture: %s", e)
            config = self._kvcached_parallel_config
            if not (getattr(config, "data_parallel_size", 1) > 1
                    or getattr(config, "data_parallel_size_local", 1) > 1
                    or getattr(config, "data_parallel_rank", 0)):
                return original_init(self, *args, **kwargs)

            # A late-spawned core must not probe again after replica zero has
            # created its segment. All cores need the supervisor's base name.
            from kvcached.utils import DEFAULT_IPC_NAME
            with spawn_lock:
                previous = os.environ.get("KVCACHED_IPC_NAME")
                if previous:
                    return original_init(self, *args, **kwargs)
                os.environ["KVCACHED_IPC_NAME"] = DEFAULT_IPC_NAME
                try:
                    return original_init(self, *args, **kwargs)
                finally:
                    if previous is None:
                        os.environ.pop("KVCACHED_IPC_NAME", None)
                    else:
                        os.environ["KVCACHED_IPC_NAME"] = previous

        original_monitor = getattr(CoreEngineProcManager, "monitor_engine_liveness", None)
        if original_monitor is not None:
            @wraps(original_monitor)
            def _patched_monitor(self, *args: Any, **kwargs: Any):
                # Headless identity capture runs on its existing observer thread,
                # which cannot install Python signal handlers. Register the real
                # owner here on the caller's main thread before blocking. This
                # only arranges child shutdown; unlink still requires the separate
                # successful identity capture and confirmed child exits.
                if enable_kvcached() and getattr(self, "processes", None):
                    from kvcached.utils import register_owner_sigterm_cleanup

                    register_owner_sigterm_cleanup(self.shutdown)
                directories = getattr(self, "_kvcached_headless_socket_dir", None)
                if directories and not hasattr(self, "_kvcached_owner_captured"):
                    stop = threading.Event()
                    processes = tuple(self.processes)

                    def capture_when_created():
                        try:
                            while not stop.is_set():
                                if not processes or any(p.exitcode is not None for p in processes):
                                    return
                                config = getattr(self, "_kvcached_parallel_config", None)
                                paths = [] if config is None else _owned_worker_paths(config, directories)
                                if paths and all(os.path.exists(item) for item in paths):
                                    _capture_engine_resources(
                                        self, processes, self._kvcached_parallel_config)
                                    return
                                stop.wait(0.05)
                        except Exception as e:
                            logger.warning("Headless socket identity capture failed: %s", e)

                    thread = threading.Thread(target=capture_when_created,
                                              name="kvcached-socket-owner", daemon=True)
                    try:
                        thread.start()
                        self._kvcached_socket_watch = (stop, thread)
                    except Exception as e:
                        logger.warning("Cannot start headless socket identity capture: %s", e)
                try:
                    return original_monitor(self, *args, **kwargs)
                finally:
                    _stop_headless_socket_watch(self)

            CoreEngineProcManager.monitor_engine_liveness = _patched_monitor

        original_wait = getattr(utils_mod, "wait_for_engine_startup", None)
        if original_wait is not None:
            signature = inspect.signature(original_wait)

            @wraps(original_wait)
            def _patched_wait(*args: Any, **kwargs: Any):
                result = original_wait(*args, **kwargs)
                try:
                    arguments = signature.bind(*args, **kwargs).arguments
                    manager = arguments.get("proc_manager")
                    if manager is None:
                        manager = getattr(arguments.get("launch"), "engine_manager", None)
                    if isinstance(manager, CoreEngineProcManager):
                        _capture_engine_resources(
                            manager, tuple(manager.processes),
                            getattr(manager, "_kvcached_parallel_config", None))
                except Exception as e:
                    logger.warning("Cannot retain startup socket identity: %s", e)
                return result

            setattr(utils_mod, "wait_for_engine_startup", _patched_wait)
        else:
            logger.warning("wait_for_engine_startup not found; READY-based socket capture disabled")

        def _patched_manager_shutdown(self, *args: Any, **kwargs: Any):
            _stop_headless_socket_watch(self)
            captured = getattr(self, "_kvcached_owner_captured", False) if enable_kvcached() else False
            try:
                return original_shutdown(self, *args, **kwargs)
            finally:
                if captured:
                    _cleanup_stopped_engine_sockets(
                        self._kvcached_engine_processes,
                        getattr(self, "_kvcached_worker_sockets", None))

        self._mark_as_patched(_patched_manager_shutdown, "shutdown")
        CoreEngineProcManager.__init__ = _patched_manager_init
        CoreEngineProcManager.shutdown = _patched_manager_shutdown  # type: ignore[assignment]
        return True


class KVCacheCoordinatorPatch(VersionAwarePatch, BasePatch):
    """Patch KVCacheCoordinator to use ElasticBlockPool"""

    library = "vllm"
    target_module = "vllm.v1.core.kv_cache_coordinator"
    target_class = "KVCacheCoordinator"
    patch_name = "kv_cache_coordinator"

    def apply(self, kvcoord_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        return self.patch_coordinator(kvcoord_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_coordinator(self, kvcoord_mod: types.ModuleType) -> bool:
        """Patch KVCacheCoordinator"""
        KVCacheCoordinator = self._get_target_class(kvcoord_mod)
        if KVCacheCoordinator is None:
            return False

        if self._is_already_patched(KVCacheCoordinator.__init__, "init"):
            self.logger.debug("KVCacheCoordinator.__init__ already patched")
            return True

        original_init = KVCacheCoordinator.__init__
        logger = self.logger  # Capture logger in closure
        native_lifetimes = bool(
            self.detected_version
            and VersionRange(VLLM_NATIVE_LIFETIME_RANGE).contains(self.detected_version)
        )
        use_mrv2_geometry = bool(
            self.detected_version
            and VersionRange(VLLM_MRV2_RANGE).contains(self.detected_version)
        )

        def _patched_init(self, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)

            if not enable_kvcached():
                return

            try:
                self._setup_kvcached_coordinator()
            except (KVCachedConfigError, RuntimeError):
                # User-fixable misconfiguration (e.g. KV block larger than the
                # page size), or a broken kvcached invariant such as
                # get_world_size() finding kvcached uninitialized. Abort loudly
                # instead of silently disabling kvcached and falling back to
                # vanilla allocation: a half-applied coordinator patch changes
                # KV behaviour while leaving only a warning in the log.
                raise
            except Exception as e:
                logger.warning("Failed to patch kv_cache_coordinator: %s", e)
                return

        def _setup_kvcached_coordinator(self) -> None:
            native_pool = getattr(self, "block_pool", None)
            enable_kv_cache_events = bool(
                getattr(native_pool, "enable_kv_cache_events", False))
            # vLLM 0.30 keeps the flag only on the native block pool.
            enable_caching = getattr(self, "enable_caching", None)
            if enable_caching is None:
                enable_caching = bool(getattr(
                    getattr(self, "block_pool", None), "enable_caching", False))
            if enable_caching:
                logger.info("Prefix caching enabled for kvcached")

            kv_cache_config = getattr(self, "kv_cache_config")
            geometry = None
            groups: Sequence[Any] = getattr(kv_cache_config, "kv_cache_groups", ()) or ()
            retention_groups = _count_prefix_cacheable_groups(groups)
            dense_layout = getattr(kv_cache_config, "_kvcached_dense_layout", None)
            if dense_layout is not None:
                block_size = dense_layout.block_size
                cell_size = dense_layout.page_size
                num_kv_buffers = group_size = 1
            elif use_mrv2_geometry:
                from kvcached.integration.vllm.model_runner_v2 import cache_geometry

                geometry = cache_geometry(kv_cache_config)
                block_size = geometry.block_size
                cell_size = geometry.cell_size
                num_kv_buffers = 1
                group_size = geometry.num_pools
            else:
                _validate_kv_cache_groups(kv_cache_config)
                first_attn_group = _get_first_attention_group(kv_cache_config)
                if first_attn_group is None:
                    raise RuntimeError(
                        "kvcached is enabled but the KV cache config contains no "
                        "attention groups; nothing to manage."
                    )
                kv_cache_spec = first_attn_group.kv_cache_spec
                block_size = kv_cache_spec.block_size
                attention_type = _infer_attention_type(kv_cache_config)
                cell_size, num_kv_buffers = _get_kv_cache_params(
                    kv_cache_spec, block_size, attention_type=attention_type)
                group_size = _get_group_size(kv_cache_config)

            hash_block_size = _get_native_hash_block_size(
                getattr(self, "block_pool", None),
            )

            from kvcached.integration.vllm import interfaces as kvi

            # EngineCore records the stage's worker count before constructing this
            # coordinator. parallel_state is not authoritative here: depending
            # on startup timing it can either raise or still report world size 1.
            tp_size = int(kvi.get_world_size())

            vllm_config = getattr(self, "vllm_config", None)
            parallel_config = getattr(vllm_config, "parallel_config", None)
            pp_size = int(
                getattr(parallel_config, "pipeline_parallel_size", 0)
                or os.getenv("KVCACHED_PP_SIZE", "1")
                or "1"
            )

            # Keep world_size equal to the TP x PCP width of one stage and fan
            # coordinator operations out through the PP-specific socket paths.
            kvi.init_kvcached(
                tp_rank=0,
                world_size=tp_size,
                pp_rank=-1 if pp_size > 1 else 0,
                is_worker=False,
                async_sched=_should_enable_async_sched(vllm_config),
            )

            # Import ElasticBlockPool from the patched module
            import importlib

            block_pool_mod = importlib.import_module("vllm.v1.core.block_pool")
            ElasticBlockPool = getattr(block_pool_mod, "ElasticBlockPool")

            # One scheduler owns the IDs. The existing map transaction covers
            # every TP rank in each stage before the queue hands out blocks.
            workers = getattr(kv_cache_config, "_kvcached_native_workers", 1)
            if native_lifetimes and workers == tp_size * pp_size:
                from kvcached.integration.vllm.model_runner_v2 import native_block_plan
                from kvcached.integration.vllm.native_block_pool import native_lifetime_pool

                # On 0.34 the registry can override the manager for a built-in spec.
                plan = native_block_plan(groups)
                if plan and tuple(type(m) for m in self.single_type_managers) == tuple(cls for cls, _ in plan):
                    ElasticBlockPool = native_lifetime_pool(ElasticBlockPool, block_pool_mod.BlockPool)
                    logger.info("Using native vLLM block lifetimes for %d groups (TP=%d, PP=%d)",
                                len(plan), tp_size, pp_size)

            self.block_pool = ElasticBlockPool(
                kv_cache_config.num_blocks,
                block_size,
                cell_size=cell_size,
                num_layers=group_size,
                enable_caching=enable_caching,
                enable_kv_cache_events=enable_kv_cache_events,
                num_kv_buffers=num_kv_buffers,
                max_cached_blocks=_get_max_cached_blocks(block_size, retention_groups),
                hash_block_size=hash_block_size,
                num_hash_lookahead_tokens=getattr(native_pool, "num_hash_lookahead_tokens", 0),
                num_kv_cache_groups=retention_groups,
                mrv2_geometry=geometry,
                **({"dense_layout": dense_layout} if dense_layout is not None else {}),
            )
            for manager in self.single_type_managers:
                manager.block_pool = self.block_pool
                manager._null_block = self.block_pool.null_block

        # Add helper methods to the instance
        KVCacheCoordinator._setup_kvcached_coordinator = _setup_kvcached_coordinator

        self._mark_as_patched(_patched_init, "init")
        KVCacheCoordinator.__init__ = _patched_init  # type: ignore[assignment]
        return True


class GPUModelRunnerPatch(VersionAwarePatch, BasePatch):
    """Patch GPUModelRunner for kvcached integration"""

    library = "vllm"
    target_module = "vllm.v1.worker.gpu_model_runner"
    target_class = "GPUModelRunner"
    patch_name = "gpu_model_runner"

    def apply(self, gpumr_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        GPUModelRunner = self._get_target_class(gpumr_mod)
        if GPUModelRunner is None:
            return False

        # Apply all applicable version-specific patches
        success = self.patch_block_copy(gpumr_mod)

        # Execute all applicable methods for this version
        for method in self.applicable_methods:
            try:
                method_success = method(GPUModelRunner)
                success &= method_success
                if method_success:
                    self.logger.debug(f"Applied {method.__name__}")
                else:
                    self.logger.warning(f"Failed to apply {method.__name__}")
            except Exception as e:
                self.logger.error(f"Error applying {method.__name__}: {e}")
                success = False

        return success

    def patch_block_copy(self, gpumr_mod: types.ModuleType) -> bool:
        """Use the runner's logical copy views for in-place block copies."""
        if not VersionRange(">=0.26.0").contains(self.detected_version or "0"):
            return True
        original = getattr(gpumr_mod, "copy_kv_cache_blocks_inplace", None)
        if original is None or self._is_already_patched(original, "block_copy"):
            return True

        def _patched_copy(kv_caches, num_blocks, block_copies):
            if not enable_kvcached():
                return original(kv_caches, num_blocks, block_copies)
            from kvcached.integration.vllm.interfaces import _copy_kv_cache_blocks

            return _copy_kv_cache_blocks(kv_caches, num_blocks, block_copies)

        self._mark_as_patched(_patched_copy, "block_copy")
        setattr(gpumr_mod, "copy_kv_cache_blocks_inplace", _patched_copy)
        return True

    @version_range(">=0.25.0,<0.26.0.dev0")
    def patch_dense_fp8_spec(self, GPUModelRunner) -> bool:
        original = GPUModelRunner.get_kv_cache_spec
        if self._is_already_patched(original, "dense_fp8_spec"):
            return True

        @wraps(original)
        def get_specs(runner):
            specs = original(runner)
            if enable_kvcached():
                from kvcached.integration.vllm.dense_dsa import normalize_fp8_specs_025

                normalize_fp8_specs_025(specs)
            return specs

        self._mark_as_patched(get_specs, "dense_fp8_spec")
        GPUModelRunner.get_kv_cache_spec = get_specs
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_model_runner_init(self, GPUModelRunner) -> bool:
        """Patch __init__ to initialize kvcached in workers if enabled"""
        if self._is_already_patched(GPUModelRunner.__init__, "init"):
            return True

        original_init = GPUModelRunner.__init__
        logger = self.logger  # Capture logger in closure

        def _patched_mr_init(self, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)

            if not enable_kvcached():
                return

            device_str = _worker_device(self)
            try:
                self._init_kvcached(device_str)
            except Exception as e:
                logger.warning("Failed to initialize kvcached, disabling: %s", e)

        def _init_kvcached(self, device_str: str) -> None:
            # Get TP rank/size: these are always available at model runner init time.
            try:
                from vllm.distributed.parallel_state import (
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )
                tp_rank = int(get_tensor_model_parallel_rank())
                tp_size = int(get_tensor_model_parallel_world_size())
            except (ImportError, AttributeError):
                tp_rank, tp_size = 0, 1

            # Try to get PP rank; it may not be available if PP process groups
            # initialise later, so default to 0 (works for PP=1 and PP stage 0).
            try:
                from vllm.distributed.parallel_state import (
                    get_pp_group,
                )
                pp_rank = int(get_pp_group().rank_in_group)
            except Exception:
                pp_rank = 0

            from kvcached.integration.vllm import interfaces as kvi

            # Register this worker's IPC socket using tp_rank so all TP workers
            # within this PP stage listen on w0.sock … w(tp_size-1).sock.
            kvi.init_kvcached(
                tp_rank=tp_rank,
                world_size=tp_size,
                pp_rank=pp_rank,
                is_worker=True,
                device=device_str,
                async_sched=_should_enable_async_sched(self.vllm_config),
            )

        # Add helper methods to the class
        GPUModelRunner._init_kvcached = _init_kvcached

        self._mark_as_patched(_patched_mr_init, "init")
        GPUModelRunner.__init__ = _patched_mr_init  # type: ignore[assignment]
        return True

    @version_range(VLLM_ALL_RANGE)
    def add_kvcache_allocator(self, GPUModelRunner) -> bool:
        """Add kvcache allocation method to the class"""
        if hasattr(GPUModelRunner, "_allocate_kv_cache_from_kvcached"):
            return True

        dense_dsa = VersionRange(VLLM_DENSE_DSA_RANGE).contains(self.detected_version or "0")

        def _allocate_kv_cache_from_kvcached(self, kv_cache_config):
            import torch
            from vllm.v1.kv_cache_interface import KVCacheTensor

            from kvcached.integration.vllm import interfaces as kvi

            if dense_dsa:
                from kvcached.integration.vllm.dense_dsa import worker_layout

                layout = worker_layout(kv_cache_config)
                if layout is not None:
                    return layout.reserve(kv_cache_config, self.device)
            _validate_kv_cache_groups(kv_cache_config)

            # Cross-layer KV sharing (issue #417): vLLM appends sharing
            # layers to group layer_names without adding them to any
            # tensor's shared_by. Resolve layers against kv_cache_tensors
            # only for tensor-backed names, exactly like vanilla vLLM's
            # _allocate_kv_cache_tensors; sharing layers are aliased to
            # their target's cache in the reshape step.
            runner_only_attn_layers = _get_runner_only_attn_layers(self)

            layer_to_tensor_cfg: dict[str, KVCacheTensor] = {}
            for tensor_cfg in kv_cache_config.kv_cache_tensors:
                for ln in tensor_cfg.shared_by:
                    layer_to_tensor_cfg[ln] = tensor_cfg

            for grp in kv_cache_config.kv_cache_groups:
                layer_spec = grp.kv_cache_spec
                for layer_name in _tensor_backed_layer_names(
                        grp, runner_only_attn_layers):
                    tensor_cfg = layer_to_tensor_cfg[layer_name]
                    assert tensor_cfg.size % layer_spec.page_size_bytes == 0, (
                        f"Tensor size for layer {layer_name} ({tensor_cfg.size}) "
                        "is not a multiple of page size "
                        f"{layer_spec.page_size_bytes}."
                    )
                    num_blocks = tensor_cfg.size // layer_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks, (
                        "Number of blocks derived from tensor size is smaller than "
                        "kv_cache_config.num_blocks"
                    )

            first_attn_group_id = None
            first_attn_group = None
            for idx, grp in enumerate(kv_cache_config.kv_cache_groups):
                if _is_attention_spec(grp.kv_cache_spec) and _tensor_backed_layer_names(
                        grp, runner_only_attn_layers):
                    first_attn_group_id = idx
                    first_attn_group = grp
                    break

            if first_attn_group is None or first_attn_group_id is None:
                raise RuntimeError(
                    "kvcached is enabled but the KV cache config contains no "
                    "attention groups with tensor-backed layers; nothing to "
                    "allocate."
                )

            kv_cache_spec = first_attn_group.kv_cache_spec
            attention_type = _infer_attention_type(kv_cache_config)

            first_layer_name = _tensor_backed_layer_names(
                first_attn_group, runner_only_attn_layers)[0]
            rep_tensor_cfg = layer_to_tensor_cfg[first_layer_name]
            num_blocks = rep_tensor_cfg.size // kv_cache_spec.page_size_bytes

            attn_backend_cls = self.attn_groups[first_attn_group_id][0].backend

            backend_name = (
                attn_backend_cls.get_name() if hasattr(attn_backend_cls, "get_name")
                else str(attn_backend_cls)
            ).upper()
            if backend_name == "FLASHINFER":
                required_layout = None
                if hasattr(attn_backend_cls, "get_required_kv_cache_layout"):
                    required_layout = attn_backend_cls.get_required_kv_cache_layout()

                selected_layout = required_layout or "NHD"
                if selected_layout != "NHD" and not (
                    _uses_packed_attention_kv() and selected_layout == "HND"
                ):
                    raise RuntimeError(
                        "kvcached currently supports NHD KV layout only, but "
                        f"{backend_name} requires {selected_layout}."
                    )

                from vllm.v1.attention.backends.utils import set_kv_cache_layout

                set_kv_cache_layout(selected_layout)

            cache_dtype = _cache_dtype_str(self)
            kv_cache_shape = _get_kv_cache_shape_compat(
                attn_backend_cls,
                num_blocks,
                kv_cache_spec.block_size,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                cache_dtype,
            )

            packed_kv = attention_type != "MLA" and len(kv_cache_shape) == 4
            if attention_type != "MLA" and packed_kv != _uses_packed_engine_geometry():
                raise NotImplementedError(
                    "The attention backend KV layout does not match the "
                    "engine's physical block geometry (packed CUDA or legacy "
                    "split-KV; packed ROCm is not supported yet): "
                    f"{kv_cache_shape}"
                )
            kv_layout = _get_packed_kv_layout(attn_backend_cls) if packed_kv else "NHD"

            if attention_type == "HYBRID_LINEAR" or packed_kv:
                # The unified-pool layout math (both layouts; load-bearing for
                # contiguous ratio>1 linearity) assumes the spec's page is
                # EXACTLY the geometric K+V bytes of one block:
                #   page_size_bytes == 2 * block_size * H * D * itemsize.
                # Quantized KV modes that inline per-token scales into the
                # page, or a padded attention page (page_size_padded), break
                # that identity silently -- fail loud instead of garbling.
                import math as _math
                _geom_page = (_math.prod(kv_cache_shape) // num_blocks *
                              kv_cache_spec.dtype.itemsize)
                if kv_cache_spec.page_size_bytes != _geom_page:
                    raise NotImplementedError(
                        "kvcached unified KV storage requires the attention page "
                        "size to equal the geometric K+V block bytes, but "
                        f"page_size_bytes={kv_cache_spec.page_size_bytes} != "
                        f"{_geom_page}. This typically means a quantized KV "
                        "cache dtype with inline scales (e.g. "
                        "fp8_per_token_head) or a padded attention page, "
                        "which the unified hybrid pool does not support yet.")

            # Allocate group_size shared VM-backed pools, mirroring vLLM's
            # KVCacheTensor sharing: pool i is shared by layer i from each
            # group, and different groups use different block IDs within the
            # same pool.
            group_size = _get_group_size(kv_cache_config, runner_only_attn_layers)
            dtype = kv_cache_spec.dtype
            device_type = getattr(self, "device", torch.device("cuda")).type

            # vLLM may split a virtual block (spec.block_size tokens) into
            # ``ratio`` kernel-sized blocks; the attention zero kernel indexes
            # by kernel-block stride. Forward kernel_block_size so we build the
            # per-layer tensor at kernel granularity.
            kernel_block_sizes = getattr(self, "_kernel_block_sizes", None)
            has_kernel_block_size_source = kernel_block_sizes is not None
            if kernel_block_sizes is None:
                prepare_kernel_block_sizes_method = getattr(
                    self, "_prepare_kernel_block_sizes", None
                )
                if prepare_kernel_block_sizes_method is not None:
                    has_kernel_block_size_source = True
                    kernel_block_sizes = prepare_kernel_block_sizes_method(
                        kv_cache_config
                    )

            if kernel_block_sizes is None:
                try:
                    from vllm.v1.worker.utils import (
                        prepare_kernel_block_sizes as prepare_kernel_block_sizes_fn,
                    )
                except ImportError:
                    pass
                else:
                    attn_groups = getattr(self, "attn_groups", None)
                    if attn_groups is not None:
                        has_kernel_block_size_source = True
                        kernel_block_sizes = prepare_kernel_block_sizes_fn(
                            kv_cache_config, attn_groups
                        )

            kernel_block_size = (
                kernel_block_sizes[first_attn_group_id]
                if kernel_block_sizes is not None
                and first_attn_group_id < len(kernel_block_sizes)
                else None)
            if kernel_block_size is None and has_kernel_block_size_source:
                raise RuntimeError(
                    "kvcached could not determine the vLLM kernel block size. "
                    "This value is required when vLLM splits a virtual KV block "
                    "into smaller kernel blocks; falling back to block_size can "
                    "produce invalid KV cache strides."
                )

            # Detect heterogeneous attention groups (Gemma-style: sliding-window
            # + full-attention groups with different (block_size, num_kv_heads,
            # head_size) but identical block_mem_size, validated above). For
            # those we allocate ONE uniform physical pool set and build a
            # per-group as_strided view; homogeneous / single-group models keep
            # the original fast path byte-for-byte.
            def _attn_geom(grp):
                s = grp.kv_cache_spec
                return (s.block_size, s.num_kv_heads, s.head_size)

            attn_group_list = [
                (gid, grp)
                for gid, grp in enumerate(kv_cache_config.kv_cache_groups)
                if _is_attention_spec(grp.kv_cache_spec)
            ]
            distinct_attn_geoms = {_attn_geom(grp) for _, grp in attn_group_list}
            # The relaxed validate gate admits attention groups with differing
            # geometry as long as block_mem_size matches. Per-group views are only
            # built for the pure-attention path; HYBRID_LINEAR (full attn + mamba)
            # reshape still binds all attention layers to the first group's
            # geometry, so heterogeneous attention geometry there would be wrong.
            # No known hybrid-linear model has that, but fail loud rather than
            # silently mis-stride.
            if attention_type == "HYBRID_LINEAR" and len(distinct_attn_geoms) > 1:
                raise NotImplementedError(
                    "kvcached does not support hybrid-linear (attention + mamba) "
                    "models with heterogeneous attention-group geometry "
                    f"({sorted(distinct_attn_geoms)})."
                )
            is_hetero = (attention_type != "HYBRID_LINEAR"
                         and len(distinct_attn_geoms) > 1)
            self._kvcached_attn_layer_views = None

            alloc_result = kvi.alloc_kv_cache(
                kv_cache_shape,
                kv_cache_spec.block_size,
                dtype,
                device_type,
                group_size,
                attention_type=attention_type,
                kv_layout=kv_layout,
                kernel_block_size=kernel_block_size,
                return_meta=is_hetero,
                padded_page_size_bytes=getattr(
                    kv_cache_spec, "page_size_padded", None),
            )

            if attention_type == "HYBRID_LINEAR":
                kv_cache_raw_tensors, raw_info = alloc_result
                self._kvcached_mamba_raw_info = raw_info
            elif is_hetero:
                kv_cache_raw_tensors, meta = alloc_result
                # Build a per-group view over the shared physical pools using each
                # group's own (block_size, num_kv_heads, head_size). Both layouts
                # work at kernel_block_size == block_size: every group has the
                # same block_mem_size (validated above), so block N sits at the
                # same byte offset whichever group's view addresses it, and
                # build_kv_views derives the per-group shape/stride from that one
                # uniform block stride. build_kv_views still fails loud for
                # contiguous + kernel_block_size != block_size.
                layer_views: dict = {}
                for gid, grp in attn_group_list:
                    gspec = grp.kv_cache_spec
                    gbackend = self.attn_groups[gid][0].backend
                    gshape = _get_kv_cache_shape_compat(
                        gbackend, num_blocks, gspec.block_size,
                        gspec.num_kv_heads, gspec.head_size,
                        _cache_dtype_str(self),
                    )
                    gkbs = (kernel_block_sizes[gid]
                            if kernel_block_sizes is not None
                            and gid < len(kernel_block_sizes) else None)
                    gviews, _ = kvi.build_kv_views(
                        meta["raw_kv_tensors"], gshape, gspec.block_size, dtype,
                        attention_type, meta["num_blocks_per_layer"],
                        meta["gpu_mem_bytes_per_layer_k_or_v"], meta["num_layers"],
                        kernel_block_size=gkbs,
                        kv_layout=_get_packed_kv_layout(gbackend) if packed_kv else "NHD",
                        padded_page_size_bytes=getattr(
                            gspec, "page_size_padded", None),
                    )
                    for pool_idx, layer_name in enumerate(
                            _tensor_backed_layer_names(grp, runner_only_attn_layers)):
                        layer_views[layer_name] = gviews[pool_idx]
                self._kvcached_attn_layer_views = layer_views
            else:
                kv_cache_raw_tensors = alloc_result

            # Return the list of pool tensors directly; the layer-name
            # mapping is done in _reshape_kv_cache_tensors_from_kvcached.
            return kv_cache_raw_tensors

        setattr(
            GPUModelRunner, "_allocate_kv_cache_from_kvcached", _allocate_kv_cache_from_kvcached
        )
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_allocation_methods(self, GPUModelRunner) -> bool:
        """Patch the allocation methods to use kvcached when enabled"""
        if not hasattr(GPUModelRunner, "_allocate_kv_cache_tensors"):
            return False

        original_method = getattr(GPUModelRunner, "_allocate_kv_cache_tensors")
        if self._is_already_patched(original_method, "alloc_kv_cache_tensors"):
            return True

        from contextvars import ContextVar

        profiling = ContextVar("kvcached_legacy_kv_profile", default=False)
        profile = getattr(GPUModelRunner, "_init_minimal_kv_cache_for_profiling", None)
        if profile is not None and VersionRange(VLLM_DENSE_DSA_RANGE).contains(self.detected_version or "0"):
            @wraps(profile)
            def profile_cache(runner, *args, **kwargs):
                token = profiling.set(True)
                try:
                    return profile(runner, *args, **kwargs)
                finally:
                    profiling.reset(token)

            GPUModelRunner._init_minimal_kv_cache_for_profiling = profile_cache

        def _patched_alloc_kv(self, kv_cache_config, *args: Any, **kwargs: Any):
            if enable_kvcached():
                if profiling.get():
                    from kvcached.integration.vllm.dense_dsa import DenseRawTensors, worker_layout

                    if worker_layout(kv_cache_config) is not None:
                        return DenseRawTensors(original_method(self, kv_cache_config, *args, **kwargs))
                return self._allocate_kv_cache_from_kvcached(kv_cache_config)
            return original_method(self, kv_cache_config, *args, **kwargs)

        self._mark_as_patched(_patched_alloc_kv, "alloc_kv_cache_tensors")
        setattr(GPUModelRunner, "_allocate_kv_cache_tensors", _patched_alloc_kv)
        return True

    @version_range(VLLM_ALL_RANGE)
    def add_reshape_methods(self, GPUModelRunner) -> bool:
        """Add kvcache reshape method to the class"""
        if hasattr(GPUModelRunner, "_reshape_kv_cache_tensors_from_kvcached"):
            return True

        use_mamba_pages = VersionRange(">=0.27.0").contains(self.detected_version or "0")
        use_block_copy = VersionRange(">=0.26.0").contains(self.detected_version or "0")

        def _reshape_kv_cache_tensors_from_kvcached(
            self, kv_cache_config, kv_cache_raw_tensors, *args: Any, **kwargs: Any
        ):
            import torch
            from vllm.utils.torch_utils import get_dtype_size

            kv_caches: dict[str, torch.Tensor] = {}

            # Cross-layer KV sharing layers own no pool tensor: skip them in
            # the pool-index mapping and alias them to their target's cache
            # afterwards (issue #417), mirroring vanilla vLLM's
            # _reshape_kv_cache_tensors / initialize_kv_cache_tensors.
            runner_only_attn_layers = _get_runner_only_attn_layers(self)

            mamba_info = getattr(self, "_kvcached_mamba_raw_info", None)
            # Per-group attention views for heterogeneous hybrids (Gemma). None
            # for homogeneous / single-group models, which use the raw-tensor
            # index mapping below unchanged.
            attn_layer_views = getattr(self, "_kvcached_attn_layer_views", None)

            for kv_cache_group in kv_cache_config.kv_cache_groups:
                kv_cache_spec = kv_cache_group.kv_cache_spec
                bound_layer_names = _tensor_backed_layer_names(
                    kv_cache_group, runner_only_attn_layers)

                if _is_mamba_spec(kv_cache_spec):
                    if mamba_info is None:
                        raise RuntimeError(
                            "Mamba layers found but no raw buffer info "
                            "available from kvcached"
                        )
                    for pool_idx, layer_name in enumerate(bound_layer_names):
                        if use_mamba_pages:
                            kv_caches[layer_name] = _reshape_mamba_page_tensor(
                                mamba_info, kv_cache_spec, pool_idx,
                            )
                            continue
                        if mamba_info.get("is_contiguous"):
                            state_tensors = _reshape_mamba_contiguous(
                                mamba_info, kv_cache_spec, pool_idx,
                                get_dtype_size,
                            )
                        else:
                            state_tensors = _reshape_mamba_non_contiguous(
                                mamba_info["buffers"][pool_idx],
                                kv_cache_spec, get_dtype_size,
                            )
                        if use_block_copy:
                            # 0.26 binds separate state views, but copies whole
                            # logical blocks. Point every state at the same span.
                            from kvcached.integration.vllm.interfaces import _set_block_copy_view

                            contiguous = mamba_info.get("is_contiguous")
                            backing = mamba_info["buffers"][0 if contiguous else pool_idx]
                            block_bytes = (mamba_info["block_stride_bytes"] if contiguous
                                           else mamba_info["page_size_bytes"])
                            for state in state_tensors:
                                _set_block_copy_view(
                                    state, backing, mamba_info["num_blocks"], block_bytes,
                                )
                        kv_caches[layer_name] = state_tensors  # type: ignore[assignment]
                else:
                    for pool_idx, layer_name in enumerate(bound_layer_names):
                        if attn_layer_views is not None and layer_name in attn_layer_views:
                            kv_caches[layer_name] = attn_layer_views[layer_name]
                        else:
                            kv_caches[layer_name] = kv_cache_raw_tensors[pool_idx]

            _alias_shared_kv_layers(
                kv_caches, getattr(self, "shared_kv_cache_layers", None) or {})

            return kv_caches

        setattr(
            GPUModelRunner,
            "_reshape_kv_cache_tensors_from_kvcached",
            _reshape_kv_cache_tensors_from_kvcached,
        )
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_reshape_methods(self, GPUModelRunner) -> bool:
        """Patch the reshape methods to use kvcached when enabled"""
        if not hasattr(GPUModelRunner, "_reshape_kv_cache_tensors"):
            return False

        original_method = getattr(GPUModelRunner, "_reshape_kv_cache_tensors")
        if self._is_already_patched(original_method, "reshape_kv_cache_tensors"):
            return True

        def _patched_reshape_kv(self, kv_cache_raw_tensors, kernel_block_sizes):
            if enable_kvcached():
                from kvcached.integration.vllm.dense_dsa import DenseRawTensors

                if isinstance(kv_cache_raw_tensors, DenseRawTensors):
                    return kv_cache_raw_tensors.record_copies(
                        original_method(self, kv_cache_raw_tensors, kernel_block_sizes),
                        self.kv_cache_config.num_blocks)
                return self._reshape_kv_cache_tensors_from_kvcached(
                    self.kv_cache_config, kv_cache_raw_tensors
                )
            return original_method(self, kv_cache_raw_tensors, kernel_block_sizes)

        self._mark_as_patched(_patched_reshape_kv, "reshape_kv_cache_tensors")
        setattr(GPUModelRunner, "_reshape_kv_cache_tensors", _patched_reshape_kv)
        return True


def _is_vllm_startup_memory_guard(error: ValueError) -> bool:
    """Return whether *error* is vLLM's initial whole-device memory guard."""
    message = str(error)
    return (
        "Free memory on device" in message
        and "on startup is less than desired GPU memory utilization" in message
    )


def _get_virtual_kv_capacity_bytes(init_snapshot: Any, cache_config: Any) -> int:
    """Derive the scheduler-visible KV capacity from virtual pool geometry.

    kvcached reserves a full-device-sized KV virtual address range and backs it
    lazily. Preserve vLLM's gpu_memory_utilization setting as the logical upper
    bound, but do not reduce it based on physical memory consumed by peers.
    """
    return math.ceil(
        init_snapshot.total_memory * cache_config.gpu_memory_utilization
    )


def _should_profile_cudagraph_memory(worker: Any, encoder_graphs_supported: bool) -> bool:
    profile_cudagraph = getattr(
        worker.model_runner, "profile_cudagraph_memory", None
    )
    if not callable(profile_cudagraph):
        return False
    model_config = getattr(worker, "model_config", None)
    if bool(getattr(model_config, "enforce_eager", False)):
        return False

    vllm_config = getattr(worker, "vllm_config", None)
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is not None and hasattr(
        compilation_config, "cudagraph_mode"
    ):
        cudagraph_mode = compilation_config.cudagraph_mode
        mode_name = str(
            getattr(cudagraph_mode, "name", cudagraph_mode)
        ).upper()
        if mode_name == "NONE" and not (
            encoder_graphs_supported and getattr(worker, "use_v2_model_runner", False)
            and getattr(compilation_config, "cudagraph_mm_encoder", False)
        ):
            return False

    try:
        from vllm.platforms import current_platform

        if encoder_graphs_supported:
            return current_platform.is_cuda_alike()
        is_cuda = getattr(current_platform, "is_cuda", None)
        if callable(is_cuda) and not bool(is_cuda()):
            return False
        is_rocm = getattr(current_platform, "is_rocm", None)
        if callable(is_rocm) and bool(is_rocm()):
            return False
    except ImportError:
        pass
    return True


class GPUWorkerPatch(VersionAwarePatch, BasePatch):
    """Decouple kvcached virtual KV capacity from whole-device free memory."""

    library = "vllm"
    target_module = "vllm.v1.worker.gpu_worker"
    target_class = "Worker"
    patch_name = "gpu_worker"

    def apply(self, gpuworker_mod: types.ModuleType) -> bool:
        # Initialize version info
        if not self.initialize_version_info():
            return False

        # Apply version-specific patches
        init_device_patched = self.patch_worker_init_device(gpuworker_mod)
        memory_profile_patched = self.patch_worker_determine_available_memory(
            gpuworker_mod
        )
        shutdown_patched = self.patch_worker_shutdown(gpuworker_mod)
        empty_cache_added = self.patch_worker_empty_cache(gpuworker_mod)
        return (
            init_device_patched
            and memory_profile_patched
            and shutdown_patched
            and empty_cache_added
        )

    @version_range(VLLM_ALL_RANGE)
    def patch_worker_empty_cache(self, gpuworker_mod: types.ModuleType) -> bool:
        """Add Worker.kvcached_empty_cache for the controller's idle release.

        PyTorch returns cached blocks to the driver only when one of its own
        allocations fails, so an idle engine keeps its peak cache while a
        neighbor on the same GPU runs short (issue #713). The controller calls
        this method through vLLM's /collective_rpc once the instance is idle.
        """
        Worker = self._get_target_class(gpuworker_mod)
        if Worker is None:
            return False

        if hasattr(Worker, "kvcached_empty_cache"):
            self.logger.debug("Worker.kvcached_empty_cache already added")
            return True

        def kvcached_empty_cache(
            self, min_reclaimable_bytes: int = 0
        ) -> dict[str, float]:
            import torch

            reserved_before = torch.cuda.memory_reserved()
            allocated_before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            if (
                min_reclaimable_bytes > 0
                and reserved_before - allocated_before < min_reclaimable_bytes
            ):
                return {
                    "reserved_before_bytes": reserved_before,
                    "reserved_after_bytes": reserved_before,
                    "allocated_bytes": allocated_before,
                    "seconds": time.perf_counter() - start,
                }
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            reserved_after = torch.cuda.memory_reserved()
            if reserved_after < reserved_before and enable_kvcached():
                try:
                    from kvcached import vmm_ops

                    vllm_interfaces = sys.modules.get(
                        "kvcached.integration.vllm.interfaces"
                    )
                    created_groups = tuple(
                        getattr(
                            vllm_interfaces, "_created_kv_tensor_capacity", ()
                        )
                    )
                    if created_groups:
                        vmm_ops.recalibrate_physical_budget(
                            group_id=created_groups[0], wait=True
                        )
                    elif (
                        bool(getattr(vllm_interfaces, "_kvcached_initialized", False))
                        and vmm_ops.kv_tensors_created()
                    ):
                        vmm_ops.recalibrate_physical_budget(
                            group_id=0, wait=True
                        )
                except Exception as error:
                    logger.debug(
                        "Skipped KV budget recalibration after empty_cache: %s",
                        error,
                    )
            return {
                "reserved_before_bytes": reserved_before,
                "reserved_after_bytes": reserved_after,
                "allocated_bytes": torch.cuda.memory_allocated(),
                "seconds": time.perf_counter() - start,
            }

        Worker.kvcached_empty_cache = kvcached_empty_cache  # type: ignore[attr-defined]
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_worker_shutdown(self, gpuworker_mod: types.ModuleType) -> bool:
        """Patch Worker.shutdown to stop this worker's kvcached IPC listener.

        vLLM runs Worker.shutdown() on every exit path that reaches
        EngineCore.shutdown(): in-process through UniProcExecutor.shutdown()
        and in each WorkerProc from worker_main()'s finally block. Stopping
        the listener there unlinks the worker socket and removes the
        /tmp/kvcached-tp-* directory instead of leaking it (issue #476).
        """
        Worker = self._get_target_class(gpuworker_mod)
        if Worker is None:
            return False

        original_shutdown = getattr(Worker, "shutdown", None)
        if original_shutdown is None:
            # Releases without Worker.shutdown(): cleanup is left to
            # shutdown_kvcached() and the interpreter-exit hook.
            self.logger.debug("Worker.shutdown not found; skipping listener cleanup patch")
            return True

        if self._is_already_patched(original_shutdown, "shutdown"):
            self.logger.debug("Worker.shutdown already patched")
            return True

        logger = self.logger  # Capture logger in closure

        def _patched_shutdown(self, *args: Any, **kwargs: Any):
            try:
                return original_shutdown(self, *args, **kwargs)
            finally:
                if enable_kvcached():
                    try:
                        from kvcached.tp_ipc_util import stop_worker_listener_threads

                        stop_worker_listener_threads()
                    except Exception as e:
                        logger.warning("Failed to stop the kvcached worker IPC listener: %s", e)

        self._mark_as_patched(_patched_shutdown, "shutdown")
        Worker.shutdown = _patched_shutdown  # type: ignore[assignment]
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_worker_init_device(self, gpuworker_mod: types.ModuleType) -> bool:
        """Patch Worker.init_device"""
        original_request_memory = getattr(gpuworker_mod, "request_memory", None)
        if original_request_memory is not None:
            if self._is_already_patched(original_request_memory, "request_memory"):
                self.logger.debug("gpu_worker.request_memory already patched")
                return True

            logger = self.logger

            @wraps(original_request_memory)
            def _patched_request_memory(
                init_snapshot: Any, cache_config: Any, *args: Any, **kwargs: Any
            ) -> int:
                if not enable_kvcached():
                    return int(original_request_memory(init_snapshot, cache_config, *args, **kwargs))

                # Let vLLM deduct externally held weights and validate the budget.
                # Only its free-memory check needs the virtual view of the device.
                virtual_snapshot = copy(init_snapshot)
                virtual_snapshot.free_memory = virtual_snapshot.total_memory
                requested_memory = int(original_request_memory(
                    virtual_snapshot, cache_config, *args, **kwargs))
                if int(init_snapshot.free_memory) < requested_memory:
                    logger.warning(
                        "Ignoring vLLM's whole-device startup memory guard "
                        "because kvcached provides virtual KV capacity: free=%d "
                        "bytes, requested=%d bytes",
                        int(init_snapshot.free_memory),
                        requested_memory,
                    )
                return requested_memory

            self._mark_as_patched(_patched_request_memory, "request_memory")
            setattr(gpuworker_mod, "request_memory", _patched_request_memory)
            return True

        # vLLM releases before request_memory() was factored out perform the
        # same guard inside Worker.init_device(). Keep a narrow compatibility
        # fallback for those releases and never swallow unrelated ValueErrors.
        Worker = self._get_target_class(gpuworker_mod)
        if Worker is None:
            return False

        if self._is_already_patched(Worker.init_device, "init_device"):
            self.logger.debug("Worker.init_device already patched")
            return True

        original_init_device = Worker.init_device
        logger = self.logger  # Capture logger in closure

        def _patched_init_device(self, *args: Any, **kwargs: Any):  # type: ignore[no-self-use]
            if not enable_kvcached():
                return original_init_device(self, *args, **kwargs)

            try:
                result = original_init_device(self, *args, **kwargs)
            except ValueError as e:
                if not _is_vllm_startup_memory_guard(e):
                    raise
                # If the original impl still raises due to insufficient memory,
                # replicate the remainder of its logic while skipping the guard.
                logger.warning(
                    "Ignoring vLLM's whole-device startup memory guard because "
                    "kvcached provides virtual KV capacity: %s",
                    e,
                )

                # The steps below mirror the tail of vLLM's Worker.init_device
                # after the memory-utilization check.
                try:
                    from vllm.utils.mem_utils import MemorySnapshot
                    from vllm.utils.torch_utils import set_random_seed  # type: ignore
                    from vllm.v1.utils import report_usage_stats  # type: ignore
                    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
                    from vllm.v1.worker.gpu_worker import (
                        init_worker_distributed_environment as _init_dist_env,
                    )
                    from vllm.v1.worker.workspace import init_workspace_manager
                except Exception:
                    logger.warning("Unable to import vLLM helpers; re-raising OOM")
                    raise

                _init_dist_env(
                    self.vllm_config, self.rank, self.distributed_init_method, self.local_rank
                )
                set_random_seed(self.model_config.seed)

                # Set init_snapshot and requested_memory so later vLLM code can
                # access a coherent logical budget. Do not use current free
                # memory: it includes allocations made by colocated engines.
                if not hasattr(self, "init_snapshot"):
                    self.init_snapshot = MemorySnapshot(device=self.device)
                if not hasattr(self, "requested_memory"):
                    self.requested_memory = _get_virtual_kv_capacity_bytes(
                        self.init_snapshot, self.cache_config
                    )

                # Initialize workspace manager
                try:
                    enable_dbo = getattr(
                        self.vllm_config.parallel_config, "enable_dbo", False)
                    num_ubatches = 2 if enable_dbo else 1
                    init_workspace_manager(self.device, num_ubatches)
                except Exception:
                    pass

                self.model_runner = GPUModelRunner(self.vllm_config, self.device)  # type: ignore[attr-defined]
                if getattr(self, "rank", None) == 0:
                    report_usage_stats(self.vllm_config)

                return None

            return result

        self._mark_as_patched(_patched_init_device, "init_device")
        Worker.init_device = _patched_init_device  # type: ignore[assignment]
        return True

    @version_range(VLLM_ALL_RANGE)
    def patch_worker_determine_available_memory(
        self, gpuworker_mod: types.ModuleType
    ) -> bool:
        """Profile process-local memory while preserving explicit user budgets."""
        Worker = self._get_target_class(gpuworker_mod)
        if Worker is None:
            return False

        original_determine = getattr(Worker, "determine_available_memory", None)
        if original_determine is None:
            self.logger.error("Worker.determine_available_memory was not found")
            return False
        if self._is_already_patched(original_determine, "determine_available_memory"):
            self.logger.debug("Worker.determine_available_memory already patched")
            return True

        import torch

        logger = self.logger
        use_dp_profile_inputs = hasattr(Worker, "randomize_dummy_inputs")
        profile_with_config = VersionRange(">=0.32.0.dev0").contains(self.detected_version or "0")
        encoder_graphs_supported = VersionRange(">=0.33.0.dev0").contains(self.detected_version or "0")
        runner_selects_graphs = VersionRange(">=0.34.0.dev0").contains(self.detected_version or "0")

        @torch.inference_mode()
        def _patched_determine_available_memory(
            self, *args: Any, **kwargs: Any
        ) -> int:
            if not enable_kvcached():
                return original_determine(self, *args, **kwargs)

            cache_config = self.cache_config
            if getattr(cache_config, "kv_cache_memory_bytes", None) is None:
                # A native startup plan can select an explicit budget. Apply it
                # before choosing the process-local profiling path; older vLLM
                # releases do not expose this helper.
                apply_plan = getattr(gpuworker_mod, "maybe_apply_startup_plan", None)
                if apply_plan is not None:
                    apply_plan(self)
            configured_budget = getattr(cache_config, "kv_cache_memory_bytes", None)
            if configured_budget is not None:
                return original_determine(self, *args, **kwargs)

            virtual_budget = int(self.requested_memory)
            persistent_profile_memory = 0
            from vllm.utils.mem_utils import memory_profiling

            weights_memory = int(self.model_runner.model_memory_usage)
            cudagraph_memory_estimate = 0
            with memory_profiling(
                self.init_snapshot, weights_memory=weights_memory
            ) as profile_result:
                if use_dp_profile_inputs:
                    # Restore the allocator limit before sampling the peak.
                    config_scope = (
                        gpuworker_mod.set_current_vllm_config(self.vllm_config)
                        if profile_with_config else nullcontext()
                    )
                    with self._scoped_allocator_max_split(max_split_size_mb=20), config_scope:
                        self.model_runner.profile_run(randomize_inputs=self.randomize_dummy_inputs)
                        reserve = getattr(self, "_reserve_dbo_workspaces", None)
                        if reserve is not None:
                            reserve()
                else:
                    self.model_runner.profile_run()

            torch_peak_increase = int(profile_result.torch_peak_increase)
            before_allocated = getattr(
                getattr(profile_result, "before_profile", None),
                "torch_allocated", None,
            )
            after_allocated = getattr(
                getattr(profile_result, "after_profile", None),
                "torch_allocated", None,
            )
            if (hasattr(profile_result, "transient_peak_headroom")
                    and before_allocated is not None and after_allocated is not None):
                # Split the existing process-local charge into persistent
                # and transient parts for vLLM 0.28's warmup bookkeeping.
                # Their sum, and therefore the virtual KV budget, is unchanged.
                persistent_profile_memory = min(
                    max(0, torch_peak_increase),
                    max(0, int(after_allocated) - int(before_allocated)),
                )
            # Complete the normal profile before creating temporary graph
            # caches. Keep graph initialization but exclude it from that peak.
            if runner_selects_graphs:
                profile_graphs = (gpuworker_mod.current_platform.is_cuda_alike()
                                  and gpuworker_mod.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)
            else:
                profile_graphs = _should_profile_cudagraph_memory(self, encoder_graphs_supported)
            if profile_graphs:
                cudagraph_memory_estimate = int(
                    self.model_runner.profile_cudagraph_memory()
                )
            available_memory = (
                virtual_budget
                - weights_memory
                - torch_peak_increase
            )

            self.available_kv_cache_memory_bytes = available_memory
            # Warmup reads non_torch_memory in 0.24 and total_consumed in
            # 0.28+. Retain process-local accounting for both contracts;
            # colocated processes can corrupt the device-wide delta.
            self.non_torch_memory = 0
            # Do not copy profile_result.total_consumed: it is a whole-device
            # free-memory delta and may include allocations by other instances.
            self.total_consumed = weights_memory + persistent_profile_memory
            self.peak_activation_memory = torch_peak_increase - persistent_profile_memory
            self.cudagraph_memory_estimate = cudagraph_memory_estimate
            logger.warning(
                "Using kvcached process-local KV capacity: budget=%d bytes, "
                "weights=%d bytes, torch_peak=%d bytes, cudagraph=%d bytes "
                "(ignored), available=%d bytes; "
                "whole-device non-torch and CUDA Graph deltas are ignored",
                virtual_budget,
                weights_memory,
                torch_peak_increase,
                cudagraph_memory_estimate,
                available_memory,
            )
            reserve_mm_memory = getattr(
                gpuworker_mod, "reserve_mm_ipc_gpu_memory", None)
            if reserve_mm_memory is not None:
                # Match native return-time reservations without changing the
                # pre-reservation field used by compile/warmup bookkeeping.
                return reserve_mm_memory(
                    available_memory,
                    self.model_config.multimodal_config,
                    getattr(self.parallel_config, "_api_process_count", 1),
                )
            return available_memory

        self._mark_as_patched(
            _patched_determine_available_memory, "determine_available_memory"
        )
        Worker.determine_available_memory = _patched_determine_available_memory
        return True


def _align_block_size_to_kvcached_page(cache_config: Any, logger: Any) -> None:
    """Grow a hybrid attention block so its KV unit tiles kvcached's page.

    vLLM's _align_hybrid_block_size picks the smallest attention block whose
    page covers a mamba state and pads the state to that page. The resulting
    unit (e.g. 784 tokens x 4096 B = 3,211,264 B for Qwen3.8-27B) generally does
    not divide kvcached's page, so blocks straddle page boundaries: straddling
    blocks are unusable and, when the unit exceeds half a page, some pages hold
    no block at all. vLLM keeps any block size at least as large as the one it
    requires and pads the state to it, so choose the smallest such block whose
    unit divides the page (1024 tokens -> 4 MiB for a 4 MiB page). When the
    default page is too small, try larger pages in 2 MiB steps and stop at
    the first safe pair, allowing non-divisible pairs as the geometry check
    does. Explicit page settings and user block sizes stay unchanged.
    """
    from kvcached.kv_geometry import aligned_block_size, select_page_size
    from kvcached.utils import PAGE_SIZE

    padded = getattr(cache_config, "mamba_page_size_padded", None)
    block_size = getattr(cache_config, "block_size", None)
    if not padded or not block_size or padded % block_size:
        return
    if PAGE_SIZE % padded == 0:
        return
    if (getattr(cache_config, "user_specified_block_size", False)
            or getattr(cache_config, "user_specified_mamba_block_size", False)):
        return
    bytes_per_token = padded // block_size
    page_size = PAGE_SIZE
    if padded > page_size and os.getenv("KVCACHED_PAGE_SIZE_MB") is None:
        page_size = select_page_size(padded, block_size)
    aligned = aligned_block_size(block_size, bytes_per_token, page_size)
    if aligned is None or aligned == block_size:
        return
    cache_config.block_size = aligned
    # vLLM 0.35 removed mamba_cache_mode. Preserve the block sizes it
    # coupled when enabling prefix caching, including after page alignment.
    mode = getattr(cache_config, "mamba_cache_mode", None)
    if mode in ("align", "all") or (
            mode is None and getattr(cache_config, "enable_prefix_caching", False)
            and getattr(cache_config, "mamba_block_size", None) == block_size):
        cache_config.mamba_block_size = aligned
    cache_config.mamba_page_size_padded = aligned * bytes_per_token
    logger.info(
        "Setting attention block size to %d tokens (was %d) so the KV unit "
        "(%d bytes) tiles the %d-byte kvcached page",
        aligned, block_size, aligned * bytes_per_token, page_size)


class HybridBlockSizeAlignPatch(VersionAwarePatch, BasePatch):
    """Choose hybrid attention block sizes whose KV unit tiles kvcached pages."""

    library = "vllm"
    target_module = "vllm.platforms.interface"
    target_class = "Platform"
    patch_name = "hybrid_block_size_align"

    def apply(self, platform_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        platform = self._get_target_class(platform_mod)
        if platform is None:
            return False
        raw = platform.__dict__.get("_align_hybrid_block_size")
        if raw is None:
            # Releases without this hook: the page geometry check still
            # rejects unusable geometries at startup.
            self.logger.debug("Platform._align_hybrid_block_size not found")
            return True
        original = raw.__func__ if isinstance(raw, classmethod) else raw
        if self._is_already_patched(original):
            return True
        logger = self.logger

        @wraps(original)
        def align_hybrid_block_size(cls, vllm_config, *args: Any, **kwargs: Any):
            result = original(cls, vllm_config, *args, **kwargs)
            if enable_kvcached():
                # QSA packs more than main K/V and constrains the token block
                # by its raw-key ring. Preserve the block chosen by vLLM.
                # Cache descriptors do not exist yet at this stage.
                text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
                if not getattr(text, "indexer_compress_ratio", None):
                    _align_block_size_to_kvcached_page(vllm_config.cache_config, logger)
            return result

        self._mark_as_patched(align_hybrid_block_size)
        platform._align_hybrid_block_size = classmethod(align_hybrid_block_size)
        return True


class MambaPartialTailPatch(VersionAwarePatch, BasePatch):
    """Do not re-publish an old prompt boundary from a running Mamba state.

    During async decode, allocate_slots() can clamp cache publication
    to the prompt length after the boundary's hash has moved to a CoW snapshot.
    Registering the running source again queues another copy on the next step,
    this time of an advanced state under the old hash. Keep the original
    checkpoint position and skip only publication behind a running request's
    scheduled position. Remote-KV completion and preempted replay still use
    the native registration path.
    """

    library = "vllm"
    target_module = "vllm.v1.core.single_type_kv_cache_manager"
    target_class = "MambaManager"
    patch_name = "mamba_partial_tail"
    # 0.26 introduced partial tails. From 0.32 the native reusable checkpoint
    # precedes the prompt end.
    supported_versions = ">=0.26.0,<0.32.0.dev0"

    def apply(self, target_module: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        if not VersionRange(self.supported_versions).contains(self.detected_version or "0"):
            return False
        manager = self._get_target_class(target_module)
        original = getattr(manager, "_cache_partial_tail_block", None)
        if original is None:
            return False
        if self._is_already_patched(original):
            return True

        from vllm.v1.request import RequestStatus

        @wraps(original)
        def cache_partial_tail(self, request, num_tokens, *args, **kwargs):
            # vLLM 0.30 adds a retention_interval argument.
            if (enable_kvcached() and request.status == RequestStatus.RUNNING
                    and num_tokens <= request.num_computed_tokens):
                return None
            return original(self, request, num_tokens, *args, **kwargs)

        self._mark_as_patched(cache_partial_tail)
        manager._cache_partial_tail_block = cache_partial_tail
        return True


def _record_blocks_to_allocate(coordinator: Any) -> None:
    """Keep the last block count the coordinator computed for a request.

    ``allocate_slots()`` compares that count with the free blocks and
    returns None when it does not fit, so after a None it is the need of the
    request that did not fit.
    """
    if getattr(coordinator, "_kvcached_records_need", False):
        return
    original = getattr(coordinator, "get_num_blocks_to_allocate", None)
    if original is None:
        return

    @functools.wraps(original)
    def recording(*args: Any, **kwargs: Any) -> Any:
        need = original(*args, **kwargs)
        coordinator._kvcached_last_need = need
        return need

    coordinator.get_num_blocks_to_allocate = recording
    coordinator._kvcached_records_need = True


def _kvcached_target_pages(scheduler: Any, kv: Any, running: list) -> list:
    """Pages that preempting running requests can empty, cheapest first.

    A request's blocks are spread over pages that other requests share, so
    preempting in admission order can take many requests to empty one page.
    Returns ``(page, owners)`` for the pages that running requests alone
    hold, fewest owners first; empty when the scheduler does not expose its
    requests' blocks.
    """
    get_block_ids = getattr(getattr(scheduler, "kv_cache_manager", None),
                            "get_block_ids", None)
    occupancy_of = getattr(kv, "get_page_occupancy", None)
    block_pool = getattr(getattr(scheduler, "kv_cache_manager", None), "block_pool", None)
    native_blocks = getattr(block_pool, "blocks", getattr(block_pool, "kv_block_pool", None))
    if get_block_ids is None or occupancy_of is None or native_blocks is None:
        return []
    owners: dict[Any, list] = {}
    blocks: dict[Any, set[int]] = {}
    references: dict[int, int] = {}
    dense = getattr(block_pool, "_dense_blocks", None)
    for request in running:
        try:
            groups = get_block_ids(request.request_id)
        except Exception:
            return []
        for group in groups:
            for block_id in group:
                if block_id <= 0:
                    continue  # the null block
                references[block_id] = references.get(block_id, 0) + 1
                pages = (block_pages(block_id, kv.block_mem_size, kv.page_size) if dense is None
                         else dense.layout.keys(block_id, block_id + 1))
                for page in pages:
                    blocks.setdefault(page, set()).add(block_id)
                    page_owners = owners.setdefault(page, [])
                    if not page_owners or page_owners[-1] is not request:
                        page_owners.append(request)
    occupancy = occupancy_of(list(blocks)) if dense is None else dense.refs
    # Waiting remote loads and deferred frees can hold additional references
    # to a running request's blocks. Occupancy alone cannot prove they empty.
    candidates = sorted(
        (page for page in blocks if len(blocks[page]) >= occupancy.get(page, 0)
         and all(native_blocks[bid].ref_cnt == references[bid] for bid in blocks[page])),
        key=lambda page: (len(owners[page]), len(blocks[page])))
    if dense is not None:
        return [(page, owners[key]) for key in candidates for page in dense.layout.physical_pages([key])]
    return [(page, owners[page]) for page in candidates]


def _kvcached_preempt_for_priority(scheduler: Any, kv: Any, pages: int) -> list:
    """Preempt running requests until ``pages`` whole pages are released.

    The last tier of #585's reclaim: a higher priority's demand is still
    short after this instance's empty pages and prefix cache. Requests go
    back to the waiting queue, as vLLM's own preemption does. Only pages
    left empty are released, so the owners of the cheapest pages to empty go
    first (see _kvcached_target_pages), then the scheduler's own order: the
    last admitted, or the lowest priority under the priority policy.

    With an asynchronous KV connector, vLLM frees a preempted request's
    blocks only after the step in flight; those pages count as released
    here and as releasing in the ledger until then. Returns the preempted
    requests.
    """
    preempt = getattr(scheduler, "_preempt_request", None)
    running = getattr(scheduler, "running", None)
    if pages <= 0 or preempt is None or not running:
        return []
    can_free = getattr(scheduler, "_request_blocks_can_be_freed", None)
    by_priority = getattr(getattr(scheduler, "policy", None), "name", "") == "PRIORITY"
    try:
        takes_drop = "drop_stale_output" in inspect.signature(preempt).parameters
    except (TypeError, ValueError):
        takes_drop = False
    start = kv.occupied_pages()
    timestamp = time.monotonic()
    preempted: list = []
    emptied = 0  # target pages whose owners are all preempted
    deferred: list = []
    note = getattr(kv, "note_pending_release", None)

    def released() -> int:
        return max(start - kv.occupied_pages(), emptied)

    def preempt_one(victim: Any) -> None:
        running.remove(victim)
        before = {id(blocks) for _, blocks in getattr(scheduler, "deferred_frees", ())}
        try:
            if takes_drop:
                preempt(victim, timestamp,
                        drop_stale_output=getattr(scheduler, "requires_kv_delivery", False))
            else:
                preempt(victim, timestamp)
        finally:
            added = [blocks for _, blocks in getattr(scheduler, "deferred_frees", ()) if id(blocks) not in before]
            if added:
                deferred.extend(added)
                scheduler._kvcached_priority_deferred = (
                    getattr(scheduler, "_kvcached_priority_deferred", []) + added)
                if note is not None:
                    note(0)  # Protect surplus even if a later eviction fails.
        preempted.append(victim)
        # Freed blocks of a cached prefix stay in the prefix cache.
        kv.evict_cache_pages(pages - released())

    # Page efficiency must not override the engine's request-priority policy.
    targets = [] if by_priority else _kvcached_target_pages(scheduler, kv, running)
    for _, owners in targets:
        if released() >= pages:
            break
        for victim in owners:
            if victim in running:
                preempt_one(victim)
        emptied += 1
    candidates = list(running) if by_priority else list(reversed(running))
    if by_priority:
        candidates.sort(key=lambda r: (r.priority, r.arrival_time), reverse=True)
    for victim in candidates:
        if released() >= pages:
            break
        if can_free is not None and not can_free(victim):
            break  # its blocks free after the step in flight: not countable here
        preempt_one(victim)
    if note is not None and deferred:
        note(max(0, emptied - (start - kv.occupied_pages())))
    kv._refund_priority_reserve()
    kv.post_reclaimable_levels()
    return preempted


class SchedulerDemandPatch(VersionAwarePatch, BasePatch):
    """Post each step's need for new memory as the instance's demand.

    #585's watermarks keep free memory from lower priorities for a
    higher-priority instance. The level is overwritten every step: the blocks
    the step allocated plus those of its first request that did not fit,
    beyond what the pool still holds free, so lower priorities leave one more
    step of it free. It is 0 when the pool's own free blocks cover a step.

    Before scheduling, the step also releases what higher priorities' demand
    asks of this instance: empty pages and prefix cache, then running
    requests, which it preempts (#585).
    """

    library = "vllm"
    target_module = "vllm.v1.core.sched.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_demand"

    def apply(self, scheduler_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_schedule(scheduler_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_schedule(self, scheduler_mod: types.ModuleType) -> bool:
        Scheduler = self._get_target_class(scheduler_mod)
        if Scheduler is None:
            return False
        original_schedule = getattr(Scheduler, "schedule", None)
        if original_schedule is None:
            self.logger.warning(
                "Scheduler.schedule was not found; kvcached posts no demand")
            return False
        if self._is_already_patched(original_schedule, "scheduler_demand"):
            return True

        logger = self.logger

        def include_preemptions(scheduler: Any, output: Any) -> None:
            ids = getattr(output, "preempted_req_ids", None)
            if ids is not None:
                ids.update(getattr(scheduler, "_kvcached_priority_preempted_ids", ()))

        build_meta = getattr(Scheduler, "_build_kv_connector_meta", None)
        if build_meta is not None:
            @functools.wraps(build_meta)
            def _patched_build_meta(self, connector, scheduler_output, *args, **kwargs):
                # Older schedulers construct this set from schedule-local
                # victims. Connectors must see external victims before metadata.
                include_preemptions(self, scheduler_output)
                return build_meta(self, connector, scheduler_output, *args, **kwargs)

            Scheduler._build_kv_connector_meta = _patched_build_meta

        @functools.wraps(original_schedule)
        def _patched_schedule(self, *args: Any, **kwargs: Any) -> Any:
            manager = getattr(self, "kv_cache_manager", None)
            if not enable_kvcached() or manager is None:
                return original_schedule(self, *args, **kwargs)
            manager._kvcached_step_need = None
            manager._kvcached_pool_exhausted = False
            manager._kvcached_reclaim_pending = False
            pool = getattr(manager, "block_pool", None)
            begin = getattr(pool, "begin_demand_step", None)
            if begin is not None:
                begin()
            kv: Any = getattr(pool, "kv_cache_manager", None)
            reclaim = getattr(kv, "reclaim_for_priority", None)
            held: list = []
            self._kvcached_priority_preempted_ids = set()
            if reclaim is not None:
                try:
                    # Only priority victims extend the guard. Ordinary deferred
                    # CoW frees must not keep an old allowance alive forever.
                    live = {id(blocks) for _, blocks in getattr(self, "deferred_frees", ())}
                    tickets = [blocks for blocks in getattr(self, "_kvcached_priority_deferred", ())
                               if id(blocks) in live]
                    self._kvcached_priority_deferred = tickets
                    reconcile = getattr(kv, "reconcile_pending_release", None)
                    if reconcile is not None:
                        reconcile(bool(tickets))
                    # Release what higher priorities ask of this instance
                    # before scheduling; the rest is running requests'.
                    running = reclaim()
                    self._kvcached_reclaim_running_pages = running
                    if running > 0:
                        held = _kvcached_preempt_for_priority(self, kv, running)
                        self._kvcached_priority_preempted_ids = {req.request_id for req in held}
                except Exception as error:  # never fail a scheduling step
                    logger.warning("Could not release KV memory for a higher "
                                   "priority: %s", error)
            # vLLM schedules no waiting request in a step that preempted one,
            # so a preempted request never resumes in the same step (a KV
            # connector relies on it). Keep this step's victims out of the
            # waiting queue until it is scheduled.
            waiting: Any = getattr(self, "waiting", None)
            if held and getattr(waiting, "remove_requests", None) is not None:
                waiting.remove_requests(held)
            else:
                held = []
            try:
                output = original_schedule(self, *args, **kwargs)
                include_preemptions(self, output)
                scheduled_tokens = getattr(output, "total_num_scheduled_tokens", None)
                if isinstance(scheduled_tokens, int):
                    peak_tokens = max(
                        int(
                            getattr(
                                manager,
                                "_kvcached_peak_tokens",
                                _EMPTY_CACHE_RECLAIM_MIN_PEAK_TOKENS,
                            )
                        ),
                        scheduled_tokens,
                    )
                    manager._kvcached_peak_tokens = peak_tokens
                    manager._kvcached_last_scheduled_tokens = scheduled_tokens
                    missed_kv = int(manager._kvcached_step_need or 0) > 0 or bool(
                        getattr(manager, "_kvcached_pool_exhausted", False)
                    )
                    has_running = bool(getattr(self, "running", None))
                    if missed_kv and (
                        (scheduled_tokens == 0 and peak_tokens > 0 and not has_running)
                        or peak_tokens
                        >= max(_EMPTY_CACHE_RECLAIM_MIN_PEAK_TOKENS, scheduled_tokens * 2)
                    ):
                        manager._kvcached_reclaim_pending = True
                return output
            finally:
                self._kvcached_priority_preempted_ids = set()
                for request in reversed(held):
                    waiting.prepend_request(request)
                post = getattr(pool, "post_demand_blocks", None)
                if post is not None:
                    try:
                        post(int(manager._kvcached_step_need or 0))
                        post_levels = getattr(kv, "post_reclaimable_levels", None)
                        if post_levels is not None:
                            post_levels()
                    except Exception as error:  # never fail a scheduling step
                        logger.warning("Could not post KV demand: %s", error)

        self._mark_as_patched(_patched_schedule, "scheduler_demand")
        Scheduler.schedule = _patched_schedule  # type: ignore[method-assign]
        return True


class KVCacheManagerAllocateSlotsPatch(VersionAwarePatch, BasePatch):
    """Report an exhausted physical KV pool the way vLLM's scheduler expects.

    vLLM's own block pool can raise from `get_new_blocks()` because its free
    count is process-local and authoritative: if the count says the blocks are
    there, the allocation cannot fail, so the raise is an invariant guard that
    never fires. Under kvcached the same count reads device-wide state shared
    with colocated engines, so it is a snapshot rather than a reservation, and
    a peer can take the last pages before they are claimed. The guard becomes
    reachable.

    The scheduler already handles this exact situation -- `allocate_slots()`
    returning None means "not now", and it preempts a running request and
    retries on the next step, which incidentally releases physical pages back
    to the shared pool. What it does not handle is an exception: `schedule()`
    catches nothing and EngineCore's own handler wraps only `execute_model`,
    so the exception terminates the engine and every in-flight request with
    it.

    Translate only `KVCachePoolExhausted`. Unrelated ValueError exceptions
    remain fatal rather than being downgraded to scheduling misses.
    """

    library = "vllm"
    target_module = "vllm.v1.core.kv_cache_manager"
    target_class = "KVCacheManager"
    patch_name = "allocate_slots"

    def apply(self, kvcache_manager_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_allocate_slots(kvcache_manager_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_allocate_slots(self, kvcache_manager_mod: types.ModuleType) -> bool:
        KVCacheManager = self._get_target_class(kvcache_manager_mod)
        if KVCacheManager is None:
            return False

        original_allocate_slots = getattr(KVCacheManager, "allocate_slots", None)
        if original_allocate_slots is None:
            self.logger.warning(
                "KVCacheManager.allocate_slots was not found; an exhausted "
                "physical KV pool will terminate EngineCore")
            return False
        if self._is_already_patched(original_allocate_slots, "allocate_slots"):
            self.logger.debug("KVCacheManager.allocate_slots already patched")
            return True

        if self.detected_version and VersionRange(VLLM_MRV2_RANGE).contains(self.detected_version):
            from kvcached.integration.vllm.model_runner_v2 import patch_qsa_watermark

            patch_qsa_watermark(KVCacheManager)

        logger = self.logger

        def _patched_allocate_slots(self, *args: Any, **kwargs: Any) -> Any:
            if not enable_kvcached():
                return original_allocate_slots(self, *args, **kwargs)
            attempt = None
            coordinator = getattr(self, "coordinator", None)
            dense = getattr(getattr(coordinator, "block_pool", None), "_dense_blocks", None)
            step_before = dense.step_blocks if dense is not None else 0
            if coordinator is not None:
                from kvcached.integration.vllm.allocation_attempt import AllocationAttempt

                _record_blocks_to_allocate(coordinator)
                coordinator._kvcached_last_need = None
                attempt = getattr(self, "_kvcached_allocation_attempt", None)
                if attempt is None:
                    attempt = AllocationAttempt(coordinator)
                    self._kvcached_allocation_attempt = attempt
                request = args[0] if args else kwargs["request"]
                attempt.begin(request.request_id)
            try:
                result = original_allocate_slots(self, *args, **kwargs)
            except KVCachePoolExhausted as exhausted:
                self._kvcached_pool_exhausted = True
                if attempt is not None:
                    attempt.rollback()
                    if dense is not None:
                        dense.step_blocks = step_before
                # Waiting requests remain queued on None; the scheduler does
                # not free their partially allocated blocks for us.
                logger.warning(
                    "Shared physical KV pool is exhausted; reporting a "
                    "scheduling miss so the engine can preempt and retry: %s",
                    exhausted)
                result = None
            finally:
                if attempt is not None:
                    attempt.end()
            if result is None and getattr(self, "_kvcached_step_need", None) is None:
                # The first request of the step that does not fit; the
                # scheduler patch posts it as the instance's demand.
                self._kvcached_step_need = getattr(
                    coordinator, "_kvcached_last_need", None)
            return result

        self._mark_as_patched(_patched_allocate_slots, "allocate_slots")
        KVCacheManager.allocate_slots = _patched_allocate_slots  # type: ignore[assignment]
        return True


class TritonAttentionPatch(VersionAwarePatch, BasePatch):
    """Build the per-token-head scale views from the KV tensor, not raw storage.

    ``TritonAttentionImpl._ensure_scale_caches`` carves the per-head scale
    planes out of ``kv_cache.untyped_storage()`` under a hard-coded dense
    layout, ignoring both ``stride()`` and ``storage_offset()``. Every kvcached
    KV tensor is a strided view: K and V occupy separate halves of the layer
    buffer, and in the contiguous layout each layer is a slice of one shared
    buffer at a non-zero offset. The computed addresses are therefore wrong --
    below the K/V split they land on some other block's scale padding (a
    consistent, harmless relabeling), above it they land on KV data and corrupt
    it, and in the contiguous layout every layer's scale plane collapses onto
    layer 0's.

    Slicing the tensor carries the strides and the storage offset along, so the
    addresses follow whatever layout is actually in use. For vLLM's own dense
    tensors this yields exactly the same views as upstream. See #424 / #434.
    """

    library = "vllm"
    target_module = "vllm.v1.attention.backends.triton_attn"
    target_class = "TritonAttentionImpl"
    patch_name = "triton_attention_scales"

    def apply(self, triton_attn_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_ensure_scale_caches(triton_attn_mod)

    @version_range(VLLM_ALL_RANGE)
    def patch_ensure_scale_caches(self,
                                  triton_attn_mod: types.ModuleType) -> bool:
        if _uses_packed_attention_kv():
            # vLLM 0.26+'s packed implementation already uses the tensor's
            # actual strides and storage offset. The old 5D patch is invalid.
            return True
        impl_cls = self._get_target_class(triton_attn_mod)
        if impl_cls is None:
            return False
        if not hasattr(impl_cls, "_ensure_scale_caches"):
            # vLLM without per-token-head KV quantization: nothing to patch.
            self.logger.debug("TritonAttentionImpl has no _ensure_scale_caches")
            return True
        if self._is_already_patched(impl_cls, "ensure_scale_caches"):
            return True

        def _ensure_scale_caches(self, kv_cache: Any) -> None:
            import torch

            if self._k_scale_cache is not None:
                return
            # kv_cache is (num_blocks, 2, block_size, num_kv_heads, padded_hs);
            # the last ``scale_pad`` elements of each head hold one float32.
            padded_hs = kv_cache.shape[-1]
            head_size = padded_hs - 4 // kv_cache.element_size()
            self._k_scale_cache = (kv_cache[:, 0, :, :, head_size:].view(
                torch.float32).squeeze(-1))
            self._v_scale_cache = (kv_cache[:, 1, :, :, head_size:].view(
                torch.float32).squeeze(-1))
            self._k_scale_cache.fill_(1.0)
            self._v_scale_cache.fill_(1.0)

        self._mark_as_patched(impl_cls, "ensure_scale_caches")
        impl_cls._ensure_scale_caches = _ensure_scale_caches
        return True
