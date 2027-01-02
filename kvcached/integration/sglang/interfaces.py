# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import math
import os
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union

import torch

from kvcached import runtime_reservations
from kvcached.integration.sglang import memory_reports
from kvcached.integration.sglang.rank_groups import independent_replica
from kvcached.kv_cache_manager import KVCacheManager
from kvcached.kv_geometry import check_page_geometry
from kvcached.observability import (
    RuntimeReservationSnapshot,
    build_runtime_snapshot,
    get_registered_kv_cache_pool_operation_snapshot_dicts,
    get_registered_kv_cache_pool_operation_snapshots,
    get_registered_kv_cache_pool_snapshot_dicts,
    get_registered_kv_cache_pool_snapshots,
)
from kvcached.pool_registry import (
    clear_registered_kv_cache_pools,
    get_registered_kv_cache_pools,
    register_kv_cache_pool,
)
from kvcached.tp_ipc_util import (
    resolve_gpu_device_index,
    start_worker_listener_thread,
    stop_worker_listener_threads,
)
from kvcached.utils import (
    CONTIGUOUS_LAYOUT,
    PAGE_SIZE,
    KVCachedConfigError,
    get_kvcached_logger,
    get_page_size_for_block,
    normalize_gpu_device,
)
from kvcached.vmm_ops import (
    create_kv_tensors,
    init_kvcached as _init_kvcached_impl,
    shutdown_kvcached as _shutdown_kvcached_impl,
)

logger = get_kvcached_logger()


class CompanionHooks(Protocol):
    """What the SGLang scheduler uses of a companion backing.

    A companion is a ``BlockBacking`` bound to a token pool's manager: it
    stores more data under the same page IDs (e.g. QSA's compressed index).
    The manager drives ownership through ``BlockBacking``; the scheduler
    reaches the companion only through these members. QSA's pipeline decode
    reservations (``reserve_pipeline_decode`` and its pair) are QSA's own and
    not part of this interface.
    """

    # Stream that zero-fills newly mapped pages before a forward reads them;
    # None zero-fills on the current stream and waits for it.
    forward_stream: Any

    @property
    def manager(self) -> KVCacheManager:
        """The companion's own physical pool: priority reclaim and kvctl."""

    def post_demand(self, need: int, *, allocated: int = 0, failed: Any = None,
                    prefill_need: int = 0) -> None:
        """Publish the round's physical demand for the primary and companion.

        ``need`` and ``allocated`` count primary blocks; ``failed`` is the
        first rejected prefill allocation, if any.
        """

    def fence_unpublished_writes(self) -> None:
        """Wait for writes to pages a rolled-back batch is about to return."""

    def shrink_geometry(self) -> Tuple[Dict[int, int], int, int]:
        """Size prefix eviction while the companion's pool shrinks.

        Returns the live page IDs on each mapped physical page (empty when
        none is mapped), the most physical pages one page ID spans, and the
        backing units one physical page holds.
        """

_kvcached_initialized: bool = False
_startup_cleanup_pending = False
_kvcached_device = None
_async_sched = False
_contiguous_layout = CONTIGUOUS_LAYOUT
_world_size: int = 1
_pp_rank: int = 0
_defer_physical_release = False
_pipeline_release_barrier: Optional[Callable[[], None]] = None
_restore_replica: Optional[Callable[[], None]] = None

# Single source of truth for what this shim accepts. The capability record
# in kvcached.observability reports these, so the guards below and the
# reported record cannot drift apart. SUPPORTED_KV_LAYOUTS is enforced for
# MHA/GQA only; the MLA path ignores the layout argument.
SUPPORTED_ATTENTION_TYPES = ("MHA", "GQA", "MLA")
SUPPORTED_KV_LAYOUTS = ("NHD", "HND", "VECTORIZED_5D")


def per_layer_layout_available() -> bool:
    """Whether this worker can use dense per-layer views for a resident pool."""
    if _kvcached_initialized:
        return not _contiguous_layout
    return os.getenv("KVCACHED_CONTIGUOUS_LAYOUT", "").lower() != "true"


def _bind_replica() -> Optional[Callable[[], None]]:
    """Bind an independent scheduler before it creates a pool or listener."""
    index = independent_replica()
    if not index:
        return None

    from kvcached import tp_ipc_util, utils

    base = utils.DEFAULT_IPC_NAME
    previous = os.environ.get("KVCACHED_IPC_NAME")
    directory = tp_ipc_util.SOCKET_DIR
    name = utils.replica_ipc_name(base, index)
    tp_ipc_util.SOCKET_DIR = utils.get_tp_socket_dir(name)
    utils.DEFAULT_IPC_NAME = name
    os.environ["KVCACHED_IPC_NAME"] = name

    def restore() -> None:
        tp_ipc_util.SOCKET_DIR = directory
        utils.DEFAULT_IPC_NAME = base
        if previous is None:
            os.environ.pop("KVCACHED_IPC_NAME", None)
        else:
            os.environ["KVCACHED_IPC_NAME"] = previous

    return restore


def init_kvcached(
    tp_rank: int = 0,
    world_size: int = 1,
    pp_rank: int = 0,
    device: Optional[str] = None,
    async_sched: bool = False,
    defer_physical_release: bool = False,
    *,
    contiguous_layout: Optional[bool] = None,
) -> None:
    global _kvcached_initialized, _kvcached_device, _async_sched, _world_size, _pp_rank
    global _contiguous_layout, _defer_physical_release, _restore_replica
    global _startup_cleanup_pending
    if _startup_cleanup_pending:
        raise RuntimeError("Retry shutdown_kvcached() to complete listener cleanup before initialization")
    if _kvcached_initialized:
        if contiguous_layout is not None and contiguous_layout != _contiguous_layout:
            raise KVCachedConfigError("Cannot change KV layout after worker initialization")
        if async_sched and not _async_sched:
            raise KVCachedConfigError("Worker was initialized without synchronization before physical unmap")
        if defer_physical_release != _defer_physical_release:
            raise RuntimeError("Cannot change SGLang physical-release policy after initialization")
        return

    if device is None:
        device = f"cuda:{torch.cuda.current_device()}"
    device = normalize_gpu_device(device)

    layout = _contiguous_layout if contiguous_layout is None else contiguous_layout
    restore = _bind_replica()
    try:
        _init_kvcached_impl(device, PAGE_SIZE, layout)
    except BaseException:
        if restore is not None:
            restore()
        raise
    _restore_replica = restore
    if world_size > 1:
        try:
            start_worker_listener_thread(
                tp_rank,
                pp_rank,
                device_index=resolve_gpu_device_index(device),
            )
        except BaseException:
            # Keep the replica bound until all listeners have drained.
            _startup_cleanup_pending = True
            shutdown_kvcached()
            raise

    _contiguous_layout = layout
    _kvcached_initialized = True
    _kvcached_device = device
    _async_sched = async_sched
    _world_size = world_size
    _pp_rank = pp_rank
    _defer_physical_release = defer_physical_release


def shutdown_kvcached() -> bool:
    """Release KV resources, or return False if an active listener needs a retry."""
    global _kvcached_initialized, _kvcached_device, _async_sched, _contiguous_layout
    global _defer_physical_release, _pipeline_release_barrier, _restore_replica
    global _startup_cleanup_pending
    if not _kvcached_initialized and not _startup_cleanup_pending:
        memory_reports.stop_worker()
        clear_registered_kv_cache_pools(integration="sglang")
        runtime_reservations.clear_runtime_owned_reservations(integration="sglang")
        return True

    if not stop_worker_listener_threads():
        logger.warning("KV shutdown deferred: a worker IPC listener is still active")
        return False
    _shutdown_kvcached_impl()
    if _restore_replica is not None:
        _restore_replica()
        _restore_replica = None
    clear_registered_kv_cache_pools(integration="sglang")
    runtime_reservations.clear_runtime_owned_reservations(integration="sglang")
    memory_reports.stop_worker()
    _kvcached_initialized = False
    _startup_cleanup_pending = False
    _contiguous_layout = CONTIGUOUS_LAYOUT
    _kvcached_device = None
    _async_sched = False
    _defer_physical_release = False
    _pipeline_release_barrier = None
    return True


def set_pipeline_release_barrier(barrier: Callable[[], None]) -> None:
    """Install scheduler stream fences before the PP loop can send outputs."""
    global _pipeline_release_barrier
    if not _defer_physical_release:
        raise RuntimeError("PP storage requires deferred physical release at initialization")
    managers = [manager for manager, _ in get_registered_kv_cache_pools(integration="sglang")]
    if any(
        not manager.defer_physical_release or getattr(manager, "_uses_worker_ipc", False)
        for manager in managers
    ):
        raise RuntimeError("PP storage requires rank-local deferred-release pools")
    _pipeline_release_barrier = barrier
    for manager in managers:
        manager.physical_release_barrier = barrier


def register_runtime_owned_reservation(
    device: str, pool_name: str, num_bytes: int, *, owner: Any,
) -> None:
    """Report live runtime-owned bytes; registration does not resize KV pools."""
    runtime_reservations.register_runtime_owned_reservation(
        device, pool_name, num_bytes, owner=owner, integration="sglang")
    memory_reports.notify_worker()


def get_runtime_owned_reservation_breakdown(device: str) -> Dict[str, int]:
    """Return reported runtime bytes by pool category for this integration."""
    return runtime_reservations.get_runtime_owned_reservation_breakdown(
        device, integration="sglang")


def get_runtime_owned_reservation_bytes(device: str) -> int:
    """Return reported runtime bytes on one device for this integration."""
    return runtime_reservations.get_runtime_owned_reservation_bytes(
        device, integration="sglang")


def runtime_reservation_snapshots(
    device: Optional[str] = None,
) -> List[RuntimeReservationSnapshot]:
    """Return immutable runtime reservation reports for this integration."""
    return runtime_reservations.get_runtime_reservation_snapshots(
        integration="sglang", device=device)


def runtime_reservation_snapshot_dicts(
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return JSON-serializable runtime reservation reports."""
    return runtime_reservations.get_runtime_reservation_snapshot_dicts(
        integration="sglang", device=device)


def observability_snapshot():
    """Return a read-only snapshot of the SGLang integration state."""
    return build_runtime_snapshot(
        engine="sglang",
        initialized=_kvcached_initialized,
        device=_kvcached_device,
        world_size=_world_size,
        pp_rank=_pp_rank,
        async_sched=_async_sched,
        contiguous_layout=_contiguous_layout,
    )


def observability_snapshot_dict() -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of the SGLang integration state."""
    return observability_snapshot().to_dict()


def kv_cache_pool_snapshots():
    """Return read-only snapshots for all live SGLang KV pools."""
    return get_registered_kv_cache_pool_snapshots(integration="sglang")


def kv_cache_pool_snapshot_dicts() -> List[Dict[str, Any]]:
    """Return JSON-serializable snapshots for all live SGLang KV pools."""
    return get_registered_kv_cache_pool_snapshot_dicts(integration="sglang")


def kv_cache_pool_operation_snapshots():
    """Return operation snapshots for all live SGLang KV pools."""
    return get_registered_kv_cache_pool_operation_snapshots(integration="sglang")


def kv_cache_pool_operation_snapshot_dicts() -> List[Dict[str, Any]]:
    """Return JSON-serializable operation snapshots for live SGLang KV pools."""
    return get_registered_kv_cache_pool_operation_snapshot_dicts(integration="sglang")


def alloc_kv_cache(
    kvcache_shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: str,
    num_layers: int,
    page_size: int = 1,
    attention_type: str = "MHA",  # MHA, GQA, or MLA.
    kv_layout: str = "NHD",  # NHD: (num_tokens, head_num, head_dim)
    group_id: int = 0,
    per_layer: bool = False,
) -> Union[Tuple[List[torch.Tensor], List[torch.Tensor]], List[torch.Tensor]]:
    """Allocate KV cache tensors for MHA/GQA (separate K/V) or MLA (single buffer per layer).

    For MHA/GQA, returns ``(k_tensors, v_tensors)``. For MLA, returns a single list of
    per-layer buffers of shape ``(num_tokens, 1, kv_cache_dim)``.
    """
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    if attention_type not in SUPPORTED_ATTENTION_TYPES:
        raise ValueError(f"Attention type {attention_type} is not supported.")

    is_mla = attention_type == "MLA"
    if not is_mla and kv_layout not in SUPPORTED_KV_LAYOUTS:
        raise ValueError(f"KV layout {kv_layout} is not supported.")

    num_k_or_v = 1 if is_mla else 2
    requested_num_tokens = kvcache_shape[0]

    if len(kvcache_shape) <= 2:
        raise ValueError(f"Unsupported kv cache shape: {kvcache_shape}")

    if num_layers <= 0:
        # SGLang builds zero-layer attention pools for models without
        # full-attention layers (e.g. the full-attention sub-pool of a pure
        # Mamba2 model's HybridLinearKVPool). Those pools own no KV memory,
        # so there is nothing to allocate; the per-layer sizing below would
        # divide by zero. Callers must skip allocation instead (the elastic
        # pools do), mirroring native SGLang, which allocates no buffers for
        # zero-layer pools.
        raise ValueError(
            f"num_layers must be positive, got {num_layers}. A zero-layer "
            "attention pool owns no KV memory; skip alloc_kv_cache() for it.")

    assert torch.cuda.is_available(), "GPU backend is not available via torch.cuda."
    device = normalize_gpu_device(device)
    if ":" not in device:
        device = f"{device}:{resolve_gpu_device_index(device)}"

    # SGLang named it "page" to be consistent with PagedAttention. But we call
    # it "block" to distinguish a KV cache block and a physical memory page.
    block_size = page_size
    dense_per_layer = per_layer or not _contiguous_layout
    vector_x = 0
    if not is_mla and kv_layout != "NHD":
        if len(kvcache_shape) != 3:
            raise ValueError(
                f"KV layout {kv_layout} expects a 3D (num_tokens, head_num, head_dim) "
                f"kvcache_shape, got {kvcache_shape}"
            )
        if block_size <= 0 or requested_num_tokens % block_size != 0:
            raise ValueError(
                f"KV layout {kv_layout} requires num_tokens ({requested_num_tokens}) "
                f"divisible by page_size ({block_size})"
            )
        if not dense_per_layer:
            raise ValueError(
                f"KV layout {kv_layout} requires per_layer=True or "
                "KVCACHED_CONTIGUOUS_LAYOUT=false"
            )
        if kv_layout == "VECTORIZED_5D":
            if dtype.itemsize <= 0 or 16 % dtype.itemsize != 0:
                raise ValueError(
                    f"KV layout VECTORIZED_5D does not support dtype {dtype}"
                )
            vector_x = 16 // dtype.itemsize
            if block_size % vector_x != 0 or kvcache_shape[2] % vector_x != 0:
                raise ValueError(
                    f"KV layout VECTORIZED_5D requires page_size ({block_size}) and "
                    f"head_dim ({kvcache_shape[2]}) divisible by {vector_x}"
                )
    block_mem_size = block_size * math.prod(kvcache_shape[1:]) * dtype.itemsize
    physical_page_size = get_page_size_for_block(block_mem_size, PAGE_SIZE)

    gpu_mem_bytes = torch.cuda.get_device_properties(device).total_memory
    # This adapter accounts only for the DeepSeek-V4 pools it recognizes.
    # Other shared reports may already be included by the engine profiler.
    runtime_reserved_bytes = sum(
        num_bytes for pool_name, num_bytes in get_runtime_owned_reservation_breakdown(device).items()
        if pool_name.startswith("dsv4.")
    )
    if runtime_reserved_bytes:
        gpu_mem_bytes = max(0, gpu_mem_bytes - runtime_reserved_bytes)
        logger.info(
            "Reserved %.2f GB for runtime-owned DeepSeek-V4 pools on %s; "
            "remaining kvcached backing budget is %.2f GB",
            runtime_reserved_bytes / (1024**3), device, gpu_mem_bytes / (1024**3))
    gpu_mem_bytes_per_layer_k_or_v = gpu_mem_bytes // num_layers // num_k_or_v
    # Round down to 2 * physical_page_size for MLA backend.
    # The get_v_base_offset() requires the ftensor size (which equals
    # gpu_mem_bytes_per_layer_k_or_v * num_k_or_v) to be a multiple of
    # 2 * physical_page_size. When num_k_or_v == 1 (MLA), we must align this
    # value directly. For MHA/GQA (num_k_or_v == 2), one page suffices because
    # ftensor_bytes = 2 * aligned_value is automatically two-page-aligned.
    alignment = 2 * physical_page_size if is_mla else physical_page_size
    gpu_mem_bytes_per_layer_k_or_v = (gpu_mem_bytes_per_layer_k_or_v // alignment) * alignment

    raw_kv_tensors = create_kv_tensors(
        gpu_mem_bytes_per_layer_k_or_v * num_k_or_v, dtype.itemsize, device, num_layers,
        num_kv_buffers=num_k_or_v, group_id=group_id,
        page_size=physical_page_size, **({"per_layer": True} if per_layer else {}),
    )

    num_blocks_per_layer = gpu_mem_bytes_per_layer_k_or_v // block_mem_size
    num_tokens = num_blocks_per_layer * block_size
    if requested_num_tokens > num_tokens:
        logger.warning(
            f"Requested {requested_num_tokens} tokens, but only {num_tokens} tokens are available."
        )

    actual_kvcache_shape: List[int] = list(kvcache_shape)
    actual_kvcache_shape[0] = block_size * num_blocks_per_layer

    if is_mla:
        kv_tensors: List[torch.Tensor] = []
        if per_layer or not _contiguous_layout:
            num_eles = math.prod(actual_kvcache_shape)
            for t in raw_kv_tensors:
                kv_tensors.append(t.view(dtype=dtype)[:num_eles].view(actual_kvcache_shape))
        else:
            contiguous_shape = (num_tokens, num_layers, *actual_kvcache_shape[1:])
            num_eles = math.prod(contiguous_shape)
            contiguous_tensor = raw_kv_tensors[0].view(dtype=dtype)[:num_eles].view(contiguous_shape)
            for i in range(num_layers):
                kv_tensors.append(contiguous_tensor[:, i, :, :])
        return kv_tensors

    k_tensors, v_tensors = [], []

    if dense_per_layer:
        # In the per-layer FTensors, K occupies [0, v_offset) and V
        # occupies [v_offset, 2*v_offset) where v_offset equals
        # gpu_mem_bytes_per_layer_k_or_v. Slice K from 0 and V from
        # v_offset_eles so each plane stays dense while respecting the real
        # V offset and any layout-specific K/V shape difference.
        if kv_layout == "HND":
            k_shape: Tuple[int, ...] = (
                num_blocks_per_layer,
                kvcache_shape[1],
                block_size,
                kvcache_shape[2],
            )
            v_shape: Tuple[int, ...] = k_shape
        elif kv_layout == "VECTORIZED_5D":
            k_shape = (
                num_blocks_per_layer,
                kvcache_shape[1],
                kvcache_shape[2] // vector_x,
                block_size,
                vector_x,
            )
            v_shape = (
                num_blocks_per_layer,
                kvcache_shape[1],
                block_size // vector_x,
                kvcache_shape[2],
                vector_x,
            )
        else:
            k_shape = tuple(actual_kvcache_shape)
            v_shape = k_shape
        v_offset_eles = gpu_mem_bytes_per_layer_k_or_v // dtype.itemsize
        k_eles = math.prod(k_shape)
        v_eles = math.prod(v_shape)
        for t in raw_kv_tensors:
            flat = t.view(dtype=dtype)
            k_tensors.append(flat[:k_eles].view(k_shape))
            v_tensors.append(flat[v_offset_eles : v_offset_eles + v_eles].view(v_shape))
    else:
        contiguous_shape = (num_tokens, num_layers, num_k_or_v, *actual_kvcache_shape[1:])
        num_eles = math.prod(contiguous_shape)
        contiguous_tensor = raw_kv_tensors[0].view(dtype=dtype)[:num_eles].view(contiguous_shape)
        for i in range(num_layers):
            k_tensors.append(contiguous_tensor[:, i, 0, :, :])
            v_tensors.append(contiguous_tensor[:, i, 1, :, :])

    return k_tensors, v_tensors


def alloc_per_layer_page_buffers(
    *,
    num_pages: int,
    bytes_per_page: int,
    num_layers: int,
    device: str,
    group_id: int,
    allow_subpage: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Reserve a dense byte view of each layer, indexed by native token page."""
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")
    if _contiguous_layout:
        raise RuntimeError(
            "Per-layer pooling requires KVCACHED_CONTIGUOUS_LAYOUT=false"
        )
    if num_pages <= 0 or bytes_per_page <= 0 or num_layers <= 0:
        raise ValueError(
            "Per-layer pool dimensions must be positive: "
            f"num_pages={num_pages}, bytes_per_page={bytes_per_page}, "
            f"num_layers={num_layers}"
        )

    device = normalize_gpu_device(device)
    page_size = get_page_size_for_block(bytes_per_page, PAGE_SIZE)
    geometry_error = check_page_geometry(bytes_per_page, page_size, 1)
    if geometry_error is not None:
        raise KVCachedConfigError(geometry_error)
    visible_bytes = num_pages * bytes_per_page
    if visible_bytes < page_size and not allow_subpage:
        raise ValueError(
            "Per-layer pool must span at least one physical page to "
            "reserve its null block: "
            f"pool_bytes={visible_bytes}, page_bytes={page_size}. "
            "Increase the cache size or reduce KVCACHED_PAGE_SIZE_MB."
        )
    per_layer_bytes = ((visible_bytes + page_size - 1) // page_size) * page_size
    raw_tensors = create_kv_tensors(
        per_layer_bytes,
        torch.uint8.itemsize,
        device,
        num_layers,
        num_kv_buffers=1,
        group_id=group_id,
        unified_pool=True,
        page_size=page_size,
    )
    if len(raw_tensors) != num_layers:
        raise RuntimeError(
            "Expected one VMM tensor per layer, "
            f"got {len(raw_tensors)} for {num_layers} layers"
        )

    buffers = [
        tensor.view(dtype=torch.uint8)[:visible_bytes].view(num_pages, bytes_per_page)
        for tensor in raw_tensors
    ]
    if not all(buffer.is_contiguous() for buffer in buffers):
        raise RuntimeError("Per-layer VMM buffers are not contiguous")
    return buffers, raw_tensors


alloc_dsv4_swa_cache = alloc_per_layer_page_buffers


def alloc_mamba_states(
    *,
    num_slots: int,
    num_mamba_layers: int,
    cache_params: Any,
    device: str,
    group_id: int = 0,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Allocate kvcached-backed mamba conv + temporal state tensors with a
    super-cell layout.

    Per-slot byte layout within each (slot, layer) super-cell:

        [ conv[0] bytes | conv[1] bytes | ... | temporal bytes ]

    One mamba slot == one kvcached block; a single ``map_to_kv_tensors`` call
    backs every state kind for that slot across all layers simultaneously.

    Two layouts are supported:

    * Contiguous (``KVCACHED_CONTIGUOUS_LAYOUT=true``): all mamba layers
      share a single VM reservation, so the returned ``conv_state``
      entries and ``temporal_state`` are single ``(num_mamba_layers,
      num_slots, *shape)`` tensors — identical in shape to the native
      ``MambaPool`` buffers.

    * Non-contiguous (``KVCACHED_CONTIGUOUS_LAYOUT=false``, or automatic when
      conv-state slot offsets exceed a kernel's ``uint32`` limit): each layer
      has its own VM reservation, so a single tensor that spans all
      layers is impossible.  ``conv_state`` is a ``List[List[Tensor]]``
      (outer = conv shape, inner = layer; each inner tensor has shape
      ``(num_slots, *shape)``) and ``temporal_state`` is a
      ``List[Tensor]`` (one per layer, shape ``(num_slots,
      *temporal_shape)``).  The caller is responsible for adapting the
      ``MambaPool.State`` API; SGLang's ``at_layer_idx`` path works
      naturally because it only requests per-layer slices, but
      multi-layer code paths (e.g. ``update_mamba_state_after_mtp_verify``
      in the speculative-decode backend) require contiguous layout.

    Returns:
        (conv_state, temporal_state, layout_info) where layout_info
        carries an ``is_contiguous`` flag so callers can branch on the
        returned shapes.
    """
    if not _kvcached_initialized:
        raise RuntimeError(
            "kvcached is not initialized. Please call init_kvcached() first.")

    assert torch.cuda.is_available(), "GPU backend is not available via torch.cuda."
    device = normalize_gpu_device(device)

    conv_shapes = [tuple(s) for s in cache_params.shape.conv]
    temporal_shape = tuple(cache_params.shape.temporal)
    conv_dtype = cache_params.dtype.conv
    ssm_dtype = cache_params.dtype.temporal

    def _align_up(x: int, a: int) -> int:
        return (x + a - 1) // a * a

    # Pack state kinds end-to-end per slot; track per-kind byte offsets.
    conv_offsets: List[int] = []
    offset = 0
    for shape in conv_shapes:
        offset = _align_up(offset, conv_dtype.itemsize)
        conv_offsets.append(offset)
        offset += int(math.prod(shape)) * conv_dtype.itemsize
    offset = _align_up(offset, ssm_dtype.itemsize)
    temporal_offset = offset
    offset += int(math.prod(temporal_shape)) * ssm_dtype.itemsize

    max_align = max(conv_dtype.itemsize, ssm_dtype.itemsize)
    raw_cell_size = _align_up(offset, max_align)
    # Mamba already pads each slot to a page divisor below. When the default
    # page is too small, round the slot to a whole page before selection so
    # padding can use the next page size (e.g. 2.5 MiB -> 4 MiB, not 6 MiB).
    page_size = get_page_size_for_block(_align_up(raw_cell_size, PAGE_SIZE), PAGE_SIZE)

    if raw_cell_size > page_size:
        raise RuntimeError(
            f"Mamba per-slot super-cell ({raw_cell_size} bytes) exceeds "
            f"kvcached PAGE_SIZE ({page_size} bytes). Raise "
            "KVCACHED_PAGE_SIZE_MB so a single physical page can back at "
            "least one slot.")

    # Pad cell_size up to a divisor of page_size so blocks_per_page is an
    # integer with no straddle-skipping.  Reason: kvcached's PageAllocator
    # delivers floor(page_size / block_mem_size) blocks per page when
    # block_mem_size does not divide page_size evenly (straddling block IDs
    # are dropped by Page.get_block_range).  Passing num_blocks=num_slots to
    # KVCacheManager over-promises capacity — the manager then tracks
    # mem_size = num_slots * raw_cell_size per layer but PageAllocator can
    # only supply floor(mem_size / page_size) blocks, which falls short of
    # num_slots.  The scheduler then hits "Not enough space for mamba
    # cache" long before the real pool is full.
    #
    # Padding to the smallest divisor of page_size >= raw_cell_size makes
    # blocks_per_page a clean integer; num_slots blocks are actually
    # deliverable.  Raising KVCACHED_PAGE_SIZE_MB exposes finer divisors
    # (e.g. 6 MB has a 1.5 MB divisor) and reduces the virtual overhead.
    def _smallest_divisor_ge(n: int, lower: int) -> int:
        best = n
        i = 1
        while i * i <= n:
            if n % i == 0:
                if i >= lower:
                    best = min(best, i)
                j = n // i
                if j >= lower:
                    best = min(best, j)
            i += 1
        return best

    cell_size = _smallest_divisor_ge(page_size, raw_cell_size)
    per_layer = not _contiguous_layout
    is_kda = getattr(cache_params, "is_kda", type(cache_params).__name__ == "KimiLinearCacheParams")
    if (any(math.prod(shape) for shape in conv_shapes)
            and not torch.version.hip
            and not is_kda):
        # CUDA causal_conv1d uses uint32 offsets; KDA's Triton update uses int64.
        uint32_max = (1 << 32) - 1
        last_slot = num_slots - 1
        layer_conv_stride = cell_size // conv_dtype.itemsize
        contig_conv_stride = num_mamba_layers * layer_conv_stride
        if last_slot * layer_conv_stride > uint32_max:
            max_slots = uint32_max // layer_conv_stride
            raise KVCachedConfigError(
                f"Mamba group {group_id}: slot {last_slot} exceeds uint32 "
                f"conv-state indexing even in per-layer layout; set "
                f"--max-mamba-cache-size <= {max_slots}."
            )
        if not per_layer and last_slot * contig_conv_stride > uint32_max:
            logger.info(
                "Mamba group %d: switching to per-layer layout because slot %d * "
                "stride %d exceeds uint32 conv-state limit",
                group_id, last_slot, contig_conv_stride,
            )
            per_layer = True

    if cell_size != raw_cell_size:
        overhead = (cell_size - raw_cell_size) * num_mamba_layers * num_slots
        logger.info(
            f"[kvcached] Elastic mamba cell padded: "
            f"raw={raw_cell_size}B -> {cell_size}B "
            f"(divisor of PAGE_SIZE={page_size}B). Virtual overhead: "
            f"{overhead / (1024**3):.2f} GB. Raise KVCACHED_PAGE_SIZE_MB "
            "for finer divisors if needed.")

    # create_kv_tensors expects per-layer size aligned to page_size.
    per_layer_bytes = num_slots * cell_size
    per_layer_bytes_aligned = _align_up(per_layer_bytes, page_size)

    # Non-contiguous layout requires unified_pool=True so the per-layer
    # FTensor map path skips the K/V split (which assumes a 2-buffer layout
    # via get_v_base_offset and asserts num_eles % (2*kPageSize) == 0).
    # Each FTensor here is a single-buffer mamba state, so unified_pool=True
    # makes map_to_kv_tensors map exactly one VMM page per offset per
    # layer.  In contiguous mode, the C++ ignores unified_pool and uses
    # the compound-page path instead, so the flag is harmless there.
    raw_tensors = create_kv_tensors(
        per_layer_bytes_aligned, torch.int8.itemsize, device,
        num_mamba_layers, num_kv_buffers=1, group_id=group_id,
        unified_pool=per_layer, per_layer=per_layer,
        page_size=page_size,
    )

    layout_info: Dict[str, Any] = {
        "cell_size": cell_size,
        "num_slots": num_slots,
        "num_mamba_layers": num_mamba_layers,
        "conv_offsets": conv_offsets,
        "temporal_offset": temporal_offset,
        "is_contiguous": not per_layer,
    }

    if not per_layer:
        # Contiguous layout hands back a single flat int8 FTensor covering
        # all mamba layers: bytes laid out as [slot][layer][cell].
        flat_int8 = raw_tensors[0]

        def _view_state_contig(shape: Tuple[int, ...], dtype: torch.dtype,
                               offset_bytes: int) -> torch.Tensor:
            dtype_size = dtype.itemsize
            assert offset_bytes % dtype_size == 0
            assert cell_size % dtype_size == 0

            inner_stride: List[int] = []
            running = 1
            for d in reversed(shape):
                inner_stride.insert(0, running)
                running *= d

            size = (num_mamba_layers, num_slots, *shape)
            strides = [
                cell_size // dtype_size,
                (num_mamba_layers * cell_size) // dtype_size,
                *inner_stride,
            ]
            return torch.as_strided(
                flat_int8.view(dtype=dtype),
                size=size,
                stride=strides,
                storage_offset=offset_bytes // dtype_size,
            )

        conv_state: Any = [
            _view_state_contig(shape, conv_dtype, conv_offsets[i])
            for i, shape in enumerate(conv_shapes)
        ]
        temporal_state: Any = _view_state_contig(temporal_shape, ssm_dtype,
                                                 temporal_offset)
        return conv_state, temporal_state, layout_info

    # Non-contiguous layout: one int8 FTensor per layer, each laid out as
    # [slot][cell].  We build per-layer (num_slots, *shape) views — no single
    # tensor can span layers because each layer has its own VM reservation.
    def _view_state_per_layer(layer_ftensor: torch.Tensor,
                              shape: Tuple[int, ...], dtype: torch.dtype,
                              offset_bytes: int) -> torch.Tensor:
        dtype_size = dtype.itemsize
        assert offset_bytes % dtype_size == 0
        assert cell_size % dtype_size == 0

        inner_stride: List[int] = []
        running = 1
        for d in reversed(shape):
            inner_stride.insert(0, running)
            running *= d

        size = (num_slots, *shape)
        strides = [
            cell_size // dtype_size,
            *inner_stride,
        ]
        return torch.as_strided(
            layer_ftensor.view(dtype=dtype),
            size=size,
            stride=strides,
            storage_offset=offset_bytes // dtype_size,
        )

    # conv_state_per_layer[shape_idx][layer_idx] -> (num_slots, *shape)
    conv_state_per_layer: List[List[torch.Tensor]] = [
        [
            _view_state_per_layer(raw_tensors[layer_idx], shape, conv_dtype,
                                  conv_offsets[shape_idx])
            for layer_idx in range(num_mamba_layers)
        ] for shape_idx, shape in enumerate(conv_shapes)
    ]
    # temporal_state_per_layer[layer_idx] -> (num_slots, *temporal_shape)
    temporal_state_per_layer: List[torch.Tensor] = [
        _view_state_per_layer(raw_tensors[layer_idx], temporal_shape,
                              ssm_dtype, temporal_offset)
        for layer_idx in range(num_mamba_layers)
    ]
    return conv_state_per_layer, temporal_state_per_layer, layout_info


def get_kv_cache_manager(
    num_blocks: int,
    block_size: int,
    cell_size: int,
    num_layers: int,
    reserve_null_block: bool = True,
    num_kv_buffers: int = 2,
    group_id: int = 0,
    pool_name: Optional[str] = None,
    logical_num_blocks: Optional[int] = None,
    max_block_id: Optional[int] = None,
    permanent_block_ids: tuple[int, ...] = (),
    enable_page_prealloc: Optional[bool] = None,
    defer_prealloc_until_bound: bool = False,
    defer_initial_preallocation: bool = False,
    per_layer: bool = False,
) -> KVCacheManager:
    if not _kvcached_initialized:
        raise RuntimeError("kvcached is not initialized. Please call init_kvcached() first.")

    # Each SGLang TP worker owns and drives its local pool. Keep the real TP
    # world size in init_kvcached() for rank-aware IPC listener setup, but do
    # not broadcast this worker's local map/unmap operations to its peers.
    manager = KVCacheManager(
        num_blocks,
        block_size,
        cell_size,
        num_layers,
        world_size=1,
        pp_rank=_pp_rank,
        async_sched=_async_sched and not _defer_physical_release,
        reserve_null_block=reserve_null_block,
        num_kv_buffers=num_kv_buffers,
        group_id=group_id,
        pool_name=pool_name,
        logical_num_blocks=logical_num_blocks,
        max_block_id=max_block_id,
        permanent_block_ids=permanent_block_ids,
        **({"enable_page_prealloc": enable_page_prealloc} if enable_page_prealloc is not None else {}),
        **({"defer_prealloc_until_bound": True} if defer_prealloc_until_bound else {}),
        defer_initial_preallocation=defer_initial_preallocation,
        # SWA and Mamba pools differ in size from the full-attention pool:
        # each needs its own limit and usage, i.e. its own segment.
        own_segment=True,
        contiguous_layout=_contiguous_layout and not per_layer,
        page_size=get_page_size_for_block(block_size * cell_size, PAGE_SIZE),
        defer_physical_release=_defer_physical_release,
    )
    if _defer_physical_release:
        # During construction there is no PP output ring. Once the loop starts,
        # its stream fence replaces this initialization-only device barrier.
        manager.physical_release_barrier = _pipeline_release_barrier or (
            lambda: torch.cuda.synchronize(_kvcached_device)
        )
    register_kv_cache_pool(
        manager,
        integration="sglang",
    )
    return manager
