# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""vLLM 0.29 raw KV allocation, retaining native view and binding semantics."""

from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial, wraps
from math import gcd, lcm, prod
from typing import Any, Callable

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.kv_geometry import (
    check_page_geometry,
    has_zero_capacity_pages,
    select_page_size,
)
from kvcached.utils import (
    CONTIGUOUS_LAYOUT,
    PAGE_SIZE,
    KVCachedConfigError,
    get_page_size_for_block,
)

_persistent_allocation: ContextVar[bool] = ContextVar("kvcached_mrv2_allocation", default=False)
_pipeline_dsa_strides: ContextVar[dict[tuple[int, int], tuple[int, int]] | None] = ContextVar(
    "kvcached_pipeline_dsa_strides", default=None)
_pipeline_engine: ContextVar[Any] = ContextVar("kvcached_pipeline_engine")


def _get_worker_total_memory_bytes(worker: Any) -> int:
    """Read device geometry without using mutable whole-device free memory."""
    import torch

    try:
        properties = torch.cuda.get_device_properties(worker.device)
        return int(properties.total_memory)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return int(torch.cuda.mem_get_info()[1])


def _worker_dsa_memory(worker):
    import time

    from kvcached import vmm_ops

    deadline = time.monotonic() + 10.0
    delay = 0.002
    while (state := vmm_ops.startup_physical_budget_state(0)) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for a fresh GPU budget while planning sparse pipeline KV")
        time.sleep(min(delay, remaining))
        delay = min(2 * delay, 0.05)
    room = state["budget_bytes"] - state["charged_bytes"] - state["watermark_bytes"]
    allowance = state["instance_limit_bytes"] - state["instance_charged_bytes"]
    return _get_worker_total_memory_bytes(worker), max(0, room), max(0, allowance)


def _pipeline_dsa_plan(worker_specs, available_memory, block_override, max_model_len, auto_fit):
    """Choose stage strides with matching usable IDs before vLLM budgets the pipeline."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    owners = [worker.values() for worker in worker_specs if worker]
    specs = {spec for worker in owners for spec in worker}
    if (not specs or any(type(spec) is not MLAAttentionSpec for spec in specs)
            or len({spec.block_size for spec in specs}) != 1 or len({spec.page_size_bytes for spec in specs}) < 2):
        return {}, available_memory
    rows = [spec.state_content_size_bytes for spec in specs if spec.cache_dtype_str == "fp8_ds_mla"]
    if not rows:
        return {}, available_memory
    block_size = next(iter(specs)).block_size
    alignment = _dsa_stride_alignment(specs, block_size, rows)
    # Read the worker's virtual limit and current headroom in one startup RPC.
    # The snapshot selects placement; later physical grants still drive growth.
    memory = _pipeline_engine.get().model_executor.collective_rpc(_worker_dsa_memory)
    if len(memory) != len(worker_specs) or any(total <= 0 for total, _, _ in memory):
        raise KVCachedConfigError("Missing worker device capacity for the packed FP8 MLA pipeline")
    budgets: dict[tuple[int, int], int] = {}
    devices: dict[tuple[int, int], int] = {}
    headroom: dict[tuple[int, int], int] = {}
    allowances: dict[tuple[int, int], int] = {}
    worker_keys = []
    for worker, budget, (total, room, allowance) in zip(worker_specs, available_memory, memory):
        key = (sum(spec.page_size_bytes for spec in worker.values()), len(worker))
        worker_keys.append(key)
        if worker:
            budgets[key] = min(budget, budgets.get(key, budget))
            devices[key] = min(total, devices.get(key, total))
            headroom[key] = min(room, headroom.get(key, room))
            allowances[key] = min(allowance, allowances.get(key, allowance))

    # At this upper bound every stage has one identical VMM unit per owner.
    upper_unit = max((size + count * alignment - 1) // (count * alignment)
                     for size, count in budgets) * alignment
    choices: dict[tuple[int, int], dict[Fraction, tuple[int, int]]] = {}
    for size, count in budgets:
        by_ratio: dict[Fraction, tuple[int, int]] = {}
        start = (size + alignment - 1) // alignment * alignment
        for stride in range(start, upper_unit * count + 1, alignment):
            for pools in range(count, 0, -1):
                if stride // block_size % pools:
                    continue
                unit = stride // pools
                page = get_page_size_for_block(unit, PAGE_SIZE)
                if unit <= page:
                    by_ratio.setdefault(Fraction(page, unit), (stride, pools))
        choices[size, count] = by_ratio
    ratios = set.intersection(*(set(options) for options in choices.values()))
    if not ratios:
        raise KVCachedConfigError("No common physical page geometry for packed FP8 MLA pipeline stages")

    def compound_bytes(key, ratio):
        return choices[key][ratio][0] * ratio.numerator // ratio.denominator

    def reservation_limit(key, ratio):
        return (devices[key] // compound_bytes(key, ratio)) * ratio.numerator // ratio.denominator

    def capacity(ratio):
        blocks = block_override
        if blocks is None:
            blocks = min(min(budgets[k] // options[ratio][0], reservation_limit(k, ratio))
                         for k, options in choices.items())
        pages = max(0, blocks) * ratio.denominator // ratio.numerator
        # An override sets the virtual block count but does not fund physical
        # pages. Count the pages that all ranks can back in the profiled budget.
        funded = min(pages, *(max(0, budget) // compound_bytes(k, ratio) for k, budget in budgets.items()))
        # Creating the contiguous tensor consumes an uncharged zero page.
        # Reserving logical block zero then needs one charged data page.
        bundles = {k: compound_bytes(k, ratio) for k in choices}
        startup = min(funded, *(max(0, min(headroom[k] - size, allowances[k])) // size
                                for k, size in bundles.items()))
        shortfall = max(max(0, 2 * size - headroom[k], size - allowances[k]) for k, size in bundles.items())
        required = 1 + (max(0, max_model_len) + block_size - 1) // block_size
        # Adjacent funded pages also back blocks straddling their boundary.
        funded_blocks = funded * ratio.numerator // ratio.denominator
        whole = pages * ratio.numerator // ratio.denominator
        return (all(bundles[k] <= allowances[k] for k in choices), auto_fit or whole >= required,
                -shortfall, whole >= required, funded_blocks >= required,
                startup * ratio.numerator // ratio.denominator,
                funded_blocks,
                whole, blocks)

    if block_override is not None:
        ratios = {r for r in ratios if all(block_override <= reservation_limit(k, r) for k in choices)}
        if not ratios:
            raise KVCachedConfigError("Configured KV block override exceeds the pipeline workers' virtual reservation")
    best = max(sorted(ratios), key=capacity)
    strides = {key: options[best] for key, options in choices.items()}
    limits = {key: reservation_limit(key, best) * stride for key, (stride, _) in strides.items()}
    return strides, [min(budget, limits.get(key, budget)) for key, budget in zip(worker_keys, available_memory)]


def with_pipeline_executor(initialize):
    @wraps(initialize)
    def wrapped(engine, *args, **kwargs):
        token = _pipeline_engine.set(engine)
        try:
            return initialize(engine, *args, **kwargs)
        finally:
            _pipeline_engine.reset(token)
    return wrapped


def with_pipeline_dsa_geometry(plan):
    @wraps(plan)
    def wrapped(vllm_config, kv_cache_specs=None, available_memory=None, *args, **kwargs):
        if kv_cache_specs is None:
            kv_cache_specs = kwargs.pop("layer_configs")
        if not (CONTIGUOUS_LAYOUT and enable_kvcached() and vllm_config.parallel_config.pipeline_parallel_size > 1):
            return plan(vllm_config, kv_cache_specs, available_memory, *args, **kwargs)
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        model = vllm_config.model_config
        worker_specs = [
            {name: getattr(layer, "spec", layer) for name, layer in worker.items()}
            for worker in kv_cache_specs
        ]
        strides, available_memory = _pipeline_dsa_plan(
            worker_specs, available_memory, vllm_config.cache_config.num_gpu_blocks_override,
            (model.max_model_len + dcp - 1) // dcp, model.original_max_model_len == -1)
        token = _pipeline_dsa_strides.set(strides)
        try:
            result = plan(vllm_config, kv_cache_specs, available_memory, *args, **kwargs)
            if strides:
                configs = result[1] if isinstance(result, tuple) else result
                limits = []
                for config, specs in zip(configs, worker_specs):
                    if not specs:
                        continue
                    stride, pools = strides[sum(s.page_size_bytes for s in specs.values()), len(specs)]
                    tensor = config.kv_cache_tensors[0]
                    if tensor.block_stride != stride:
                        raise KVCachedConfigError("Native DSA placement disagrees with the pipeline plan")
                    # The native scheduler deep-copies the worker descriptors.
                    # The tensor also survives replacement of the worker's layer groups.
                    _dsa_pool_owner(config)._kvcached_dsa_pool_count = pools
                    geometry = cache_geometry(config)
                    limits.append(geometry.allocatable_blocks(config.num_blocks) * geometry.block_size * dcp)
                limit = min(limits)
                if limit <= 0 or (model.original_max_model_len != -1 and model.max_model_len > limit):
                    raise KVCachedConfigError(
                        f"Packed DSA pipeline supports at most {limit} tokens after reserving its null block"
                    )
                if model.original_max_model_len == -1:
                    model.max_model_len = min(model.max_model_len, limit)
            return result
        finally:
            _pipeline_dsa_strides.reset(token)

    return wrapped


def _packed_pool_count(cells, owners):
    while cells % owners:
        owners -= 1
    return owners


def with_scheduler_geometry(plan):
    """0.36 returns a descriptor-free scheduler plan and rank-local backing."""
    @wraps(plan)
    def wrapped(vllm_config, *args, **kwargs):
        scheduler, workers = plan(vllm_config, *args, **kwargs)
        if not enable_kvcached() or not scheduler.kv_cache_groups:
            return scheduler, workers
        if not workers or any(cfg.num_blocks != scheduler.num_blocks for cfg in workers):
            raise KVCachedConfigError("Inconsistent scheduler and worker KV block counts")

        check_worker_geometry(workers)
        # The scheduler owns logical IDs only. Keep its global groups intact.
        # Ratios were checked across PP stages, so any worker can represent
        # their common page numbering. IPC translates byte strides per rank.
        geometry = cache_geometry(workers[0])
        if geometry.has_qsa_ring:
            validate_qsa_cache_plan(vllm_config, workers)
        scheduler._kvcached_geometry = geometry
        plan_groups = native_block_plan(scheduler.kv_cache_groups)
        compatible = bool(plan_groups) and all(
            native_block_plan(cfg.kv_cache_groups) == plan_groups for cfg in workers)
        scheduler._kvcached_native_workers = len(workers) if compatible else 0
        return scheduler, workers

    return wrapped


def with_packed_dsa_block_bytes(native):
    @wraps(native)
    def aligned(kv_cache_groups, layout=None):
        if layout is None:
            return packed_dsa_block_bytes(kv_cache_groups, native(kv_cache_groups))
        size = native(kv_cache_groups, layout)
        return packed_dsa_block_bytes(kv_cache_groups, size) if layout.is_block_outermost else size

    return aligned


def packed_dsa_block_bytes(groups, native_bytes: int) -> int:
    """Align block-outer FP8 MLA views for kernels that address whole rows."""
    if not CONTIGUOUS_LAYOUT or not enable_kvcached() or len(groups) != 1:
        return native_bytes

    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    group = groups[0]
    if hasattr(group, "manager_config"):
        layers = group.kv_cache_specs
    else:
        group = group.kv_cache_spec
        layers = getattr(group, "kv_cache_specs", None)
    block_size = group.block_size
    pipeline = _pipeline_dsa_strides.get()
    if pipeline:
        count = len(groups[0].layer_names)
        # vLLM can round the native stride up after summing a stage's layer pages.
        size = (sum(spec.page_size_bytes for spec in layers.values()) if layers is not None
                else group.page_size_bytes * count)
        placement = pipeline.get((size, count))
        if placement is not None:
            return placement[0]
    if layers is None or not all(type(spec) is MLAAttentionSpec for spec in layers.values()):
        return native_bytes
    return _local_dsa_stride(layers.values(), native_bytes, block_size)


def _dsa_stride_alignment(specs, block_size, rows):
    native = (spec.get_block_stride_alignment() if hasattr(spec, "get_block_stride_alignment")
              else getattr(spec, "block_stride_alignment", None) or 1 for spec in specs)
    return lcm(block_size, *rows, *native)


def _local_dsa_stride(specs, native_bytes, block_size):
    if len({spec.page_size_bytes for spec in specs}) < 2:
        return native_bytes

    # The sparse MLA backend flattens the cache into rows. The indexer
    # consumes byte-strided blocks directly and needs no extra padding.
    rows = [spec.state_content_size_bytes for spec in specs if spec.cache_dtype_str == "fp8_ds_mla"]
    if not rows:
        return native_bytes
    owners = len(specs)
    alignment = _dsa_stride_alignment(specs, block_size, rows)
    stride = (native_bytes + alignment - 1) // alignment * alignment
    # At the upper bound all owners divide the backing. Prefer the first
    # smaller stride whose per-pool block fits the configured page size.
    upper = (native_bytes + alignment * owners - 1) // (alignment * owners) * alignment * owners
    while stride < upper:
        count = _packed_pool_count(stride // block_size, owners)
        unit = stride // count
        if check_page_geometry(unit, get_page_size_for_block(unit, PAGE_SIZE), block_size) is None:
            break
        stride += alignment
    return stride


class _OwnerSpecLookup(dict):
    """Resolve consumer indexing without including aliases in storage accounting."""

    def __init__(self, specs, shared_layers):
        super().__init__(specs)
        self._consumer_specs = {
            consumer: specs[owner]
            for consumer, owner in shared_layers.items()
            if owner in specs
        }

    def __missing__(self, name):
        return self._consumer_specs[name]


def _with_owner_spec_lookup(config, shared_layers):
    if not config.kv_cache_groups or hasattr(config.kv_cache_groups[0], "manager_config"):
        # Native discovery attaches borrowers to their owner's per-layer spec map.
        return config
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    groups = []
    changed = False
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        if (isinstance(spec, UniformTypeKVCacheSpecs)
                and any(owner in spec.kv_cache_specs for owner in shared_layers.values())):
            spec = replace(spec, kv_cache_specs=_OwnerSpecLookup(spec.kv_cache_specs, shared_layers))
            # Preserve native layer-list updates for subsequent binding, while
            # keeping the owner's original spec dictionary entirely untouched.
            group = replace(group, kv_cache_spec=spec)
            changed = True
        groups.append(group)
    return replace(config, kv_cache_groups=groups) if changed else config


@dataclass(frozen=True)
class CacheGeometry:
    block_size: int
    page_bytes: int
    num_pools: int
    physical_page_size: int
    has_qsa_ring: bool = False

    @property
    def cell_size(self) -> int:
        return self.page_bytes // self.block_size

    def allocatable_blocks(self, backing_blocks: int) -> int:
        """Whole blocks available to requests after reserving the null block."""
        pages = backing_blocks * self.page_bytes // self.physical_page_size
        whole = pages * self.physical_page_size // self.page_bytes
        return max(0, whole - 1)


def _cache_specs(groups):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    for group in groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            yield from spec.kv_cache_specs.values()
        else:
            yield spec


def native_block_plan(groups) -> tuple[tuple[type, int], ...]:
    """Return the ordered manager and token size of each group sharing the GPU pool."""
    if not groups:
        return ()

    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import MambaSpec

    plan = []
    for group in groups:
        if getattr(group, "host_resident", False) or getattr(group, "role", "default") != "default":
            return ()
        if hasattr(group, "manager_config"):
            from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
            from vllm.v1.kv_cache_interface import AttentionSpec

            manager = group.manager_cls
            if manager not in (FullAttentionManager, SlidingWindowManager,
                               DFlashSlidingWindowManager, MambaManager):
                return ()
            expected = MambaSpec if manager is MambaManager else AttentionSpec
            # A PP stage may have no local layers but still shares the global block table.
            specs = getattr(group, "distinct_specs", None) or group.kv_cache_specs.values()
            if not specs or any(type(spec) is not expected for spec in specs):
                return ()
            size = group.block_size
        else:
            from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

            specs = list(_cache_specs([group]))
            if not specs:
                return ()
            kind, size = type(specs[0]), specs[0].block_size
            if any(type(s) is not kind or s.block_size != size for s in specs):
                return ()
            if kind is FullAttentionSpec:
                if any(s.sliding_window is not None or s.attention_chunk_size is not None for s in specs):
                    return ()
                manager = FullAttentionManager
            elif kind is SlidingWindowSpec:
                manager = SlidingWindowManager
            elif kind is MambaSpec:
                manager = MambaManager
            else:
                return ()
        plan.append((manager, size))

    return tuple(plan) if any(cls is FullAttentionManager for cls, _ in plan) else ()


def has_qsa_ring(config) -> bool:
    groups = config.kv_cache_groups
    if not groups:
        return False
    if hasattr(groups[0], "manager_config"):
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

        return any(group.manager_cls is CircularBufferManager for group in groups)

    from vllm.v1.kv_cache_interface import CircularBufferSpec

    return any(type(spec) is CircularBufferSpec for spec in _cache_specs(groups))


def _legacy_geometry_inputs(groups):
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    specs = list(_cache_specs(groups))
    # Specialized subclasses can have different manager ownership semantics;
    # inheritance alone does not qualify them for the elastic block pool.
    token_attention_specs = (FullAttentionSpec, SlidingWindowSpec, MLAAttentionSpec)
    # vLLM allocates a single raw-key ring block per QSA request.
    # Its block_size is the ring capacity, independent of token block size.
    supported_specs = (*token_attention_specs, MambaSpec, CircularBufferSpec)
    if not specs or any(type(spec) not in supported_specs for spec in specs):
        raise KVCachedConfigError(
            "kvcached MRV2 supports FullAttentionSpec, SlidingWindowSpec, "
            "MLAAttentionSpec, MambaSpec and CircularBufferSpec only"
        )
    first_attention = next((spec for spec in specs if type(spec) in token_attention_specs), None)
    if first_attention is None:
        raise KVCachedConfigError("kvcached MRV2 requires an attention group")
    return specs, first_attention.block_size


def _manager_geometry_inputs(groups):
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        DFlashSlidingWindowManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, MLAAttentionSpec

    attention_managers = (FullAttentionManager, SlidingWindowManager, DFlashSlidingWindowManager)
    layouts = {
        FullAttentionManager: (AttentionSpec, MLAAttentionSpec),
        SlidingWindowManager: (AttentionSpec, MLAAttentionSpec),
        DFlashSlidingWindowManager: (AttentionSpec,),
        CircularBufferManager: (AttentionSpec,),
        MambaManager: (MambaSpec,),
    }
    local_specs = []
    token_block_sizes = set()
    has_ring = False
    for group in groups:
        manager = group.manager_cls
        allowed = layouts.get(manager, ())
        if group.host_resident or not allowed or any(type(spec) not in allowed for spec in group.kv_cache_specs.values()):
            raise KVCachedConfigError(f"Unsupported KV cache group for elastic GPU backing: {manager.__name__}")
        if manager in attention_managers:
            token_block_sizes.add(group.block_size)
        has_ring |= manager is CircularBufferManager
        # A projected PP group retains the global policy even when this rank
        # owns none of its layers. Only local specs consume worker storage.
        local_specs.extend(group.kv_cache_specs.values())
    if not token_block_sizes or not local_specs:
        raise KVCachedConfigError("Elastic KV backing requires local storage and an attention group")
    # With layer-outer layouts vLLM equalizes pages by scaling each group's
    # block size, so attention groups can differ. Their gcd divides every page.
    return local_specs, gcd(*token_block_sizes), has_ring


def cache_geometry(config: Any) -> CacheGeometry:
    """Derive the same physical block units in coordinator and worker."""
    planned = getattr(config, "_kvcached_geometry", None)
    if planned is not None:
        return planned
    groups = config.kv_cache_groups
    if not groups:
        raise KVCachedConfigError("kvcached MRV2 requires an attention group")
    if hasattr(groups[0], "manager_config"):
        specs, block_size, has_ring = _manager_geometry_inputs(groups)
    else:
        has_ring = False
        specs, block_size = _legacy_geometry_inputs(groups)
    # Attention discovery appends borrowers to groups without allocating storage.
    # Count only descriptor-backed owners, across all spec regions in each
    # group. Groups reuse the backing, so their counts must not be summed.
    owners = {layer for tensor in config.kv_cache_tensors for layer in tensor.layers}
    num_pools = max(len(owners.intersection(group.layer_names)) for group in config.kv_cache_groups)
    if CONTIGUOUS_LAYOUT:
        # The scheduler collapses UniformTypeKVCacheSpecs to a representative
        # layer, but retains the backing placement. Derive allocation units
        # from that shared placement so worker and scheduler cannot disagree.
        sizes = {tensor.size for tensor in config.kv_cache_tensors}
        if len(sizes) != 1 or config.num_blocks <= 0 or num_pools <= 0:
            raise KVCachedConfigError("KV packing requires one backing and positive block/pool counts")
        backing_size = sizes.pop()
        packed_bytes, remainder = divmod(backing_size, config.num_blocks)
        if remainder:
            raise KVCachedConfigError("KV backing size must divide exactly into configured blocks")
        cell_bytes, remainder = divmod(packed_bytes, block_size)
        if remainder or cell_bytes <= 0:
            raise KVCachedConfigError("Packed KV block must contain a whole number of bytes per token")
        # A contiguous allocation has one address range. Its physical pool
        # count need not match the number of views (e.g. DSA layers that
        # share top-k). Keep the largest count that gives equal whole cells.
        owner = _dsa_pool_owner(config)
        planned_pools = getattr(owner, "_kvcached_dsa_pool_count", None)
        if has_ring:
            # QSA layers can have different populations on each PP stage.
            # Use the descriptor's whole packed block as one allocation unit.
            num_pools = 1
        else:
            num_pools = planned_pools if planned_pools is not None else _packed_pool_count(cell_bytes, num_pools)
        page_bytes = packed_bytes // num_pools
        for tensor in config.kv_cache_tensors:
            if (tensor.block_stride != packed_bytes or tensor.offset < 0
                    or tensor.layer_stride <= 0
                    or tensor.offset + len(tensor.layers) * tensor.layer_stride > packed_bytes):
                raise KVCachedConfigError("KV layer placement exceeds its packed block or uses a different stride")
    else:
        page_sizes = {spec.page_size_bytes for spec in specs}
        if len(page_sizes) != 1:
            raise KVCachedConfigError(
                "kvcached MRV2 noncontiguous pools require uniform pages: "
                f"per-layer page sizes={sorted(page_sizes)}"
            )
        page_bytes = page_sizes.pop()
        expected_size = config.num_blocks * num_pools * page_bytes
        if any(tensor.size != expected_size for tensor in config.kv_cache_tensors):
            raise KVCachedConfigError("KV backing size disagrees with the uniform physical pool geometry")
    if page_bytes % block_size:
        raise KVCachedConfigError("KV allocation unit bytes must divide exactly by the attention block size")
    page_size = get_page_size_for_block(page_bytes, PAGE_SIZE)
    # QSA packs the compressed index beside main K/V. Only the final
    # descriptors give the size of a block in the elastic pool.
    qsa_ring = has_qsa_ring(config)
    if (qsa_ring
            and os.getenv("KVCACHED_PAGE_SIZE_MB") is None
            and has_zero_capacity_pages(page_bytes, page_size)):
        page_size = select_page_size(page_bytes)
    geometry_error = check_page_geometry(page_bytes, page_size, block_size)
    if geometry_error is not None:
        raise KVCachedConfigError(geometry_error)
    return CacheGeometry(block_size, page_bytes, num_pools, page_size, qsa_ring)


def create_cache_manager(num_blocks, geometry):
    from kvcached.integration.vllm.interfaces import _create_cache_manager

    return _create_cache_manager(num_blocks, geometry.block_size, geometry.cell_size,
                                 geometry.num_pools, 1, 0, "block_pool", geometry.physical_page_size)


def patch_qsa_watermark(manager_cls) -> None:
    from inspect import signature

    original = manager_cls.__init__
    parameters = signature(original)
    if "watermark" not in parameters.parameters:
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        capacity = getattr(self.block_pool, "_qsa_allocatable_blocks", None)
        if capacity is not None and self.watermark_blocks:
            watermark = parameters.bind(self, *args, **kwargs).arguments["watermark"]
            self.watermark_blocks = int(watermark * capacity)

    manager_cls.__init__ = initialize


def validate_qsa_cache_plan(vllm_config, configs) -> None:
    from vllm.v1.core import kv_cache_utils

    # IPC translates physical strides per worker. A shared block ID must
    # still belong to the same logical page on every pipeline stage.
    geometries = [cache_geometry(config) for config in configs]
    mappings = {(g.block_size, Fraction(g.page_bytes, g.physical_page_size)) for g in geometries}
    if len(mappings) > 1:
        raise KVCachedConfigError("QSA pipeline stages have different block-to-page mappings")

    # Leave the worker descriptors at their full extent so that high IDs
    # after a page boundary still address the original native views.
    groups = [config.kv_cache_groups for config in configs]
    budgets = [
        geometry.allocatable_blocks(config.num_blocks) * geometry.page_bytes * geometry.num_pools
        for geometry, config in zip(geometries, configs)
    ]
    if min(budgets) <= 0:
        raise KVCachedConfigError("QSA pool needs a whole block in addition to its reserved null block")
    sizing_args: tuple[Any, ...]
    if hasattr(kv_cache_utils, "_auto_fit_max_model_len"):
        planner = kv_cache_utils
        sizing_args = (vllm_config,)
    else:
        from vllm.v1.core import kv_cache_planning
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

        planner = kv_cache_planning
        sizing_args = (get_kv_cache_config_builder(vllm_config), vllm_config)
        if hasattr(configs[0].kv_cache_groups[0], "manager_config"):
            if vllm_config.model_config.original_max_model_len == -1:
                planner._auto_fit_max_model_len(*sizing_args, groups, budgets)
            for local_groups, budget in zip(groups, budgets):
                planner._check_enough_kv_cache_memory(*sizing_args, local_groups, budget)
            return
    if vllm_config.model_config.original_max_model_len == -1:
        planner._auto_fit_max_model_len(*sizing_args, groups, budgets)
    else:
        more_memory_hint = getattr(planner, "_more_kv_cache_memory_hint", None)
        hint = {"hint": more_memory_hint(vllm_config)} if more_memory_hint else {}
        for worker_groups, budget in zip(groups, budgets):
            planner._check_enough_kv_cache_memory(
                budget, partial(planner._max_memory_usage_bytes_from_groups, *sizing_args, worker_groups),
                vllm_config.model_config.max_model_len,
                partial(planner._estimate_max_model_len_from_groups, *sizing_args, worker_groups),
                **hint,
            )


def _dsa_pool_owner(config):
    # Manager-owned groups use slotted tensor descriptors.
    return config if hasattr(config.kv_cache_groups[0], "manager_config") else config.kv_cache_tensors[0]


def _prefer_compact_dsa_pools(configs):
    """Subdivide packed DSA mappings without changing native strides or increasing any grant."""
    geometries = []
    for config in configs:
        if len(config.kv_cache_groups) != 1:
            return
        group = config.kv_cache_groups[0]
        if not hasattr(group, "manager_config"):
            group = group.kv_cache_spec
        layers = getattr(group, "kv_cache_specs", None)
        if not layers:
            return
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        specs = layers.values()
        if not all(type(spec) is MLAAttentionSpec for spec in specs) or len({s.page_size_bytes for s in specs}) < 2:
            return
        geometries.append(cache_geometry(config))

    first = geometries[0]
    stride = first.page_bytes * first.num_pools
    # At the configured page size all ranks need the same bytes per block per pool.
    # An exact subdivision of the old compound page preserves every previously
    # funded block, including at a tight physical quota or virtual reservation.
    minimum = max(1, (stride + PAGE_SIZE - 1) // PAGE_SIZE)
    for pools in range(minimum, first.num_pools + 1):
        unit, rem = divmod(stride, pools)
        if rem or unit % first.block_size:
            continue
        counts = []
        for g in geometries:
            count, rem = divmod(g.page_bytes * g.num_pools, unit)
            if (rem or not 1 <= count <= g.num_pools or g.block_size != first.block_size
                    or (g.physical_page_size * g.num_pools) % (PAGE_SIZE * count)):
                break
            counts.append(count)
        else:
            for config, count in zip(configs, counts):
                _dsa_pool_owner(config)._kvcached_dsa_pool_count = count
            return


def check_worker_geometry(configs):
    """A single elastic block pool issues the same page IDs to every rank."""
    if not configs or not any(cfg.kv_cache_groups for cfg in configs):
        return
    if CONTIGUOUS_LAYOUT:
        _prefer_compact_dsa_pools(configs)
    if len(configs) < 2:
        return
    if any(hasattr(group, "manager_config") for cfg in configs for group in cfg.kv_cache_groups):
        validate_stage_mappings(configs)
        return

    def blocks_per_page(config):
        geometry = cache_geometry(config)
        # IPC translates page IDs to stage-local byte offsets. The exact
        # ratio determines which blocks straddle each boundary, even when
        # stages have different numbers of layers in their compound pages.
        return Fraction(geometry.physical_page_size, geometry.page_bytes)

    first = blocks_per_page(configs[0])
    for rank, config in enumerate(configs[1:], start=1):
        current = blocks_per_page(config)
        if current != first:
            raise KVCachedConfigError(
                f"KV blocks per physical page differ between rank 0 ({first}) and rank {rank} ({current})"
            )


def validate_stage_mappings(configs):
    # IPC sends page indices to every worker. Pool counts and strides can
    # differ, but the same logical block must live on the same page.
    mappings = set()
    for config in configs:
        geometry = cache_geometry(config)
        page = geometry.physical_page_size
        mappings.add((geometry.block_size, Fraction(geometry.page_bytes, page)))
    if len(mappings) > 1:
        raise KVCachedConfigError("Pipeline stages map KV block IDs to different physical pages")


def _prepare_kv_allocation(config, device, layout, kernel_block_sizes):
    import torch
    from vllm.v1.kv_cache_interface import compute_layer_kv_cache_shape_bytes

    from kvcached.integration.vllm import interfaces as kvi

    if not kvi._kvcached_initialized:
        raise RuntimeError("kvcached MRV2 worker was not initialized")
    geometry = cache_geometry(config)
    allowed = ("BLNHC", "BLHNC") if CONTIGUOUS_LAYOUT else ("LBNHC", "LBHNC")
    if layout.name not in allowed:
        raise KVCachedConfigError(f"KV layout {layout.name} is incompatible with kvcached {allowed}")

    def reserve_backing():
        per_pool_bytes = torch.cuda.get_device_properties(device).total_memory // geometry.num_pools
        page_size = geometry.physical_page_size
        per_pool_bytes = per_pool_bytes // page_size * page_size
        required = config.num_blocks * geometry.page_bytes
        if required > per_pool_bytes:
            raise KVCachedConfigError("Configured KV blocks exceed the native virtual reservation")
        if CONTIGUOUS_LAYOUT and hasattr(_dsa_pool_owner(config), "_kvcached_dsa_pool_count"):
            # Include the final partially used page in the native reservation.
            per_pool_bytes = (required + page_size - 1) // page_size * page_size
        return kvi.create_kv_tensors(
            per_pool_bytes, 1, str(device), geometry.num_pools, num_kv_buffers=1,
            unified_pool=True, page_size=page_size,
        )

    placements = []
    for tensor in config.kv_cache_tensors:
        group_id, group = next(
            (index, group)
            for index, group in enumerate(config.kv_cache_groups)
            if tensor.layers[0] in group.layer_names
        )
        if hasattr(group, "manager_config"):
            spec = group.kv_cache_specs[tensor.layers[0]]
        else:
            spec = group.kv_cache_spec
            if hasattr(spec, "kv_cache_specs"):
                spec = spec.kv_cache_specs[tensor.layers[0]]
        if getattr(tensor, "host_resident", False):
            raise KVCachedConfigError("kvcached does not support host-resident KV tensors")
        kernel_size = kernel_block_sizes[group_id] if kernel_block_sizes is not None else None
        if getattr(spec, "storage_block_size", None) is not None:
            # vLLM 0.30 MLA specs can fix the stored kernel block size.
            kernel_size = spec.storage_block_size
        # rc0 distributes page padding across kernel blocks. Earlier native
        # view helpers can only split an unpadded, non-interleaved page.
        shape_bytes = compute_layer_kv_cache_shape_bytes(spec, 1, kernel_size)
        dense_page_size = prod(compute_layer_kv_cache_shape_bytes(spec, 1)[1:])
        block_stride = tensor.block_stride if CONTIGUOUS_LAYOUT else geometry.page_bytes
        if shape_bytes[0] > 1 and hasattr(group, "manager_config"):
            page = getattr(spec, "page_size_padded", None) or dense_page_size
            if block_stride != page or block_stride % shape_bytes[0]:
                raise KVCachedConfigError(
                    f"Cannot split a {page}-byte KV page with stride {block_stride} "
                    f"into {shape_bytes[0]} equal kernel blocks in {layout.name}"
                )
        elif shape_bytes[0] > 1 and block_stride != dense_page_size:
            layout_advice = (
                "For uniform, unpadded per-layer pages, "
                "KVCACHED_CONTIGUOUS_LAYOUT=false can remove layer interleaving. "
                if CONTIGUOUS_LAYOUT and spec.page_size_bytes == dense_page_size else
                "Changing the KV layout does not remove per-layer page padding. "
            )
            raise KVCachedConfigError(
                f"vLLM cannot split {spec.block_size}-token blocks into the "
                f"{kernel_size}-token kernel blocks this attention backend reads: "
                f"the {layout.name} block stride is {block_stride} bytes but a dense "
                f"page is {dense_page_size} bytes. {layout_advice}"
                f"Pick an attention backend that accepts {spec.block_size}-token "
                "blocks (e.g. --attention-backend TRITON_ATTN)."
            )
        placements.append((tensor, spec, kernel_size))

    return geometry, placements, reserve_backing


def _allocate_packed_buffer(config, device, layout, kernel_block_sizes, size):
    """vLLM 0.34+ calls this inside its KV pool, before creating any views."""
    from kvcached.integration.vllm import interfaces as kvi

    geometry, _, reserve = _prepare_kv_allocation(config, device, layout, kernel_block_sizes)
    if size != config.num_blocks * geometry.page_bytes * geometry.num_pools:
        raise KVCachedConfigError("Native KV allocation size differs from the packed KV plan")
    buffer = reserve()[0][:size]
    kvi.logger.info(
        "kvcached MRV2 native KV views: pools=%d blocks=%d layout=%s",
        geometry.num_pools, config.num_blocks, layout.name,
    )
    return buffer


def allocate_kv_cache(config: Any, device: Any, layout: Any, kernel_block_sizes=None):
    """Older runners and per-layer pools need explicit view placement."""
    from vllm.v1.kv_cache_interface import create_kv_cache_views

    from kvcached.integration.vllm import interfaces as kvi

    geometry, placements, reserve_backing = _prepare_kv_allocation(config, device, layout, kernel_block_sizes)
    raw = reserve_backing()

    caches: dict[str, Any] = {}
    for tensor, spec, kernel_size in placements:
        if CONTIGUOUS_LAYOUT:
            views = create_kv_cache_views(
                raw[0], spec, config.num_blocks, layout, tensor, kernel_size
            )
            caches.update(zip(tensor.layers, views))
        else:
            pool_span = config.num_blocks * geometry.page_bytes
            for layer_index, layer_name in enumerate(tensor.layers):
                offset = tensor.offset + layer_index * tensor.layer_stride
                pool_index, remainder = divmod(offset, pool_span)
                if remainder or pool_index >= geometry.num_pools:
                    raise KVCachedConfigError("KV layer placement does not align with a native pool")
                placement = replace(
                    tensor, layers=[layer_name], offset=0,
                    layer_stride=pool_span, block_stride=geometry.page_bytes,
                )
                caches[layer_name] = create_kv_cache_views(
                    raw[pool_index], spec, config.num_blocks, layout, placement, kernel_size
                )[0]
    kvi.logger.info(
        "kvcached MRV2 persistent allocation: pools=%d page_bytes=%d blocks=%d layout=%s",
        geometry.num_pools, geometry.page_bytes, config.num_blocks, layout.name,
    )
    return caches


class ModelRunnerV2Patch(BasePatch):
    library = "vllm"
    target_module = "vllm.v1.worker.gpu.model_runner"
    target_class = "GPUModelRunner"
    patch_name = "model_runner_v2"

    def apply(self, module) -> bool:
        from inspect import signature

        from vllm.v1.worker.gpu import attn_utils

        from kvcached.integration.vllm.patches import (
            _should_enable_async_sched,
            _worker_device,
            stage_rank_and_size,
        )

        runner = self._get_target_class(module)
        if runner is None:
            return False
        if self._is_already_patched(runner.initialize_kv_cache):
            return True
        original_init = runner.__init__
        original_initialize = runner.initialize_kv_cache
        original_discovery = module.init_attn_backend

        @wraps(original_discovery)
        def discover_attention(kv_cache_config, vllm_config, *args, **kwargs):
            if enable_kvcached():
                shared_layers = attn_utils.get_shared_kv_cache_layers(vllm_config)
                if shared_layers:
                    kv_cache_config = _with_owner_spec_lookup(kv_cache_config, shared_layers)
            return original_discovery(kv_cache_config, vllm_config, *args, **kwargs)

        @wraps(original_init)
        def initialize_worker(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if enable_kvcached():
                from vllm.distributed.parallel_state import get_pp_group

                from kvcached.integration.vllm import interfaces as kvi

                rank, size = stage_rank_and_size(self.vllm_config.parallel_config)
                kvi.init_kvcached(
                    tp_rank=rank,
                    world_size=size,
                    pp_rank=get_pp_group().rank_in_group,
                    is_worker=True,
                    device=_worker_device(self),
                    async_sched=_should_enable_async_sched(self.vllm_config),
                )

        @wraps(original_initialize)
        def initialize_cache(self, kv_cache_config, is_profiling=False,
                             kv_cache_allocation_context=None, **kwargs):
            # Graph profiling creates a temporary cache and tears it down. It
            # must not register a process-lifetime native pool with that geometry.
            token = _persistent_allocation.set(enable_kvcached() and not is_profiling)
            try:
                return original_initialize(
                    self, kv_cache_config, is_profiling=is_profiling,
                    kv_cache_allocation_context=kv_cache_allocation_context,
                    **kwargs,
                )
            finally:
                _persistent_allocation.reset(token)

        # 0.34 added the keyword-only allocate callback to init_kv_cache.
        # Only the runner's own call needs backing. Leave the shared allocator
        # untouched, including for other allocations during runner setup.
        if CONTIGUOUS_LAYOUT and hasattr(module, "init_kv_cache") and (
            "allocate" in signature(module.init_kv_cache).parameters
        ):
            original_cache = module.init_kv_cache

            @wraps(original_cache)
            def init_cache(forward_context, kv_cache_config, device, kernel_block_sizes,
                           vllm_config, *args, **kwargs):
                if _persistent_allocation.get():
                    if kwargs.get("allocate") is not None:
                        raise KVCachedConfigError("A second allocator cannot back KVCached KV tensors")
                    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
                    kwargs["allocate"] = partial(
                        _allocate_packed_buffer, kv_cache_config, device, layout, kernel_block_sizes
                    )
                return original_cache(
                    forward_context, kv_cache_config, device, kernel_block_sizes, vllm_config, *args, **kwargs
                )

            module.init_kv_cache = init_cache
        else:
            original_allocate = attn_utils.allocate_kv_cache

            @wraps(original_allocate)
            def scoped_allocate(*args, **kwargs):
                if _persistent_allocation.get():
                    if kwargs.pop("allocate", None) is not None:
                        raise KVCachedConfigError("A second allocator cannot back KVCached KV tensors")
                    return allocate_kv_cache(*args, **kwargs)
                return original_allocate(*args, **kwargs)

            attn_utils.allocate_kv_cache = scoped_allocate

        self._mark_as_patched(initialize_cache)
        runner.__init__ = initialize_worker
        runner.initialize_kv_cache = initialize_cache
        module.init_attn_backend = discover_attention
        return True


class ExtensibleKVConfigPatch(BasePatch):
    library = "vllm"
    target_module = "vllm.config.vllm"
    target_class = "VllmConfig"
    patch_name = "extensible_kv_config"
    compose_offload: Callable[[Any, Any], Any] | None = None

    def apply(self, module) -> bool:
        config = self._get_target_class(module)
        if config is None:
            return False
        original = config._resolve_extensible_kv_cache
        if self._is_already_patched(original):
            return True
        finalize_transfer = config._post_init_kv_transfer_config
        compose_offload = self.compose_offload
        external_backing_error = (
            "This KV connector registers or exports GPU memory that KVCached can remap. "
            "Use an in-process or host-staged transfer mode, or disable KVCached."
        )

        @wraps(original)
        def resolve(self):
            if not enable_kvcached():
                return original(self)
            if self.cache_config.enable_extensible_kv_cache is True:
                raise KVCachedConfigError(
                    "KVCached provides the physical KV backing; remove --enable-extensible-kv-cache "
                    "or disable KVCached to use the native allocator"
                )
            self.cache_config.enable_extensible_kv_cache = False
            try:
                return original(self)
            except ValueError as exc:
                transfer = self.kv_transfer_config
                if transfer is not None:
                    from vllm.config.kv_transfer import KVCacheAccess

                    if KVCacheAccess.EXPORTS_FD in transfer.kv_cache_access():
                        raise KVCachedConfigError(external_backing_error) from exc
                raise

        @wraps(finalize_transfer)
        def check_transfer(self):
            if compose_offload is not None and enable_kvcached():
                result = compose_offload(self, finalize_transfer)
            else:
                result = finalize_transfer(self)
            transfer = self.kv_transfer_config
            if enable_kvcached() and transfer is not None:
                from vllm.config.kv_transfer import KVCacheAccess

                if transfer.uses_custom_mem_pool():
                    raise KVCachedConfigError(
                        "KVCached cannot allocate KV tensors in a connector-owned pool; "
                        "remove custom_mem_pool or disable KVCached"
                    )
                if transfer.kv_cache_access() != KVCacheAccess.IN_PROCESS:
                    raise KVCachedConfigError(external_backing_error)
            return result

        self._mark_as_patched(resolve)
        config._resolve_extensible_kv_cache = resolve
        config._post_init_kv_transfer_config = check_transfer
        return True


def _reserve_warmup_blocks(runner, geometry, stride):
    from importlib import import_module

    import torch

    from kvcached import vmm_ops

    sizing = import_module("vllm.v1.worker.gpu.warmup")

    config = runner.kv_cache_config
    query = runner.decode_query_len
    steps = 1 if runner.is_pooling_model else (5 if runner.vllm_config.num_scheduled_spec_tokens else 3)
    redirected = getattr(getattr(runner, "block_tables", None), "redirect_writes_to_null_block", False)
    count = sizing._warmup_block_counter(runner)
    per_request = sum(count(1 + (steps + 1) * query, group) for group in config.kv_cache_groups)
    requests = sizing._cap_num_warmup_reqs(runner, runner.scheduler_config.max_num_seqs, query + 1)
    wanted = 1 + requests * per_request
    minimum = 1
    if not hasattr(sizing, "_WarmupBlockIds"):
        if redirected:
            # rc0 redirects every appended ID to zero; the zeroer uses [0] too.
            wanted = 1
        elif requests:
            # Its consecutive-ID allocator forces at least one request.
            minimum = 1 + per_request
    blocks = min(config.num_blocks, wanted)
    torch.cuda.synchronize(runner.device)
    refreshed = False
    while blocks >= minimum:
        pages = -(-(blocks * geometry.page_bytes) // geometry.physical_page_size)
        try:
            ok, added = vmm_ops.map_to_kv_tensors_with_result(
                [i * stride for i in range(pages)], 0, bounded=True)
        except RuntimeError as error:
            if not str(error).startswith("capacity_exhausted:"):
                raise
            if pages == -(-(minimum * geometry.page_bytes) // geometry.physical_page_size):
                if not refreshed and str(error).startswith((
                    "capacity_exhausted: shared KV budget", "capacity_exhausted: live GPU headroom"
                )):
                    # Another client may already be sampling this GPU.
                    refreshed = vmm_ops.recalibrate_physical_budget(group_id=0, wait=True)
                    if refreshed:
                        continue
                raise
            blocks = max(minimum, (pages // 2) * geometry.physical_page_size // geometry.page_bytes)
            continue
        if not ok:
            raise RuntimeError("Could not back synthetic vLLM warmup blocks")
        return blocks, added, minimum
    raise RuntimeError("Insufficient GPU headroom for the minimum vLLM warmup reservation")


def _with_warmup_backing(warmup):
    @wraps(warmup)
    def run(model_runner, worker_execute_model, worker_sample_tokens):
        runner = model_runner
        if not enable_kvcached():
            return warmup(runner, worker_execute_model, worker_sample_tokens)
        config = runner.kv_cache_config
        groups = config.kv_cache_groups
        if not groups or not hasattr(groups[0], "manager_config") or not has_qsa_ring(config):
            return warmup(runner, worker_execute_model, worker_sample_tokens)
        import torch
        from vllm.v1.worker.gpu_worker import _min_across_ranks

        from kvcached import vmm_ops

        owned: list[int] = []
        failure = None

        def restore():
            runner.kv_cache_config = config
            if owned:
                torch.cuda.synchronize(runner.device)
                if not vmm_ops.unmap_from_kv_tensors(owned, 0):
                    raise RuntimeError("Could not release vLLM warmup KV pages")

        try:
            try:
                geometry = cache_geometry(config)
                stride = vmm_ops.kv_mapping_page_size(group_id=0)
                local_blocks, owned, minimum = _reserve_warmup_blocks(runner, geometry, stride)
            except Exception as error:
                local_blocks, failure = 0, error
            blocks = _min_across_ranks(local_blocks)
            if not blocks:
                if failure is not None:
                    raise failure
                raise RuntimeError("Another rank could not back vLLM warmup KV")
            try:
                if blocks < minimum:
                    raise RuntimeError("Agreed capacity cannot back the minimum vLLM warmup reservation")
                pages = -(-(blocks * geometry.page_bytes) // geometry.physical_page_size)
                surplus = [offset for offset in owned if offset >= pages * stride]
                if surplus:
                    if not vmm_ops.unmap_from_kv_tensors(surplus, 0):
                        raise RuntimeError("Could not release surplus vLLM warmup KV pages")
                    owned = [offset for offset in owned if offset < pages * stride]
                if blocks < config.num_blocks:
                    runner.kv_cache_config = replace(config, num_blocks=blocks)
            except Exception as error:
                failure = error
            if not _min_across_ranks(int(failure is None)):
                if failure is not None:
                    raise failure
                raise RuntimeError("Another rank could not prepare the agreed vLLM warmup extent")
        except BaseException:
            # The rank votes already prevented a forward. Release local pages
            # even if a peer failed or the collective itself raised.
            restore()
            raise
        # A failed pipeline forward may have a peer waiting for its send.
        # Return the error to the executor without another collective.
        try:
            return warmup(runner, worker_execute_model, worker_sample_tokens)
        finally:
            restore()

    return run

class KVLayoutV2Patch(BasePatch):
    library = "vllm"
    target_module = "vllm.v1.worker.gpu_worker"
    target_class = "Worker"
    patch_name = "kv_layout_v2"

    def apply(self, module) -> bool:
        worker = self._get_target_class(module)
        if worker is None:
            return False
        original = worker.get_supported_kv_cache_layouts
        if self._is_already_patched(original):
            return True

        @wraps(original)
        def supported_layouts(self):
            layouts = original(self)
            if not enable_kvcached():
                return layouts
            allowed = ("BLNHC", "BLHNC") if CONTIGUOUS_LAYOUT else ("LBNHC", "LBHNC")
            compatible = [layout for layout in layouts if layout in allowed]
            if not compatible:
                raise KVCachedConfigError("No backend KV layout matches the kvcached physical layout")
            return compatible

        self._mark_as_patched(supported_layouts)
        if hasattr(module, "warmup_kernels"):
            module.warmup_kernels = _with_warmup_backing(module.warmup_kernels)
        worker.get_supported_kv_cache_layouts = supported_layouts
        return True
