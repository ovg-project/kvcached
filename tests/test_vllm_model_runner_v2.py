# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""CPU tensors with native vLLM 0.29–0.34 view helpers; no GPU or native VMM needed."""

import copy
import dataclasses
import importlib.metadata
import inspect
import logging
import sys
import types
from math import lcm

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
if not importlib.metadata.version("vllm").startswith(("0.29.", "0.30.", "0.31.", "0.32.", "0.33.", "0.34.")):
    pytest.skip("requires the vLLM 0.29–0.34 view contract", allow_module_level=True)

import torch
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.kv_cache_interface import (
    CrossAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SinkFullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups

from kvcached.integration.vllm import model_runner_v2 as adapter

if hasattr(kv_cache_utils, "get_kv_cache_configs"):
    planning = kv_cache_utils
else:
    planning = importlib.import_module("vllm.v1.core.kv_cache_planning")


def uniform_config(contiguous):
    spec = FullAttentionSpec(block_size=2, num_kv_heads=2, head_size=4, dtype=torch.bfloat16)
    assert spec.page_size_bytes == 64
    groups = [KVCacheGroupSpec(["a", "b"], spec), KVCacheGroupSpec(["alias_a"], spec)]
    tensors = [
        KVCacheTensor(
            size=384, layers=group.layer_names,
            layer_stride=64 if contiguous else 192,
            block_stride=128 if contiguous else 64,
        )
        for group in groups
    ]
    return KVCacheConfig(num_blocks=3, kv_cache_tensors=tensors, kv_cache_groups=groups)


def mock_native_allocator(monkeypatch, contiguous):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", contiguous)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(total_memory=1024))
    captured = []

    def create(size, dtype_size, device, num_layers, **kwargs):
        captured.append((size, dtype_size, device, num_layers, kwargs))
        if contiguous:
            return [torch.zeros(size * num_layers, dtype=torch.int8)]
        return [torch.zeros(size, dtype=torch.int8) for _ in range(num_layers)]

    interfaces = types.ModuleType("kvcached.integration.vllm.interfaces")
    setattr(interfaces, "_kvcached_initialized", True)
    setattr(interfaces, "create_kv_tensors", create)
    setattr(interfaces, "logger", logging.getLogger(__name__))
    monkeypatch.setitem(sys.modules, interfaces.__name__, interfaces)
    import kvcached.integration.vllm as package

    monkeypatch.setattr(package, "interfaces", interfaces, raising=False)
    return captured


@pytest.mark.parametrize("layout_name", ["BLNHC", "BLHNC", "LBNHC", "LBHNC"])
def test_native_views_preserve_block_layer_and_group_aliases(monkeypatch, layout_name):
    contiguous = layout_name.startswith("B")
    captured = mock_native_allocator(monkeypatch, contiguous)
    config = uniform_config(contiguous)
    geometry = adapter.cache_geometry(config)
    caches = adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout[layout_name], [2, 2])
    assert geometry.block_size * geometry.cell_size == 64
    assert geometry.num_pools == 2
    assert captured == [(512, 1, "cpu", 2, {"num_kv_buffers": 1, "unified_pool": True, "page_size": 64})]
    for layer_index, name in enumerate(("a", "b")):
        assert caches[name].shape == (3, 2, 2, 8)
        for block in range(3):
            caches[name][block, :, :, :4].fill_(10 * layer_index + block + 1)
            caches[name][block, :, :, 4:].fill_(100 + 10 * layer_index + block)
    for layer_index, name in enumerate(("a", "b")):
        for block in range(3):
            assert torch.all(caches[name][block, :, :, :4] == 10 * layer_index + block + 1)
            assert torch.all(caches[name][block, :, :, 4:] == 100 + 10 * layer_index + block)
    assert torch.equal(caches["alias_a"], caches["a"])
    caches["alias_a"][1].fill_(55)
    assert torch.all(caches["a"][1] == 55)
    assert torch.all(caches["b"][1, :, :, :4] == 12)


@pytest.mark.parametrize("layout_name", ["BLNHC", "LBNHC"])
def test_automatic_page_preserves_native_views(monkeypatch, layout_name):
    contiguous = layout_name.startswith("B")
    captured = mock_native_allocator(monkeypatch, contiguous)
    mib = 1024**2
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * mib)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: types.SimpleNamespace(total_memory=64 * mib))
    spec = FullAttentionSpec(block_size=2048, num_kv_heads=5,
                             head_size=128, dtype=torch.uint8)
    block_bytes = spec.page_size_bytes
    assert block_bytes == 5 * mib // 2
    config = KVCacheConfig(
        num_blocks=5,
        kv_cache_tensors=[KVCacheTensor(
            size=10 * block_bytes, layers=["a", "b"],
            layer_stride=block_bytes if contiguous else 5 * block_bytes,
            block_stride=2 * block_bytes if contiguous else block_bytes,
        )],
        kv_cache_groups=[KVCacheGroupSpec(["a", "b"], spec)],
    )
    scheduler_geometry = adapter.cache_geometry(generate_scheduler_kv_cache_config([config]))
    assert scheduler_geometry == adapter.cache_geometry(config)
    caches = adapter.allocate_kv_cache(
        config, torch.device("cpu"), KVCacheLayout[layout_name], [2048])
    assert captured == [(30 * mib, 1, "cpu", 2, {"num_kv_buffers": 1, "unified_pool": True, "page_size": 6 * mib})]
    # Verify native view offsets; CUDA tests separately allocate usable block IDs.
    for layer, name in enumerate(("a", "b")):
        for block in range(5):
            caches[name][block].fill_(10 * layer + block + 1)
    for layer, name in enumerate(("a", "b")):
        for block in range(5):
            assert torch.all(caches[name][block] == 10 * layer + block + 1)


@pytest.mark.parametrize("layout_name", ["BLNHC", "LBNHC"])
def test_mla_native_views_preserve_latent_vectors_and_neighboring_pages(monkeypatch, layout_name):
    contiguous = layout_name.startswith("B")
    captured = mock_native_allocator(monkeypatch, contiguous)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(total_memory=4 * 1024**2))
    # DeepSeek-V2 stores a 512-element latent vector and 64 RoPE elements,
    # without a separate V buffer.
    spec = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[KVCacheTensor(
            size=442368, layers=["a", "b"],
            layer_stride=73728 if contiguous else 221184,
            block_stride=147456 if contiguous else 73728,
        )],
        kv_cache_groups=[KVCacheGroupSpec(["a", "b"], spec)],
    )
    assert adapter.cache_geometry(config) == adapter.CacheGeometry(64, 73728, 2, 2 * 1024**2)
    caches = adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout[layout_name], [64])
    assert captured == [(2 * 1024**2, 1, "cpu", 2, {"num_kv_buffers": 1, "unified_pool": True, "page_size": 2 * 1024**2})]
    for layer, name in enumerate(("a", "b")):
        assert caches[name].shape == (3, 1, 64, 576)
        for block in range(3):
            caches[name][block, ..., :512].fill_(10 * layer + block + 1)
            caches[name][block, ..., 512:].fill_(100 + 10 * layer + block)
    # Rewriting one latent page must not overwrite RoPE or a live neighbor.
    caches["a"][1, ..., :512].fill_(55)
    for layer, name in enumerate(("a", "b")):
        for block in range(3):
            latent = 55 if (name, block) == ("a", 1) else 10 * layer + block + 1
            assert torch.all(caches[name][block, ..., :512] == latent)
            assert torch.all(caches[name][block, ..., 512:] == 100 + 10 * layer + block)


def resident_dsa_config(index_layers, mla_layers=4, mla=None, *, available_memory=4 * 1024**2, num_blocks=3):
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    if mla is None:
        mla = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    indexer = types.SimpleNamespace(cache_config=types.SimpleNamespace(block_size=64),
                                    head_dim=132, dtype=torch.uint8)
    index = DeepseekV32IndexerCache.get_kv_cache_spec(indexer, None)
    specs = {f"mla_{i}": mla for i in range(mla_layers)}
    specs.update({f"index_{i}": index for i in range(index_layers)})
    group = KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs))
    config = types.SimpleNamespace(cache_config=types.SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        num_gpu_blocks_override=num_blocks,
        prefix_cache_retention_interval=None,
    ), attention_config=types.SimpleNamespace(hisparse_config=None))
    return planning.get_kv_cache_config_from_groups(config, [group], available_memory=available_memory)


@pytest.mark.parametrize(("mla_layers", "index_layers", "expected", "page_mib", "pools"),
                         [(4, 3, 194176, 2, 1), (78, 21, 3453184, 2, 2),
                          (78, 21, 3453184, 16, 1), (26, 7, 1151936, 2, 1),
                          (61, 61, 3077952, 2, 3), (61, 61, 3077952, 16, 1)])
def test_packed_fp8_dsa_stride_addresses_whole_rows(monkeypatch, mla_layers, index_layers, expected, page_mib, pools):
    mla = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=656,
                           dtype=torch.uint8, cache_dtype_str="fp8_ds_mla")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setenv("KVCACHED_PAGE_SIZE_MB", str(page_mib))
    monkeypatch.setattr(adapter, "PAGE_SIZE", page_mib * 1024**2)
    original = planning._get_kv_cache_bytes_per_block
    monkeypatch.setattr(planning, "_get_kv_cache_bytes_per_block",
                        adapter.with_packed_dsa_block_bytes(original))
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    native = resident_dsa_config(index_layers, mla_layers, mla)
    packed = native.kv_cache_tensors[0].block_stride
    assert packed % 656

    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    managed = resident_dsa_config(index_layers, mla_layers, mla)
    assert expected % 656 == 0
    # Each layout can now use the first stride aligned to both tokens and rows.
    assert packed <= expected < packed + lcm(mla.block_size, mla.state_content_size_bytes)
    adapter.check_worker_geometry([managed])
    geometry = adapter.cache_geometry(managed)
    assert geometry.num_pools == pools and geometry.physical_page_size == page_mib * 1024**2
    assert adapter.cache_geometry(generate_scheduler_kv_cache_config([managed])) == geometry
    for tensor in managed.kv_cache_tensors:
        assert tensor.block_stride == expected
        assert tensor.size == managed.num_blocks * expected
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    assert adapter.packed_dsa_block_bytes(native.kv_cache_groups, packed) == packed


@pytest.mark.parametrize("outcomes", [(True,), (False, True), (False,) * 5 + (True,)])
def test_resident_dsa_worker_headroom(monkeypatch, outcomes):
    import kvcached

    worker = types.SimpleNamespace(device="cuda:1")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=2048))
    state = dict(budget_bytes=0, charged_bytes=192, watermark_bytes=12, unreflected_bytes=0,
                 instance_limit_bytes=2048, instance_charged_bytes=0)
    attempts: list[bool] = []

    def calibrate(group):
        result = outcomes[len(attempts)]
        attempts.append(result)
        if result:
            state["budget_bytes"] = 256 - state["unreflected_bytes"]
        return state if result else None

    monkeypatch.setattr(kvcached, "vmm_ops", types.SimpleNamespace(startup_physical_budget_state=calibrate), raising=False)
    assert adapter._worker_dsa_memory(worker) == (2048, 52, 2048)
    assert tuple(attempts) == outcomes
    attempts.clear()
    state.update(instance_limit_bytes=200, instance_charged_bytes=160, unreflected_bytes=32)
    assert adapter._worker_dsa_memory(worker) == (2048, 20, 40)


def test_resident_dsa_contended_budget_never_uses_unfunded_driver_bytes(monkeypatch):
    import time

    import kvcached

    clock = iter([0.0, 10.1])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(kvcached, "vmm_ops", types.SimpleNamespace(startup_physical_budget_state=lambda group: None),
                        raising=False)
    with pytest.raises(TimeoutError, match="fresh GPU budget"):
        adapter._worker_dsa_memory(types.SimpleNamespace(device="cuda:1"))


@pytest.mark.parametrize(("counts", "budget_mib", "override", "min_usable", "room_mib"), [
    ((30, 31), 1024, None, 631, 1024), ((30, 30), 1024, None, 669, 1024),
    ((10, 30), 1024, None, 690, 1024),
    ((10, 10), 1024, None, 2056, 1024), ((10, 10), 1024, 50000, 37500, 1024),
    ((10, 10), 2048, 2000, 1973, 2048), ((30, 30), 24480, None, 16000, 24480),
    ((20, 20), 2048, 2105, 2000, 2048), ((20, 20), 2048, 2105, 41, 64),
    ((10, 10), 1025, None, 2048, 80), ((10, 10), 1024, None, 2048, 68),
    ((10, 10), 1024, None, 1, 40), ((6, 6), 1024, 1024, 1, 18),
    ((10, 10), 1024, None, 1, 16), ((10, 10), 1024, None, 2056, 2048),
    ((10, 10), 1024, None, 1, 0), ((30, 30), 1024, None, 1, 64),
])
def test_packed_fp8_dsa_stride_across_pipeline_stages(monkeypatch, counts, budget_mib, override, min_usable, room_mib):
    from kvcached.cross_page import block_pages

    def request_blocks(geometry, num_blocks, pages):
        # Use the allocator's actual page IDs and exclude the reserved null block.
        return sum(block_pages(i, geometry.page_bytes, geometry.physical_page_size).stop <= pages
                   for i in range(1, num_blocks))

    mla = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=656,
                           dtype=torch.uint8, cache_dtype_str="fp8_ds_mla")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    if counts == (30, 31) and hasattr(mla, "block_stride_alignment"):
        mla = dataclasses.replace(mla, block_stride_alignment=mla.state_content_size_bytes)
    stages = [resident_dsa_config(n, n, mla) for n in counts]
    specs = [stage.kv_cache_groups[0].kv_cache_spec.kv_cache_specs for stage in stages]
    original = planning._get_kv_cache_bytes_per_block
    monkeypatch.setattr(planning, "_get_kv_cache_bytes_per_block",
                        adapter.with_packed_dsa_block_bytes(original))

    @adapter.with_pipeline_dsa_geometry
    def plan(vllm_config, kv_cache_specs, available_memory):
        return [resident_dsa_config(n, n, mla, available_memory=budget, num_blocks=override)
                for n, budget in zip(counts, available_memory)]

    device_bytes = 24 * 1024**3
    rpc = []

    def worker_memory(method):
        rpc.append(method.__name__)
        room = room_mib * 1024**2
        budget = budget_mib * 1024**2
        allowance = 64 * 1024**2 if counts == (30, 30) and room_mib == 64 else device_bytes
        return [(device_bytes, room, allowance), (device_bytes, budget, allowance)]

    config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=2, decode_context_parallel_size=1),
        model_config=types.SimpleNamespace(original_max_model_len=-1,
                                           max_model_len=131072 if counts == (10, 10) and override is None else 4096),
        cache_config=types.SimpleNamespace(num_gpu_blocks_override=override))

    @adapter.with_pipeline_executor
    def initialize(engine):
        return plan(config, specs, [budget_mib * 1024**2] * len(specs))

    engine = types.SimpleNamespace(model_executor=types.SimpleNamespace(collective_rpc=worker_memory))
    stages = initialize(engine)
    assert rpc == ["_worker_dsa_memory"]
    adapter.check_worker_geometry(stages)
    if counts in ((30, 31), (10, 30)):
        expected_pools = [1, 1] if counts == (30, 31) else [1, 3]
        assert [adapter.cache_geometry(stage).num_pools for stage in stages] == expected_pools
    blocks = min(stage.num_blocks for stage in stages)
    for stage in stages:
        geometry = adapter.cache_geometry(stage)
        assert adapter.cache_geometry(generate_scheduler_kv_cache_config([stage])) == geometry
        if counts == (30, 30) and room_mib == 64:
            assert geometry.physical_page_size * geometry.num_pools <= 32 * 1024**2
        unit = geometry.page_bytes
        page = geometry.physical_page_size
        assert blocks * unit <= device_bytes // geometry.num_pools // page * page
        pages = blocks * unit // page
        usable = request_blocks(geometry, blocks, pages)
        assert geometry.allocatable_blocks(blocks) == usable
        assert usable >= min_usable
        assert config.model_config.max_model_len <= usable * geometry.block_size
        # With an opaque legacy grant the lower bound may be zero. Select
        # the smallest startup footprint, which fits the 16 MiB left here.
        startup_pages = (room_mib or 16) * 1024**2 // (page * geometry.num_pools) - 1
        assert startup_pages >= 1
        if override == 2105:
            funded_pages = budget_mib * 1024**2 // (page * geometry.num_pools)
            assert request_blocks(geometry, blocks, min(pages, funded_pages)) >= min_usable
            assert request_blocks(geometry, blocks, min(pages, startup_pages)) >= min_usable
    if override:
        assert blocks == override
    if counts == (30, 30) and budget_mib == 1024:
        assert blocks >= (44000 + 63) // 64
        # Request more than the backing can ever serve and check both native
        # model-length modes against the block IDs backed by those pages.
        config.model_config.max_model_len = config.model_config.original_max_model_len = 65536
        with pytest.raises(adapter.KVCachedConfigError, match="after reserving its null block"):
            initialize(engine)
        config.model_config.original_max_model_len = -1
        stages = initialize(engine)
        bounds = []
        for stage in stages:
            g = adapter.cache_geometry(stage)
            pages = stage.num_blocks * g.page_bytes // g.physical_page_size
            whole = request_blocks(g, stage.num_blocks, pages)
            bounds.append(whole * g.block_size)
        assert config.model_config.max_model_len == min(bounds)
    if counts == (10, 10) and override is None:
        assert (blocks - 1) * 64 >= 131072


@pytest.mark.parametrize("index_layers", [4, 3])
def test_resident_dsa_with_shared_topk(monkeypatch, index_layers):
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
    from vllm.v1.worker.utils import allocate_kv_cache as native_allocate

    captured = mock_native_allocator(monkeypatch, True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: types.SimpleNamespace(total_memory=16 * 1024**2))
    config = resident_dsa_config(index_layers, num_blocks=17)
    adapter.check_worker_geometry([config])
    geometry = adapter.cache_geometry(config)
    assert adapter.cache_geometry(generate_scheduler_kv_cache_config([config])) == geometry
    assert geometry.num_pools == 1
    packed_bytes = 64 * (4 * 576 * 2 + index_layers * 132)
    assert geometry.cell_size * geometry.block_size * geometry.num_pools == packed_bytes

    native = native_allocate(config, torch.device("cpu"), KVCacheLayout.BLNHC, [64])
    actual = adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.BLNHC, [64])
    page = geometry.physical_page_size
    assert captured[0][0] == (config.num_blocks * packed_bytes + page - 1) // page * page
    assert captured[0][3] == 1
    assert actual.keys() == native.keys()
    for layer_id, (name, view) in enumerate(actual.items()):
        reference = native[name]
        assert (view.shape, view.stride(), view.dtype, view.storage_offset()) == (
            reference.shape, reference.stride(), reference.dtype, reference.storage_offset())
        for block in range(config.num_blocks):
            view[block].fill_(10 * layer_id + block)
            reference[block].fill_(10 * layer_id + block)
    # The FP8 indexer puts 128 key bytes per token before the block's FP32 scales.
    # Overwriting the scales must leave every MLA vector, key and neighbor intact.
    bound = types.SimpleNamespace()
    DeepseekV32IndexerCache.bind_kv_cache(bound, actual["index_0"])
    assert bound.kv_cache.shape == (config.num_blocks, 64, 132)
    bound.kv_cache[1].view(-1)[64 * 128:].fill_(251)
    for name, view in actual.items():
        expected = native[name].clone()
        if name == "index_0":
            expected[1].view(-1)[64 * 128:].fill_(251)
        assert torch.equal(view, expected)


def test_resident_dsa_worker_geometry_before_scheduler_collapse(monkeypatch):
    from kvcached.integration.vllm.patches import EngineCorePatch

    mock_native_allocator(monkeypatch, True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)

    class EngineCore:
        def __init__(self, config):
            pass

    engine = types.SimpleNamespace(EngineCore=EngineCore,
                                   generate_scheduler_kv_cache_config=generate_scheduler_kv_cache_config)
    patch = EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    assert patch.patch_engine_init(engine)
    config = resident_dsa_config(3)
    stages = [config, resident_dsa_config(4)]
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert engine.generate_scheduler_kv_cache_config(stages) == generate_scheduler_kv_cache_config(stages)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    # Uneven PP partitions can map the same block IDs per page with different
    # stage-local strides. The worker translates each page ID on receipt.
    uneven = [resident_dsa_config(4), resident_dsa_config(2, mla_layers=2)]
    assert engine.generate_scheduler_kv_cache_config(uneven) == generate_scheduler_kv_cache_config(uneven)
    assert [adapter.cache_geometry(stage).num_pools for stage in uneven] == [2, 1]
    with pytest.raises(adapter.KVCachedConfigError, match="rank 0 .*rank 1"):
        engine.generate_scheduler_kv_cache_config(stages)


def plan_three_blocks(layout_name, groups):
    config = types.SimpleNamespace(cache_config=types.SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: KVCacheLayout[layout_name],
        num_gpu_blocks_override=3,
        prefix_cache_retention_interval=None,
    ), attention_config=types.SimpleNamespace(hisparse_config=None))
    if importlib.metadata.version("vllm").startswith(("0.33.", "0.34.")):
        from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

        return DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, groups, 3)
    return planning.get_kv_cache_config_from_groups(config, groups, available_memory=384)


def mixed_config(layout_name):
    small = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
    large = FullAttentionSpec(block_size=2, num_kv_heads=3, head_size=4, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=2, num_kv_heads=2, head_size=4, dtype=torch.bfloat16, sliding_window=8,
    )
    groups = [
        KVCacheGroupSpec(
            ["a", "b"], UniformTypeKVCacheSpecs(block_size=2, kv_cache_specs={"a": small, "b": large}),
        ),
        KVCacheGroupSpec(["c"], sliding),
    ]
    return plan_three_blocks(layout_name, groups)


@pytest.mark.parametrize("layout_name", ["BLNHC", "BLHNC", "LBNHC", "LBHNC"])
@pytest.mark.parametrize("borrower_count", [1, 4])
def test_native_borrowers_preserve_owner_geometry(monkeypatch, layout_name, borrower_count):
    config = uniform_config(layout_name.startswith("B"))
    # Use native allocation descriptors: discovery must not mutate their layers.
    config = plan_three_blocks(layout_name, config.kv_cache_groups)
    _check_borrower_geometry(monkeypatch, config, layout_name, borrower_count)


@pytest.mark.parametrize("layout_name", ["BLNHC", "BLHNC"])
def test_native_borrowers_preserve_mixed_owner_geometry(monkeypatch, layout_name):
    config = mixed_config(layout_name)
    assert len(config.kv_cache_tensors) == 3
    _check_borrower_geometry(monkeypatch, config, layout_name, 1)


def _check_borrower_geometry(monkeypatch, config, layout_name, borrower_count):
    from vllm.v1.worker.gpu import attn_utils
    from vllm.v1.worker.utils import allocate_kv_cache as native_allocate

    captured = mock_native_allocator(monkeypatch, layout_name.startswith("B"))
    scheduler = generate_scheduler_kv_cache_config([config])
    backing = copy.deepcopy(config.kv_cache_tensors)
    expected = adapter.CacheGeometry(2, 64, 2, 64)
    assert adapter.cache_geometry(scheduler) == expected
    sharing = {f"borrower_{index}": "b" for index in range(borrower_count)}
    add_kv_sharing_layers_to_kv_cache_groups(sharing, config.kv_cache_groups)
    assert config.kv_cache_tensors == backing
    assert adapter.cache_geometry(config) == expected
    assert adapter.cache_geometry(generate_scheduler_kv_cache_config([config])) == expected

    layout = KVCacheLayout[layout_name]
    native = native_allocate(config, torch.device("cpu"), layout, [2, 2])
    kwargs = {"native_allocate": native_allocate} if importlib.metadata.version("vllm").startswith("0.34.") else {}
    owners = adapter.allocate_kv_cache(config, torch.device("cpu"), layout, [2, 2], **kwargs)
    assert set(owners) == {layer for tensor in backing for layer in tensor.layers}
    assert captured == [(512, 1, "cpu", 2, {"num_kv_buffers": 1, "unified_pool": True, "page_size": 64})]
    for name, cache in owners.items():
        assert cache.shape == native[name].shape
        assert cache.stride() == native[name].stride()
    assert owners["a"].data_ptr() != owners["b"].data_ptr()
    owners["a"].fill_(11)
    owners["b"].fill_(22)
    assert torch.all(owners["a"] == 11)

    # Exercise native post-allocation aliasing, capturing the binding boundary
    # without requiring model Attention objects for these CPU tensor contracts.
    bound = []
    monkeypatch.setattr(attn_utils, "allocate_kv_cache", lambda *args, **kwargs: owners)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: sharing)
    engine_config = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type="test")),
        attention_config=types.SimpleNamespace(hisparse_config=None),
    )
    if hasattr(attn_utils, "bind_kv_cache"):  # 0.29
        monkeypatch.setattr(attn_utils, "bind_kv_cache", lambda caches, *args: bound.append(caches))
        caches = attn_utils.init_kv_cache([], {}, config, torch.device("cpu"), [2, 2], engine_config)
        assert bound == [caches]
    else:  # 0.30 binds only the layers present in the forward context
        monkeypatch.setattr(attn_utils, "bind_kv_cache_to_layers",
                            lambda caches, *args, **kwargs: bound.append(caches))
        caches = attn_utils.init_kv_cache({}, config, torch.device("cpu"), [2, 2], engine_config)
        assert bound == [{}]
    for borrower in sharing:
        assert caches[borrower] is caches["b"]
        assert caches[borrower].data_ptr() == caches["b"].data_ptr()
    caches["borrower_0"][1].fill_(33)
    assert torch.all(caches["b"][1] == 33)
    assert torch.all(caches["b"][0] == 22)
    assert torch.all(caches["a"] == 11)
    assert config.kv_cache_tensors == backing


@pytest.mark.parametrize("layout_name", ["BLNHC", "BLHNC"])
def test_mixed_native_packing_survives_scheduler_collapse_and_group_reuse(monkeypatch, layout_name):
    captured = mock_native_allocator(monkeypatch, True)
    config = mixed_config(layout_name)
    scheduler_config = generate_scheduler_kv_cache_config([config])
    assert isinstance(config.kv_cache_groups[0].kv_cache_spec, UniformTypeKVCacheSpecs)
    assert isinstance(scheduler_config.kv_cache_groups[0].kv_cache_spec, FullAttentionSpec)
    geometry = adapter.cache_geometry(config)
    assert adapter.cache_geometry(scheduler_config) == geometry
    # The shared block holds 32 + 96 bytes, not two copies of the first layer.
    assert geometry.page_bytes * geometry.num_pools == 128
    caches = adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout[layout_name], [2, 2])
    assert captured == [(512, 1, "cpu", 2, {"num_kv_buffers": 1, "unified_pool": True, "page_size": 64})]
    assert caches["b"].data_ptr() - caches["a"].data_ptr() == 32
    assert all(cache.stride(0) * cache.element_size() == 128 for cache in caches.values())

    # The full-attention group owns blocks 0/2, while the sliding group owns 1.
    for block in (0, 2):
        caches["a"][block].fill_(10 + block)
        caches["b"][block].fill_(20 + block)
    caches["c"][1].fill_(30)
    for block in (0, 2):
        assert torch.all(caches["a"][block] == 10 + block)
        assert torch.all(caches["b"][block] == 20 + block)
    assert torch.all(caches["c"][1] == 30)

    # After releasing block 0, the other group reuses its overlaid bytes.
    caches["c"][0].fill_(40)
    assert torch.all(caches["a"][0] == 40)
    assert torch.count_nonzero(caches["b"][0] == 40) == 16
    assert torch.count_nonzero(caches["b"][0] == 20) == 32
    assert torch.all(caches["b"][2] == 22)
    assert torch.all(caches["c"][1] == 30)


def test_mixed_packing_rejects_incompatible_physical_placement(monkeypatch):
    config = mixed_config("BLNHC")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    with pytest.raises(adapter.KVCachedConfigError, match="require uniform pages"):
        adapter.cache_geometry(config)
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    # Moving the large layer would overwrite the next group's block ID.
    config.kv_cache_tensors[1].offset += 32
    with pytest.raises(adapter.KVCachedConfigError, match="exceeds its packed block"):
        adapter.cache_geometry(config)


def test_mixed_packing_rejects_kernel_split_before_allocating(monkeypatch):
    captured = mock_native_allocator(monkeypatch, True)
    with pytest.raises(adapter.KVCachedConfigError, match="KVCACHED_CONTIGUOUS_LAYOUT=false"):
        adapter.allocate_kv_cache(
            mixed_config("BLNHC"), torch.device("cpu"), KVCacheLayout.BLNHC, [1, 2],
        )
    assert captured == []


@pytest.mark.parametrize("layout_name", ["BLNHC", "BLHNC", "LBNHC", "LBHNC"])
@pytest.mark.parametrize("padded,kernel_size", [(None, 1), (128, 1), (128, 2)])
def test_single_layer_kernel_split_uses_dense_page_size(monkeypatch, layout_name, padded, kernel_size):
    contiguous = layout_name.startswith("B")
    captured = mock_native_allocator(monkeypatch, contiguous)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 128)
    spec = FullAttentionSpec(
        block_size=2, num_kv_heads=2, head_size=4,
        dtype=torch.bfloat16, page_size_padded=padded,
    )
    page_bytes = spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[KVCacheTensor(
            size=3 * page_bytes, layers=["a"], block_stride=page_bytes,
            layer_stride=page_bytes if contiguous else 3 * page_bytes,
        )],
        kv_cache_groups=[KVCacheGroupSpec(["a"], spec)],
    )
    if padded is not None and kernel_size == 1:
        before = copy.deepcopy(config)
        with pytest.raises(adapter.KVCachedConfigError, match="dense page is 64 bytes") as error:
            adapter.allocate_kv_cache(
                config, torch.device("cpu"), KVCacheLayout[layout_name], [kernel_size],
            )
        assert "Changing the KV layout does not remove" in str(error.value)
        assert "KVCACHED_CONTIGUOUS_LAYOUT=false" not in str(error.value)
        assert captured == []
        assert config == before
    else:
        caches = adapter.allocate_kv_cache(
            config, torch.device("cpu"), KVCacheLayout[layout_name], [kernel_size],
        )
        assert len(captured) == 1
        assert caches["a"].shape[0] == 3 * (spec.block_size // kernel_size)
        for block in range(caches["a"].shape[0]):
            caches["a"][block].fill_(block + 1)
        for block in range(caches["a"].shape[0]):
            assert torch.all(caches["a"][block] == block + 1)


@pytest.mark.parametrize("enabled,requested,expected", [
    (True, None, False), (True, False, False), (True, True, "conflict"),
    (False, None, True), (False, True, True), (False, False, False),
])
def test_extensible_cache_resolves_before_native_configuration(monkeypatch, enabled, requested, expected):
    class Config:
        kv_transfer_config = None

        def __init__(self):
            self.cache_config = types.SimpleNamespace(enable_extensible_kv_cache=requested)
            self.kv_transfer_config = None

        def _resolve_extensible_kv_cache(self):
            if self.cache_config.enable_extensible_kv_cache is None:
                self.cache_config.enable_extensible_kv_cache = True

        def _post_init_kv_transfer_config(self):
            pass

    monkeypatch.setenv("ENABLE_KVCACHED", str(enabled).lower())
    assert adapter.ExtensibleKVConfigPatch().apply(types.SimpleNamespace(VllmConfig=Config))
    config = Config()
    if expected == "conflict":
        with pytest.raises(adapter.KVCachedConfigError, match="remove --enable-extensible-kv-cache"):
            config._resolve_extensible_kv_cache()
    else:
        config._resolve_extensible_kv_cache()
        assert config.cache_config.enable_extensible_kv_cache is expected


@pytest.mark.skipif(not importlib.metadata.version("vllm").startswith("0.34."),
                    reason="requires the vLLM 0.34 connector access declarations")
@pytest.mark.parametrize("requested", [None, False])
def test_extensible_cache_explains_native_fd_export_rejection(monkeypatch, requested):
    from vllm.config import VllmConfig
    from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig

    class Config:
        _resolve_extensible_kv_cache = VllmConfig._resolve_extensible_kv_cache
        _post_init_kv_transfer_config = VllmConfig._post_init_kv_transfer_config

        def __init__(self):
            self.cache_config = types.SimpleNamespace(enable_extensible_kv_cache=requested,
                                                     _extensible_kv_cache_resolved=False,
                                                     kv_cache_memory_bytes=None,
                                                     num_gpu_blocks_override=None)
            self.parallel_config = types.SimpleNamespace(enable_elastic_ep=False)
            self.kv_transfer_config = KVTransferConfig()

    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(KVTransferConfig, "kv_cache_access", lambda self: KVCacheAccess.EXPORTS_FD)
    assert adapter.ExtensibleKVConfigPatch().apply(types.SimpleNamespace(VllmConfig=Config))
    with pytest.raises(adapter.KVCachedConfigError, match="host-staged transfer mode, or disable KVCached") as error:
        Config()._resolve_extensible_kv_cache()
    assert "file descriptors" in str(error.value.__cause__)


@pytest.mark.skipif(not importlib.metadata.version("vllm").startswith("0.34."),
                    reason="requires the vLLM 0.34 connector access declarations")
@pytest.mark.parametrize("connector,device,extra,offload_backend,error", [
    ("NixlConnector", "cpu", {}, None, None),
    ("NixlConnector", "cuda", {}, None, "registers or exports"),
    ("MooncakeConnector", "cuda", {"custom_mem_pool": "NVLINK"}, None, "connector-owned pool"),
    (None, None, {}, "lmcache", "registers or exports"),
    (None, None, {}, "native", None),
])
def test_extensible_cache_checks_connector_backing(monkeypatch, connector, device, extra, offload_backend, error):
    from vllm.config import VllmConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorBaseType,
        KVConnectorFactory,
    )

    if offload_backend == "lmcache":
        # Exercise vLLM's legacy IPC declaration without the optional LMCache package.
        monkeypatch.setitem(KVConnectorFactory._registry, "LMCacheMPConnector", lambda: KVConnectorBaseType)

    class Config:
        _post_init_kv_transfer_config = VllmConfig._post_init_kv_transfer_config

        def __init__(self):
            self.cache_config = types.SimpleNamespace(enable_extensible_kv_cache=None,
                                                      kv_offloading_size=1 if offload_backend else None,
                                                      kv_offloading_backend=offload_backend)
            self.kv_transfer_config = None
            if connector:
                self.kv_transfer_config = KVTransferConfig(
                    kv_connector=connector, kv_role="kv_both", kv_buffer_device=device,
                    kv_connector_extra_config=extra)

        def _resolve_extensible_kv_cache(self):
            return "native"

    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    assert adapter.ExtensibleKVConfigPatch().apply(types.SimpleNamespace(VllmConfig=Config))
    config = Config()
    assert config._resolve_extensible_kv_cache() == "native"
    assert config.cache_config.enable_extensible_kv_cache is False
    if error:
        with pytest.raises(adapter.KVCachedConfigError, match=error):
            config._post_init_kv_transfer_config()
    else:
        config._post_init_kv_transfer_config()
    if offload_backend == "lmcache":
        assert config.kv_transfer_config is not None
        assert config.kv_transfer_config.kv_connector == "LMCacheMPConnector"


def test_profile_and_failed_initialization_do_not_leak_persistent_scope(monkeypatch):
    calls = []
    attn_utils = types.ModuleType("vllm.v1.worker.gpu.attn_utils")
    setattr(attn_utils, "allocate_kv_cache", lambda config: calls.append(("vanilla", config)))
    monkeypatch.setitem(sys.modules, attn_utils.__name__, attn_utils)
    import vllm.v1.worker.gpu as package

    monkeypatch.setattr(package, "attn_utils", attn_utils, raising=False)
    monkeypatch.setattr(adapter, "allocate_kv_cache", lambda config: calls.append(("native", config)))
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    class Runner:
        def initialize_kv_cache(self, config, is_profiling=False, kv_cache_allocation_context=None):
            attn_utils.allocate_kv_cache(config)
            if config == "fail":
                raise RuntimeError("injected binding failure")
            calls.append(("bound", config))

    runner = Runner()
    assert adapter.ModelRunnerV2Patch().apply(types.SimpleNamespace(
        GPUModelRunner=Runner, init_attn_backend=lambda *args, **kwargs: None,
    ))
    runner.initialize_kv_cache("profile", is_profiling=True)
    runner.initialize_kv_cache("persistent")
    with pytest.raises(RuntimeError, match="binding failure"):
        runner.initialize_kv_cache("fail")
    attn_utils.allocate_kv_cache("outside")
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    runner.initialize_kv_cache("disabled")
    assert calls == [
        ("vanilla", "profile"), ("bound", "profile"),
        ("native", "persistent"), ("bound", "persistent"),
        ("native", "fail"), ("vanilla", "outside"),
        ("vanilla", "disabled"), ("bound", "disabled"),
    ]


@pytest.mark.parametrize("contiguous", [False, True])
def test_layout_negotiation_respects_backend_support(monkeypatch, contiguous):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", contiguous)
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    class Worker:
        def get_supported_kv_cache_layouts(self):
            return ["LBNHC", "BLHNC", "BLNHC"]

    assert adapter.KVLayoutV2Patch().apply(types.SimpleNamespace(Worker=Worker))
    expected = ["BLHNC", "BLNHC"] if contiguous else ["LBNHC"]
    assert Worker().get_supported_kv_cache_layouts() == expected
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert Worker().get_supported_kv_cache_layouts() == ["LBNHC", "BLHNC", "BLNHC"]


@pytest.mark.parametrize("spec_type", [CrossAttentionSpec, SinkFullAttentionSpec])
def test_rejects_unqualified_attention_types_before_native_allocation(monkeypatch, spec_type):
    captured = mock_native_allocator(monkeypatch, True)
    config = uniform_config(True)
    spec = spec_type(block_size=2, num_kv_heads=2, head_size=4, dtype=torch.bfloat16)
    # Exercise expansion as well as subclasses of supported attention types.
    config.kv_cache_groups[0].kv_cache_spec = UniformTypeKVCacheSpecs(
        block_size=2, kv_cache_specs={"a": spec, "b": spec},
    )
    with pytest.raises(adapter.KVCachedConfigError):
        adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.BLNHC, [2, 2])
    assert not captured


@pytest.mark.skipif("host_resident" not in KVCacheTensor.__dataclass_fields__, reason="no host-resident tensors")
def test_host_resident_tensor_is_rejected(monkeypatch):
    mock_native_allocator(monkeypatch, True)
    config = uniform_config(True)
    config.kv_cache_tensors[0] = dataclasses.replace(config.kv_cache_tensors[0], host_resident=True)
    with pytest.raises(adapter.KVCachedConfigError, match="host-resident"):
        adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.BLNHC, [2, 2])


@pytest.mark.skipif("storage_block_size" not in MLAAttentionSpec.__dataclass_fields__, reason="no MLA storage override")
def test_mla_storage_block_size_overrides_kernel_block(monkeypatch):
    # Mirrors vLLM 0.30 worker/utils.allocate_kv_cache for storage-sized MLA views.
    mock_native_allocator(monkeypatch, False)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(total_memory=4 * 1024**2))
    import vllm.v1.kv_cache_interface as kv_interface

    seen = []
    native_views = kv_interface.create_kv_cache_views

    def record(*args, **kwargs):
        seen.append(args[5] if len(args) > 5 else kwargs.get("kernel_block_size"))
        return native_views(*args, **kwargs)

    monkeypatch.setattr(kv_interface, "create_kv_cache_views", record)
    spec = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16,
                            storage_block_size=32)
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[KVCacheTensor(size=442368, layers=["a", "b"],
                                        layer_stride=221184, block_stride=73728)],
        kv_cache_groups=[KVCacheGroupSpec(["a", "b"], spec)],
    )
    caches = adapter.allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.LBNHC, [64])
    assert seen == [32, 32]
    assert caches["a"].shape[0] == 6


def make_qsa_plan(layout, tokens, draft_tokens, num_blocks):
    if importlib.util.find_spec("vllm.models.qwen4_exp.common.qsa_indexer"):
        from vllm.models.qwen4_exp.common.qsa_indexer import (
            QSACompressedKeyCache,
            QSARawKeyCache,
        )
    else:
        from vllm.models.qwen4_exp.common.qsa_cache import (
            QSACompressedKeyCache,
            QSAKeyStateCache as QSARawKeyCache,
        )

    engine = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(block_size=tokens, num_gpu_blocks_override=num_blocks,
                                           enable_extensible_kv_cache=False,
                                           prefix_cache_retention_interval=None,
                                           get_resolved_kv_cache_layout=lambda: layout),
        model_config=types.SimpleNamespace(max_model_len=1, original_max_model_len=1),
        device_config=types.SimpleNamespace(device_type="cuda"),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1, decode_context_parallel_size=1,
                                              prefill_context_parallel_size=1),
        scheduler_config=types.SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
        attention_config=types.SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        num_speculative_tokens=draft_tokens,
        num_prefill_lookahead_tokens=draft_tokens,
    )
    kwargs = dict(head_size=128, dtype=torch.bfloat16, compress_ratio=4,
                  cache_config=engine.cache_config, vllm_config=engine)
    ring = QSARawKeyCache(prefix="ring", cache_rope_positions=True, **kwargs)
    index = QSACompressedKeyCache(prefix="index", **kwargs)
    specs = {
        "ring": ring.get_kv_cache_spec(engine),
        "main": FullAttentionSpec(block_size=tokens, num_kv_heads=2, head_size=256,
                                  dtype=torch.bfloat16),
        "index": index.get_kv_cache_spec(engine),
    }
    groups = planning.get_kv_cache_groups(engine, specs)
    config = planning.get_kv_cache_config_from_groups(engine, groups, available_memory=16 * 1024**2)
    return engine, specs, config, ring, index


@pytest.mark.parametrize("layout", ["BLNHC", "BLHNC"])
@pytest.mark.parametrize("tokens,draft_tokens,ring_slots,page_mib", [
    (64, 0, 4, 2), (64, 2, 8, 2), (1024, 0, 4, 4), (1104, 6, 12, 4),
])
def test_qsa_ring_and_compressed_index(monkeypatch, layout, tokens, draft_tokens, ring_slots, page_mib):
    from vllm.v1.worker.utils import allocate_kv_cache as allocate_native

    layout = KVCacheLayout[layout]
    allocated = mock_native_allocator(monkeypatch, True)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: types.SimpleNamespace(total_memory=32 * 1024**2))
    num_blocks = 64 if tokens == 64 else 8
    engine, specs, config, ring, index = make_qsa_plan(layout, tokens, draft_tokens, num_blocks)
    adapter.validate_qsa_cache_plan(engine, [config])
    scheduler = generate_scheduler_kv_cache_config([config])
    geometry = adapter.cache_geometry(scheduler)
    assert adapter.cache_geometry(config) == geometry
    assert geometry.block_size == tokens
    assert geometry.physical_page_size == page_mib * 1024**2
    other_specs = {**specs, "main": dataclasses.replace(specs["main"], num_kv_heads=1)}
    other_groups = planning.get_kv_cache_groups(engine, other_specs)
    other = planning.get_kv_cache_config_from_groups(engine, other_groups, available_memory=16 * 1024**2)
    with pytest.raises(adapter.KVCachedConfigError, match="different block-to-page mappings"):
        adapter.validate_qsa_cache_plan(engine, [config, other])

    native = allocate_native(config, torch.device("cpu"), layout)
    caches = adapter.allocate_kv_cache(config, torch.device("cpu"), layout)
    assert allocated[0][-1]["page_size"] == geometry.physical_page_size
    for name, expected in native.items():
        assert caches[name].shape == expected.shape
        assert caches[name].stride() == expected.stride()
        assert caches[name].storage_offset() == expected.storage_offset()

    ring.bind_kv_cache(caches["ring"])
    index.bind_kv_cache(caches["index"])
    assert ring.key_cache.shape == (num_blocks, ring_slots, 1, 128)
    assert index.kv_cache.shape == (num_blocks, tokens // 4, 1, 128)
    # Main KV and its compressed index share a logical block. The request's
    # private ring gets a different block ID from vLLM's CircularBufferManager.
    caches["main"][1].fill_(1)
    index.kv_cache[1].fill_(2)
    ring.key_cache[2].fill_(3)
    ring.rope_position_cache[2].fill_(2**40 + 1)
    assert torch.all(ring.key_cache[2] == 3)
    assert torch.all(ring.rope_position_cache[2] == 2**40 + 1)
    assert torch.all(caches["main"][1] == 1)
    assert torch.all(index.kv_cache[1] == 2)


def test_non_qsa_plan_keeps_native_capacity_despite_model_hint(monkeypatch):
    from kvcached.integration.vllm import patches

    config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[])
    engine = types.SimpleNamespace(model_config=types.SimpleNamespace(
        hf_text_config=types.SimpleNamespace(indexer_compress_ratio=4)))
    hooks = types.SimpleNamespace(
        EngineCore=type("EngineCore", (), {}),
        get_kv_cache_configs=lambda *args: [config],
        update_kv_cache_capacity=lambda engine, plan: plan,
    )
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    assert patch.patch_engine_init(hooks)
    assert hooks.get_kv_cache_configs(engine, [], []) == [config]
    assert hooks.update_kv_cache_capacity(engine, config) is config


def test_qsa_admission_and_auto_fit_include_spanning_blocks(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    from kvcached.integration.vllm import patches

    engine, specs, config, _, _ = make_qsa_plan(KVCacheLayout.BLNHC, 1024, 0, 128)
    hooks = types.SimpleNamespace(
        EngineCore=type("EngineCore", (), {}),
        get_kv_cache_configs=planning.get_kv_cache_configs,
        update_kv_cache_capacity=kv_cache_utils.update_kv_cache_capacity,
    )
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    assert patch.patch_engine_init(hooks)
    geometry = adapter.cache_geometry(config)
    assert geometry.page_bytes == 1_081_344
    assert geometry.allocatable_blocks(128) == 127

    # One null and one request-private ring leave 126 token blocks.
    limit = 126 * 1024
    engine.model_config.original_max_model_len = engine.model_config.max_model_len = limit
    group_args = (planning.get_kv_cache_groups(engine, specs),) if (
        "global_kv_cache_groups" in inspect.signature(planning.get_kv_cache_configs).parameters
    ) else ()
    args = (engine, [specs], [128 * geometry.num_pools * geometry.page_bytes], *group_args)
    assert planning.get_kv_cache_configs(*args)[0].num_blocks == 128
    # With spanning blocks the managed limit matches the native limit.
    engine.model_config.original_max_model_len = engine.model_config.max_model_len = limit + 1
    with pytest.raises(ValueError, match="max|KV cache"):
        hooks.get_kv_cache_configs(*args)
    engine.model_config.original_max_model_len = -1
    configs = hooks.get_kv_cache_configs(*args)
    assert engine.model_config.max_model_len == limit
    assert configs[0].num_blocks == 128
    scheduler = generate_scheduler_kv_cache_config(configs)
    hooks.update_kv_cache_capacity(engine, scheduler)
    assert scheduler.num_blocks == 128
    expected = dataclasses.replace(scheduler, num_blocks=127)
    assert engine.cache_config.kv_cache_size_tokens == kv_cache_utils.get_kv_cache_capacity(engine, expected)[0]
    engine.model_config.max_model_len = 1024
    hooks.update_kv_cache_capacity(engine, scheduler)
    assert engine.cache_config.kv_cache_max_concurrency == 63.5
    engine.model_config.max_model_len = limit
    engine.model_config.original_max_model_len = limit
    assert hooks.get_kv_cache_configs(*args)[0].num_blocks == 128


@pytest.mark.parametrize("tp,pcp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage_ranks_are_unique_across_pcp(monkeypatch, tp, pcp):
    from vllm.distributed import parallel_state

    from kvcached.integration.vllm.patches import stage_rank_and_size

    config = types.SimpleNamespace(prefill_context_parallel_size=pcp)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: tp)
    ranks = []
    for pcp_rank in range(pcp):
        for tp_rank in range(tp):
            monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: tp_rank)
            monkeypatch.setattr(parallel_state, "get_pcp_group",
                                lambda: types.SimpleNamespace(rank_in_group=pcp_rank), raising=False)
            rank, size = stage_rank_and_size(config)
            assert size == tp * pcp
            ranks.append(rank)
    assert ranks == list(range(tp * pcp))
