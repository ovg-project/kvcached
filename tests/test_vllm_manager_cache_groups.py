# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
if importlib.metadata.version("vllm").split("+")[0] not in ("0.35.0rc0", "0.35.0", "0.36.0"):
    pytest.skip("requires vLLM 0.35–0.36 manager-owned groups", allow_module_level=True)

import torch
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups

from kvcached.integration.vllm import model_runner_v2 as adapter
from kvcached.integration.vllm.patches import _count_prefix_cacheable_groups


def _project(groups, layers):
    if hasattr(KVCacheGroup, "for_layers"):
        return [group.for_layers(layers) for group in groups]
    return planning._project_kv_cache_groups_to_worker(groups, layers)


def _engine(layout):
    cache = SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout, prefix_cache_retention_interval=None)
    return SimpleNamespace(cache_config=cache, attention_config=SimpleNamespace(hisparse_config=None))


def test_attention_free_plan_passes_through_qsa_hook(monkeypatch):
    from kvcached.integration.vllm import patches

    engine = _engine(KVCacheLayout.BLNHC)
    plan = planning.get_kv_cache_config_from_groups(engine, [], 1)
    hooks = SimpleNamespace(
        EngineCore=type("EngineCore", (), {}),
        get_kv_cache_configs=lambda *args: [plan],
        generate_scheduler_kv_cache_config=lambda configs: configs[0],
    )
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    assert patch.patch_engine_init(hooks)
    assert hooks.get_kv_cache_configs(engine)[0] is plan


@pytest.mark.parametrize("contiguous", [True, False])
def test_projected_group_uses_only_its_stage_storage(monkeypatch, contiguous):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", contiguous)
    layout = KVCacheLayout.BLNHC if contiguous else KVCacheLayout.LBNHC
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    groups = [KVCacheGroup.from_layers({"a": layer, "b": layer, "c": layer})]
    engine = _engine(layout)
    configs = []

    for names in (["a", "b"], ["c"]):
        local = _project(groups, dict.fromkeys(names, layer))
        config = planning.get_kv_cache_config_from_groups(engine, local, 64)
        add_kv_sharing_layers_to_kv_cache_groups({"borrower": names[0]}, local)
        assert adapter._with_owner_spec_lookup(config, {"borrower": names[0]}) is config
        geometry = adapter.cache_geometry(config)
        assert (geometry.block_size, geometry.page_bytes, geometry.num_pools) == (16, spec.page_size_bytes, len(names))
        assert _count_prefix_cacheable_groups(local) == 1
        configs.append(config)
    adapter.validate_stage_mappings(configs)


def _attention_layers(sliding_block_size, full_head_size):
    # Gemma-4 E2B's 15 layers with storage: four sliding-window layers, then a
    # full-attention layer with twice the bytes per token, three times over.
    sliding = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=sliding_block_size, num_kv_heads=1, head_size=256,
                      dtype=torch.bfloat16), sliding_window=512)
    full = FullAttentionManager.layer_config(
        AttentionSpec(block_size=64, num_kv_heads=1, head_size=full_head_size, dtype=torch.bfloat16))
    return {f"layer{i}": full if i % 5 == 4 else sliding for i in range(15)}


def test_layer_outer_groups_with_different_block_sizes(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    engine = _engine(KVCacheLayout.LBNHC)
    engine.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    groups = planning.get_kv_cache_groups(engine, _attention_layers(64, 512))
    # vLLM doubles the sliding-window block size to give every layer one page size.
    assert [group.block_size for group in groups] == [128, 128, 128, 128, 64]
    assert {spec.page_size_bytes for group in groups for spec in group.kv_cache_specs.values()} == {131072}
    config = planning.get_kv_cache_config_from_groups(engine, groups, 64)
    scheduler = adapter.cache_geometry(config)
    assert (scheduler.block_size, scheduler.page_bytes, scheduler.num_pools) == (64, 131072, 3)
    # The worker adds layers 15-34, which borrow the KV of layers 13 and 14.
    borrowers = {f"layer{i}": "layer14" if i % 5 == 4 else "layer13" for i in range(15, 35)}
    add_kv_sharing_layers_to_kv_cache_groups(borrowers, config.kv_cache_groups)
    assert sorted(len(group.layer_names) for group in config.kv_cache_groups) == [3, 3, 3, 7, 19]
    assert adapter.cache_geometry(config) == scheduler


def test_layer_outer_groups_with_different_page_sizes_are_rejected(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    # Block sizes 128 and 64 again, but the full-attention page is twice the other.
    layers = _attention_layers(128, 1024)
    groups = [KVCacheGroup.from_layers({name: layers[name]}) for name in ("layer0", "layer4")]
    assert [group.block_size for group in groups] == [128, 64]
    tensors = [SimpleNamespace(layers=[name], size=64 * layers[name].spec.page_size_bytes)
               for name in ("layer0", "layer4")]
    config = SimpleNamespace(kv_cache_groups=groups, kv_cache_tensors=tensors, num_blocks=64)
    with pytest.raises(adapter.KVCachedConfigError, match=r"uniform pages.*\[131072, 262144\]"):
        adapter.cache_geometry(config)


def test_private_ring_on_another_stage_keeps_its_policy():
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    owner = FullAttentionManager.layer_config(spec)
    ring = CircularBufferManager.layer_config(spec)
    groups = [KVCacheGroup.from_layers({"a": owner}), KVCacheGroup.from_layers({"ring": ring})]
    local = _project(groups, {"a": owner})
    assert not local[1].layer_names
    assert _count_prefix_cacheable_groups(local) == 1
    config = planning.get_kv_cache_config_from_groups(_engine(KVCacheLayout.BLNHC), local, 1024)
    assert adapter.has_qsa_ring(config)
    with pytest.raises(adapter.KVCachedConfigError, match="Unsupported KV cache group"):
        adapter.cache_geometry(SimpleNamespace(kv_cache_groups=[replace(local[0], host_resident=True)]))
    with pytest.raises(adapter.KVCachedConfigError, match="attention group"):
        adapter.cache_geometry(SimpleNamespace(kv_cache_groups=[]))


def test_scheduler_rejects_different_page_mappings(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 << 20)
    engine = _engine(KVCacheLayout.BLNHC)
    stage_configs = []
    for heads in (1, 2):
        spec = AttentionSpec(block_size=16, num_kv_heads=heads, head_size=64, dtype=torch.float16)
        group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
        stage_configs.append(planning.get_kv_cache_config_from_groups(engine, [group], 2048))
    with pytest.raises(adapter.KVCachedConfigError, match="different physical pages"):
        adapter.validate_stage_mappings(stage_configs)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_split_padded_layer_pages(monkeypatch, layout):
    import kvcached.integration.vllm as integration

    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 4096)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=65536))
    interfaces = SimpleNamespace(
        _kvcached_initialized=True, logger=logging.getLogger(__name__),
        create_kv_tensors=lambda size, *args, **kwargs: [torch.zeros(size, dtype=torch.int8)],
    )
    monkeypatch.setattr(integration, "interfaces", interfaces, raising=False)
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16, page_size_padded=4096)
    group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    config = planning.get_kv_cache_config_from_groups(_engine(layout), [group], 4)
    view = adapter.allocate_kv_cache(config, torch.device("cpu"), layout, [8])["layer"]
    assert view.shape[0] == 8
    assert view.stride(0) * view.element_size() == 2048
    for i in range(8):
        view[i].fill_(i)
    assert [part.flatten()[0].item() for part in view] == list(range(8))


def test_retry_without_hit_discards_abandoned_mamba_parent():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    from kvcached.integration.vllm.allocation_attempt import AllocationAttempt

    pool = BlockPool(16, enable_caching=True, hash_block_size=16)
    spec = MambaSpec(block_size=16, shapes=((2, 4),), dtypes=(torch.float16,))
    layer = MambaManager.layer_config(spec, enable_prefix_caching=True)
    manager = MambaManager(KVCacheGroup.from_layers({"m": layer}), pool, enable_caching=True,
                           kv_cache_group_id=0, scheduler_block_size=16)
    hit, = pool.get_new_blocks(1)
    hit.set_block_hash(b"parent" + bytes(4))

    def fail_later(*args):
        raise RuntimeError("injected physical miss")

    coordinator = SimpleNamespace(single_type_managers=[manager],
                                  get_num_blocks_to_allocate=lambda: 1,
                                  allocate_new_computed_blocks=manager.add_local_computed_blocks,
                                  allocate_new_blocks=fail_later)
    attempt = AllocationAttempt(coordinator)
    attempt.begin("req")
    coordinator.get_num_blocks_to_allocate()
    coordinator.allocate_new_computed_blocks("req", [hit], 16, 0)
    assert manager._req_hit["req"] == b"parent"
    with pytest.raises(RuntimeError, match="physical miss"):
        coordinator.allocate_new_blocks("req")
    attempt.rollback()
    attempt.end()
    assert hit.ref_cnt == 1
    manager.add_local_computed_blocks("req", [], 0, 0)
    assert "req" not in manager._req_hit


def test_manager_dsa_pipeline_uses_layer_config_specs(monkeypatch):
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

    from kvcached.integration.vllm import patches

    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 * 1024**2)
    mla = MLAAttentionSpec(block_size=64, num_kv_heads=1, max_tp_shards=1,
                           head_size=656, dtype=torch.uint8, cache_dtype_str="fp8_ds_mla", block_stride_alignment=656)
    index = MLAAttentionSpec(block_size=64, num_kv_heads=1, max_tp_shards=1,
                             head_size=132, dtype=torch.uint8, cache_role=SparseCacheRole.INDEXER)
    layers = {"mla": FullAttentionManager.layer_config(mla),
              "index": FullAttentionManager.layer_config(index)}
    group = KVCacheGroup.from_layers(layers)
    native_bytes = planning._get_kv_cache_bytes_per_block
    aligned = adapter.with_packed_dsa_block_bytes(native_bytes)
    assert aligned([group], KVCacheLayout.LBNHC) == native_bytes([group], KVCacheLayout.LBNHC)
    monkeypatch.setattr(planning, "_get_kv_cache_bytes_per_block", aligned)
    engine_config = _engine(KVCacheLayout.BLNHC)
    engine_config.cache_config.num_gpu_blocks_override = 128
    engine_config.parallel_config = SimpleNamespace(pipeline_parallel_size=2, decode_context_parallel_size=1)
    engine_config.model_config = SimpleNamespace(max_model_len=128, original_max_model_len=128)
    groups = [group]

    @adapter.with_pipeline_dsa_geometry
    def plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        assert global_kv_cache_groups is groups
        assert layer_configs == [layers, layers]
        return [planning.get_kv_cache_config_from_groups(vllm_config, groups, 128) for _ in available_memory]

    @adapter.with_pipeline_executor
    def initialize(engine):
        return plan(engine_config, layer_configs=[layers, layers], available_memory=[2**30, 2**30],
                    global_kv_cache_groups=groups)

    executor = SimpleNamespace(collective_rpc=lambda method: [(2**30, 2**30, 2**30)] * 2)
    stages = initialize(SimpleNamespace(model_executor=executor))
    hooks = SimpleNamespace(EngineCore=type("EngineCore", (), {}))
    unified = hasattr(planning, "plan_kv_cache")
    if unified:
        hooks.plan_kv_cache = lambda *args: (replace(stages[0], kv_cache_tensors=[]), stages)
    else:
        hooks.generate_scheduler_kv_cache_config = kv_cache_utils.generate_scheduler_kv_cache_config
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    assert patch.patch_engine_init(hooks)
    if unified:
        engine_config.parallel_config.pipeline_parallel_size = 1
        scheduler, _ = hooks.plan_kv_cache(engine_config, [layers] * 2, [2**30] * 2, groups)
        assert scheduler.kv_cache_tensors == []
    else:
        scheduler = hooks.generate_scheduler_kv_cache_config(stages)
    for stage in stages:
        tensor = stage.kv_cache_tensors[0]
        assert tensor.block_stride % mla.state_content_size_bytes == 0
        geometry = adapter.cache_geometry(stage)
        assert stage._kvcached_dsa_pool_count == geometry.num_pools == 1
        assert adapter.cache_geometry(scheduler) == geometry

    single = planning.get_kv_cache_config_from_groups(engine_config, groups, 128)
    assert adapter.cache_geometry(single).num_pools > 1
    if unified:
        stages = [single]
        scheduler, _ = hooks.plan_kv_cache(engine_config, [layers], [2**30], groups)
    else:
        scheduler = hooks.generate_scheduler_kv_cache_config([single])
    assert single._kvcached_dsa_pool_count == 1
    assert adapter.cache_geometry(scheduler) == adapter.cache_geometry(single)


@pytest.mark.skipif(not hasattr(planning, "plan_kv_cache"), reason="unified planner since 0.36")
@pytest.mark.parametrize("contiguous", [False, True])
def test_unified_plan_preserves_worker_offload_payloads(monkeypatch, contiguous):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
        validate_extra_config,
    )

    from kvcached.integration.vllm import patches
    from kvcached.integration.vllm.offload_config import declared_payload

    class EngineCore:
        def _initialize_kv_caches(self, config):
            pass

    hooks = SimpleNamespace(EngineCore=EngineCore, plan_kv_cache=planning.plan_kv_cache)
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    assert patch.patch_engine_init(hooks)
    assert not getattr(EngineCore._initialize_kv_caches, "_kvcached_offload_init", False)

    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", contiguous)
    monkeypatch.setattr(adapter, "enable_kvcached", lambda: True)
    layout = KVCacheLayout.BLNHC if contiguous else KVCacheLayout.LBNHC
    engine = _engine(layout)
    engine.cache_config.enable_extensible_kv_cache = False
    engine.cache_config.kv_cache_layout = layout
    engine.cache_config.num_gpu_blocks_override = 1024
    engine.max_in_flight_tokens = 64
    engine.model_config = SimpleNamespace(max_model_len=128, original_max_model_len=128)
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    first, last = {"a": layer, "b": layer}, {"c": layer}
    group = KVCacheGroup.from_layers({**first, **last})
    engine.parallel_config = SimpleNamespace(
        tensor_parallel_size=2, pipeline_parallel_size=2, decode_context_parallel_size=1,
        rank=0, local_world_size=4, world_size=4, prefill_context_parallel_size=1,
        data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=0)
    engine.model_config.model = "test"
    engine.model_config.use_mla = False
    engine.cache_config.block_size = 16
    engine.cache_config.prefix_match_unit = None
    engine.cache_config.cache_dtype = "float16"
    engine.kv_events_config = None
    engine.kv_transfer_config = SimpleNamespace(
        kv_connector="OffloadingConnector", engine_id="test",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 26})
    scheduler, workers = hooks.plan_kv_cache(engine, [first, first, last, last], [2**30] * 4, [group])
    for config in (scheduler, *workers):
        offload = build_offloading_config(engine, config)
        validate_extra_config(offload)
        assert offload.worker_kv_bytes_per_block == 2 * spec.page_size_bytes
        assert not offload.replicated_layout

    assert not scheduler.kv_cache_tensors and scheduler.kv_cache_groups == [group]
    assert scheduler._kvcached_native_workers == 4
    assert adapter.cache_geometry(scheduler) == adapter.cache_geometry(workers[0])
    assert [declared_payload(worker) for worker in workers] == [
        n * spec.page_size_bytes for n in (2, 2, 1, 1)]


@pytest.mark.skipif(not hasattr(planning, "plan_kv_cache"), reason="0.36 transfer job contract")
def test_native_job_keeps_copy_pins_until_all_workers_report():
    from unittest.mock import Mock

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from kvcached.integration.vllm.offload_pins import OffloadCopyPins

    held = {}
    manager = Mock()
    manager.pin_copy_job.side_effect = lambda job, ids: held.update({job: list(ids)})
    manager.unpin_copy_job.side_effect = held.pop
    pins = OffloadCopyPins(manager, 4, GPULoadStoreSpec, ())
    gpu = GPULoadStoreSpec([7, 8], [2], [0])
    meta = OffloadingConnectorMetadata(load_jobs={1: TransferJob("load", Mock(), gpu)},
                                       store_jobs={2: TransferJob("store", gpu, Mock())})
    pins.after_build(None, meta)
    pins.completed({1: 3, 2: 2})
    assert held == {1: [7, 8], 2: [7, 8]}
    pins.completed({1: 1, 2: 2})
    assert not held


def test_qsa_packed_stride_preserves_native_views_on_uneven_stages(monkeypatch):
    from vllm.v1.worker.utils import allocate_kv_cache

    import kvcached.integration.vllm as integration

    layout = KVCacheLayout.BLNHC
    engine = _engine(layout)
    stride = 1_073_152
    spec = AttentionSpec(block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16,
                         page_size_padded=stride)
    attention = FullAttentionManager.layer_config(spec)
    ring = CircularBufferManager.layer_config(replace(spec, block_size=4, page_size_padded=None))
    groups = [KVCacheGroup.from_layers(dict.fromkeys(["a0", "a1"], attention)),
              KVCacheGroup.from_layers(dict.fromkeys(["r0", "r1", "r2", "r3"], ring))]
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=36 << 20))
    buffers = []

    def reserve(size, elem_size, device, pools, **kwargs):
        assert pools == 1 and kwargs["page_size"] == 4 << 20
        buffers.append(torch.zeros(size, dtype=torch.int8))
        return buffers[-1:]

    monkeypatch.setattr(integration, "interfaces", SimpleNamespace(
        _kvcached_initialized=True, logger=logging.getLogger(__name__), create_kv_tensors=reserve,
    ), raising=False)
    configs = []
    for names in (["a0", "r0", "r1", "r2"], ["a1", "r3"]):
        local = _project(groups, dict.fromkeys(names))
        config = planning.get_kv_cache_config_from_groups(engine, local, 32)
        geometry = adapter.cache_geometry(config)
        assert geometry.has_qsa_ring and _count_prefix_cacheable_groups(local) == 1
        assert geometry.page_bytes == stride and geometry.num_pools == 1
        page = geometry.physical_page_size
        # Whole-page backing maps every logical ID (including straddling and
        # tail blocks), leaving num_blocks - 1 usable IDs after the null block.
        last = config.num_blocks - 1
        assert geometry.allocatable_blocks(config.num_blocks) == last
        views = allocate_kv_cache(
            config, torch.device("cpu"), layout,
            allocate=lambda size: adapter._allocate_packed_buffer(config, "cpu", layout, None, size),
        )
        assert set(views) == set(names)
        for tensor in config.kv_cache_tensors:
            for index, name in enumerate(tensor.layers):
                for block in (1, page // stride, last):
                    row = views[name][block].view(torch.uint8)
                    row[(0,) * row.ndim] = 73
                    offset = block * stride + tensor.offset + index * tensor.layer_stride
                    assert buffers[-1][offset].item() == 73
        configs.append(config)
    adapter.validate_stage_mappings(configs)
    assert len(buffers) == 2


@pytest.mark.skipif(not hasattr(planning, "plan_kv_cache"), reason="unified planner since 0.36")
def test_qsa_unified_plan_checks_post_rounding_capacity(monkeypatch):
    from kvcached.integration.vllm import patches

    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 << 20)
    monkeypatch.setattr(adapter, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    layout = KVCacheLayout.BLNHC
    engine = _engine(layout)
    engine.cache_config.enable_extensible_kv_cache = False
    engine.cache_config.kv_cache_layout = layout
    engine.cache_config.num_gpu_blocks_override = 192
    engine.max_in_flight_tokens = 64
    engine.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1)
    engine.model_config = SimpleNamespace(max_model_len=64, original_max_model_len=64)
    spec = AttentionSpec(block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    main = FullAttentionManager.layer_config(spec)
    raw = CircularBufferManager.layer_config(replace(spec, block_size=4))
    groups = [KVCacheGroup.from_layers({"attn": main}), KVCacheGroup.from_layers({"ring": raw})]
    hooks = SimpleNamespace(EngineCore=type("EngineCore", (), {}),
                            plan_kv_cache=planning.plan_kv_cache,
                            update_kv_cache_capacity=lambda cfg, plan: plan.num_blocks)
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    assert patch.patch_engine_init(hooks)
    args = (engine, [{"attn": main, "ring": raw}], [2**30], groups)
    scheduler, workers = hooks.plan_kv_cache(*args)
    assert scheduler.num_blocks == workers[0].num_blocks == 192
    # 192 logical blocks (3 MiB) are backed across 2 physical 2 MiB pages,
    # giving 191 usable IDs after reserving null block 0.
    assert hooks.update_kv_cache_capacity(engine, scheduler) == 191
    assert scheduler.num_blocks == 192
    # 190 attention blocks plus one private ring fit the 191 usable IDs.
    engine.model_config.max_model_len = engine.model_config.original_max_model_len = 190 * 64
    scheduler, workers = hooks.plan_kv_cache(*args)
    assert scheduler.num_blocks == workers[0].num_blocks == 192
    assert hooks.update_kv_cache_capacity(engine, scheduler) == 191
    # 191 attention blocks plus one private ring exceed the 191 usable IDs.
    engine.model_config.max_model_len = engine.model_config.original_max_model_len = 191 * 64
    with pytest.raises(ValueError, match="max seq len"):
        hooks.plan_kv_cache(*args)

    # Verify the ElasticBlockPool and KVCacheManager match admission and reporting,
    # accounting for both null block 0 and the request-private ring block.
    import types

    from vllm.v1.core import block_pool as native_block_pool

    import kvcached.integration.vllm.interfaces as kvi
    import kvcached.kv_cache_manager as kcm
    from tests.test_vllm_backing_capacity import _StubInternalPage, _StubPageAllocator, _SyncThread

    monkeypatch.setattr(kcm, "PageAllocator", _StubPageAllocator)
    monkeypatch.setattr(kcm, "InternalPage", _StubInternalPage)
    monkeypatch.setattr(kcm, "kv_tensors_created", lambda *a, **kw: True)
    monkeypatch.setattr(kcm.threading, "Thread", _SyncThread)
    monkeypatch.setattr(kvi, "_kvcached_initialized", True)
    monkeypatch.setattr(kvi, "should_use_worker_ipc", lambda: False)
    kvi.clear_registered_kv_cache_pools(integration="vllm")
    kvi._created_kv_tensor_capacity.clear()

    geometry = adapter.cache_geometry(workers[0])
    target = types.ModuleType("_test_qsa_unified_block_pool")
    target.BlockPool = native_block_pool.BlockPool  # type: ignore[attr-defined]
    target.KVCacheBlock = native_block_pool.KVCacheBlock  # type: ignore[attr-defined]
    assert patches.ElasticBlockPoolPatch().apply(target)
    try:
        pool = target.ElasticBlockPool(
            num_gpu_blocks=scheduler.num_blocks,
            block_size=geometry.block_size,
            cell_size=geometry.cell_size,
            num_layers=geometry.num_pools,
            enable_caching=False,
            mrv2_geometry=geometry,
        )
        assert pool._qsa_allocatable_blocks == 191
        assert pool.kv_cache_manager.num_blocks == 256
        assert pool.kv_cache_manager.logical_num_blocks == 192
        assert pool.kv_cache_manager.max_block_id == 192
        assert pool.kv_cache_manager.page_allocator.num_total_pages == 2
        assert pool.null_block.block_id == 0
        assert pool.get_num_free_blocks() == 191
        assert pool.get_usage() == 0.0

        attn_mgr = FullAttentionManager(
            groups[0], pool, enable_caching=False, kv_cache_group_id=0, scheduler_block_size=64
        )
        ring_mgr = CircularBufferManager(
            groups[1], pool, enable_caching=False, kv_cache_group_id=1, scheduler_block_size=64
        )
        ring_blocks = ring_mgr.allocate_new_blocks("req-max", 190 * 64, 190 * 64)
        attn_blocks = attn_mgr.allocate_new_blocks("req-max", 190 * 64, 190 * 64)
        assert len(ring_blocks) == 1
        assert len(attn_blocks) == 190
        allocated_ids = {b.block_id for b in ring_blocks + attn_blocks}
        assert allocated_ids == set(range(1, 192))
        assert pool.get_num_free_blocks() == 0
        assert pool.get_usage() == pytest.approx(1.0)
        assert pool.kv_cache_manager.alloc(1) is None
    finally:
        kvi.clear_registered_kv_cache_pools(integration="vllm")
        kvi._created_kv_tensor_capacity.clear()


def test_dflash_draft_group_geometry(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", False)
    spec = AttentionSpec(block_size=64, num_kv_heads=8, head_size=128,
                         head_size_v=128, dtype=torch.bfloat16)
    full = FullAttentionManager.layer_config(spec)
    draft = DFlashSlidingWindowManager.layer_config(
        spec, sliding_window=1024, num_speculative_tokens=7,
        max_in_flight_steps=1, num_lookahead_tokens=0)
    groups = [KVCacheGroup.from_layers({"target": full}),
              KVCacheGroup.from_layers({"draft0": draft, "draft1": draft})]
    config = planning.get_kv_cache_config_from_groups(_engine(KVCacheLayout.LBNHC), groups, 64)
    geometry = adapter.cache_geometry(config)
    assert (geometry.block_size, geometry.page_bytes, geometry.num_pools) == (64, 262144, 2)
    assert adapter.native_block_plan(config.kv_cache_groups) == (
        (FullAttentionManager, 64), (DFlashSlidingWindowManager, 64))
