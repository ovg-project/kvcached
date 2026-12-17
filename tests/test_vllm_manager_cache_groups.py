# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
if importlib.metadata.version("vllm").split("+")[0] not in ("0.35.0rc0", "0.35.0"):
    pytest.skip("requires vLLM 0.35.0 manager-owned groups", allow_module_level=True)

import torch
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import add_kv_sharing_layers_to_kv_cache_groups

from kvcached.integration.vllm import model_runner_v2 as adapter
from kvcached.integration.vllm.patches import _count_prefix_cacheable_groups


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
        local = planning._project_kv_cache_groups_to_worker(groups, dict.fromkeys(names, layer))
        config = planning.get_kv_cache_config_from_groups(engine, local, 64)
        add_kv_sharing_layers_to_kv_cache_groups({"borrower": names[0]}, local)
        assert adapter._with_owner_spec_lookup(config, {"borrower": names[0]}) is config
        geometry = adapter.cache_geometry(config)
        assert (geometry.block_size, geometry.page_bytes, geometry.num_pools) == (16, spec.page_size_bytes, len(names))
        assert _count_prefix_cacheable_groups(local) == 1
        configs.append(config)
    adapter.validate_stage_mappings(configs)


def test_private_ring_on_another_stage_keeps_its_policy():
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    owner = FullAttentionManager.layer_config(spec)
    ring = CircularBufferManager.layer_config(spec)
    groups = [KVCacheGroup.from_layers({"a": owner}), KVCacheGroup.from_layers({"ring": ring})]
    local = planning._project_kv_cache_groups_to_worker(groups, {"a": owner})
    assert not local[1].layer_names
    assert _count_prefix_cacheable_groups(local) == 1
    with pytest.raises(adapter.KVCachedConfigError, match="whole-block admission"):
        adapter.cache_geometry(SimpleNamespace(kv_cache_groups=local))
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
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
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
    hooks = SimpleNamespace(
        EngineCore=type("EngineCore", (), {}),
        generate_scheduler_kv_cache_config=generate_scheduler_kv_cache_config,
    )
    patch = patches.EngineCorePatch()
    patch.detected_version = importlib.metadata.version("vllm")
    assert patch.patch_engine_init(hooks)
    # Manager-owned groups must compact before vLLM copies the worker config.
    scheduler = hooks.generate_scheduler_kv_cache_config(stages)
    for stage in stages:
        tensor = stage.kv_cache_tensors[0]
        assert tensor.block_stride % mla.state_content_size_bytes == 0
        geometry = adapter.cache_geometry(stage)
        assert stage._kvcached_dsa_pool_count == geometry.num_pools == 1
        assert adapter.cache_geometry(scheduler) == geometry

    single = planning.get_kv_cache_config_from_groups(engine_config, groups, 128)
    assert adapter.cache_geometry(single).num_pools > 1
    scheduler = hooks.generate_scheduler_kv_cache_config([single])
    assert single._kvcached_dsa_pool_count == 1
    assert adapter.cache_geometry(scheduler) == adapter.cache_geometry(single)
