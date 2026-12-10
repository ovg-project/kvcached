# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
if not hasattr(pytest.importorskip("vllm.v1.kv_cache_interface"), "KVCacheGroup"):
    pytest.skip("requires manager-owned vLLM cache groups", allow_module_level=True)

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


def test_private_ring_on_another_stage_keeps_its_policy(monkeypatch):
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16)
    owner = FullAttentionManager.layer_config(spec)
    ring = CircularBufferManager.layer_config(spec)
    groups = [KVCacheGroup.from_layers({"a": owner}), KVCacheGroup.from_layers({"ring": ring})]
    local = planning._project_kv_cache_groups_to_worker(groups, {"a": owner})
    assert not local[1].layer_names
    assert _count_prefix_cacheable_groups(local) == 1
    config = planning.get_kv_cache_config_from_groups(_engine(KVCacheLayout.BLNHC), local, 4096)
    assert adapter.cache_geometry(config).has_qsa_ring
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
        local = planning._project_kv_cache_groups_to_worker(groups, dict.fromkeys(names))
        config = planning.get_kv_cache_config_from_groups(engine, local, 32)
        geometry = adapter.cache_geometry(config)
        assert geometry.has_qsa_ring and _count_prefix_cacheable_groups(local) == 1
        assert geometry.page_bytes == stride and geometry.num_pools == 1
        page = geometry.physical_page_size
        valid_ids = [i for i in range(config.num_blocks)
                     if i * stride // page == ((i + 1) * stride - 1) // page < config.num_blocks * stride // page]
        assert geometry.usable_blocks(config.num_blocks) == len(valid_ids) < config.num_blocks
        views = adapter.allocate_kv_cache(config, torch.device("cpu"), layout, native_allocate=allocate_kv_cache)
        assert set(views) == set(names)
        for tensor in config.kv_cache_tensors:
            for index, name in enumerate(tensor.layers):
                for block in (valid_ids[1], valid_ids[-1]):
                    row = views[name][block].view(torch.uint8)
                    row[(0,) * row.ndim] = 73
                    offset = block * stride + tensor.offset + index * tensor.layer_stride
                    assert buffers[-1][offset].item() == 73
        configs.append(config)
    adapter.validate_stage_mappings(configs)
    assert len(buffers) == 2


def test_native_qsa_admission_counts_ring_and_reserved_block(monkeypatch):
    from vllm.v1.core import kv_cache_utils

    from kvcached.integration.vllm import patches

    layout = KVCacheLayout.BLNHC
    engine = _engine(layout)
    engine.cache_config.enable_extensible_kv_cache = False
    engine.cache_config.resolved_gpu_memory_utilization = 1.0
    engine.model_config = SimpleNamespace(original_max_model_len=4096, max_model_len=4096)
    engine.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
    engine.device_config = SimpleNamespace(device_type="cpu")
    engine.max_in_flight_tokens = 512
    stride = 1_073_152
    main = AttentionSpec(block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16,
                         page_size_padded=stride)
    ring = replace(main, block_size=4, page_size_padded=None)
    groups = [KVCacheGroup.from_layers({"attn": FullAttentionManager.layer_config(main)}),
              KVCacheGroup.from_layers({"ring": CircularBufferManager.layer_config(ring)})]
    config = planning.get_kv_cache_config_from_groups(engine, groups, 32)
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "PAGE_SIZE", 2 << 20)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    geometry = adapter.cache_geometry(config)
    # One null block and one private ring leave the rest for this request's tokens.
    max_len = (geometry.usable_blocks(config.num_blocks) - 2) * main.block_size
    engine.model_config.max_model_len = max_len + 1
    with pytest.raises(ValueError, match="max seq len"):
        adapter.validate_qsa_cache_plan(engine, [config])
    engine.model_config.original_max_model_len = -1
    adapter.validate_qsa_cache_plan(engine, [config])
    assert engine.model_config.max_model_len == max_len
    assert config.num_blocks == 32

    hooks = SimpleNamespace(EngineCore=type("EngineCore", (), {}), get_kv_cache_configs=lambda *_: [config],
                            generate_scheduler_kv_cache_config=kv_cache_utils.generate_scheduler_kv_cache_config,
                            update_kv_cache_capacity=kv_cache_utils.update_kv_cache_capacity)
    patch = patches.EngineCorePatch()
    patch.detected_version = "0.35.0rc0"
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    assert patch.patch_engine_init(hooks)
    scheduler = hooks.generate_scheduler_kv_cache_config(hooks.get_kv_cache_configs(engine))
    hooks.update_kv_cache_capacity(engine, scheduler)
    assert scheduler.num_blocks == 32
    expected = replace(scheduler, num_blocks=geometry.usable_blocks(32) - 1)
    assert engine.cache_config.kv_cache_size_tokens == kv_cache_utils.get_kv_cache_capacity(engine, expected)[0]


def test_manager_owned_ring_is_private_and_released_with_its_request():
    from vllm.v1.core.block_pool import BlockPool

    ring = CircularBufferManager.layer_config(AttentionSpec(
        block_size=4, num_kv_heads=1, head_size=64, dtype=torch.bfloat16))
    group = KVCacheGroup.from_layers({"ring": ring})
    pool = BlockPool(3, enable_caching=True, hash_block_size=16)
    manager = CircularBufferManager(group, pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=16)
    first, = manager.allocate_new_blocks("first", 16, 16)
    second, = manager.allocate_new_blocks("second", 16, 16)
    assert first.block_id != second.block_id and pool.get_num_free_blocks() == 0
    assert manager.allocate_new_blocks("first", 128, 128) == []
    manager.cache_blocks(SimpleNamespace(), 128, replay_boundaries=[])
    assert first.block_hash is None and second.block_hash is None
    manager.free("first")
    recycled, = manager.allocate_new_blocks("third", 16, 16)
    assert recycled.block_id == first.block_id and second.ref_cnt == 1
