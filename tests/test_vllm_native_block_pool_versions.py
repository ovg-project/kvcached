# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Version routing for native prefix metadata without a vLLM installation."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from kvcached.integration.vllm.native_block_pool import NativeBlockPoolMixin
from kvcached.integration.vllm.patches import ElasticBlockPoolPatch


@pytest.mark.parametrize(("version", "use_native"), [
    ("0.24.0", False),
    ("0.25.0", False),
    ("0.26.0", True),
    ("0.26.0+cu130", True),
    ("0.27.0", True),
    ("0.28.0", True),
    ("0.29.0", True),
    ("0.30.0", True),
    ("0.31.0", True),
    ("0.32.0", True),
    ("0.33.0", True),
    ("0.34.0", True),
    ("0.35.0rc0", True),
    ("0.35.0", True),
    ("0.36.0.dev0", False),
])
def test_native_metadata_is_selected_from_026(version, use_native):
    target = ModuleType("_versioned_elastic_pool")
    setattr(target, "BlockPool", type("BlockPool", (), {}))
    setattr(target, "KVCacheBlock", type("KVCacheBlock", (), {}))
    patch = ElasticBlockPoolPatch()
    patch.detected_version = version
    assert patch.inject_elastic_block_pool(target)
    pool_cls = target.ElasticBlockPool
    assert issubclass(pool_cls, NativeBlockPoolMixin) is use_native
    if use_native:
        # Select native lookup, eviction cleanup, and pending-copy retention
        # together; selecting only the lookup path would leave stale owners.
        assert pool_cls.get_cached_block is NativeBlockPoolMixin.get_cached_block
        assert pool_cls._remove_cached_block is NativeBlockPoolMixin._remove_cached_block
        assert pool_cls.free_blocks is NativeBlockPoolMixin.free_blocks


def test_native_pool_rejects_unpinned_blocks():
    # vLLM 0.30 HiSparse unpins blocks and waits for reuse callbacks that the
    # elastic pool never fires; HiSparse itself is rejected at startup.
    with pytest.raises(NotImplementedError, match="unpinned"):
        NativeBlockPoolMixin.unpin_blocks(NativeBlockPoolMixin.__new__(NativeBlockPoolMixin), [])


@pytest.mark.parametrize("version", [None, "0.25.0", "0.29.0", "0.36.0"])
def test_events_reject_unvalidated_versions_before_pool_allocation(version):
    from kvcached.utils import KVCachedConfigError

    target = ModuleType("_unsupported_event_pool")
    setattr(target, "BlockPool", type("BlockPool", (), {}))
    setattr(target, "KVCacheBlock", type("KVCacheBlock", (), {}))
    patch = ElasticBlockPoolPatch()
    patch.detected_version = version
    assert patch.inject_elastic_block_pool(target)
    with pytest.raises(KVCachedConfigError, match="vLLM 0.30"):
        target.ElasticBlockPool(8, 16, 32, 1, True, enable_kv_cache_events=True)


@pytest.mark.parametrize(("version", "enabled"), [
    ("0.31.0", False), ("0.33.0", False), ("0.34.0rc1", False),
    ("0.34.0", True), ("0.35.0+cu130", True), ("0.36.0.dev0", False),
])
def test_mha_native_lifetime_range(version, enabled):
    from kvcached.integration.vllm.patches import VLLM_NATIVE_LIFETIME_RANGE, VersionRange

    assert VersionRange(VLLM_NATIVE_LIFETIME_RANGE).contains(version) is enabled


def test_mha_group_excludes_specialized_managers_and_storage(monkeypatch):
    from kvcached.integration.vllm.model_runner_v2 import is_full_attention_group

    manager = type("FullAttentionManager", (), {})
    spec = type("AttentionSpec", (), {})
    full = type("FullAttentionSpec", (spec,), {"sliding_window": None, "attention_chunk_size": None})
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", SimpleNamespace(
        AttentionSpec=spec, FullAttentionSpec=full, UniformTypeKVCacheSpecs=dict))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.single_type_kv_cache_manager",
                        SimpleNamespace(FullAttentionManager=manager))

    legacy = SimpleNamespace(kv_cache_spec=full())
    assert is_full_attention_group(legacy)
    legacy.kv_cache_spec.sliding_window = 128
    assert not is_full_attention_group(legacy)

    group = SimpleNamespace(manager_config=object(), manager_cls=manager, host_resident=False,
                            distinct_specs=(spec(),))
    assert is_full_attention_group(group)
    group.manager_cls = type("Ring", (manager,), {})
    assert not is_full_attention_group(group)
    group.manager_cls = manager
    group.distinct_specs = (spec(), type("MLA", (spec,), {})())
    assert not is_full_attention_group(group)
