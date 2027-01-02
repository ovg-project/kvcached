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
    ("0.36.0rc1", False),
    ("0.36.0", True),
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
        assert pool_cls._evict_prefix is NativeBlockPoolMixin._evict_prefix
        assert pool_cls.free_blocks is NativeBlockPoolMixin.free_blocks


def test_native_pool_rejects_unpinned_blocks():
    # vLLM 0.30 HiSparse unpins blocks and waits for reuse callbacks that the
    # elastic pool never fires; HiSparse itself is rejected at startup.
    with pytest.raises(NotImplementedError, match="unpinned"):
        NativeBlockPoolMixin.unpin_blocks(NativeBlockPoolMixin.__new__(NativeBlockPoolMixin), [])


@pytest.mark.parametrize("version", [None, "0.25.0", "0.29.0", "0.36.1"])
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


@pytest.mark.parametrize("legacy", [True, False])
def test_native_block_plan_checks_all_groups(monkeypatch, legacy):
    from kvcached.integration.vllm.model_runner_v2 import native_block_plan

    full, window, state = (type(name, (), {}) for name in ("Full", "Window", "State"))
    dflash = type("DFlash", (window,), {})
    attention = type("AttentionSpec", (), {"block_size": 16})
    dense = type("FullAttentionSpec", (attention,), {"sliding_window": None, "attention_chunk_size": None})
    swa = type("SlidingWindowSpec", (attention,), {})
    mamba = type("MambaSpec", (), {"block_size": 32})
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", SimpleNamespace(
        AttentionSpec=attention, FullAttentionSpec=dense, SlidingWindowSpec=swa,
        MambaSpec=mamba, UniformTypeKVCacheSpecs=dict))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.single_type_kv_cache_manager", SimpleNamespace(
        FullAttentionManager=full, SlidingWindowManager=window, MambaManager=state,
        DFlashSlidingWindowManager=dflash))

    def group(manager, spec):
        if legacy:
            return SimpleNamespace(kv_cache_spec=spec())
        # PP projection can leave a group with no local layers.
        return SimpleNamespace(manager_config=object(), manager_cls=manager, block_size=spec.block_size,
                               distinct_specs=(spec(),), kv_cache_specs={})

    a = group(full, dense if legacy else attention)
    b = group(window, swa if legacy else attention)
    c = group(state, mamba)
    assert native_block_plan([a]) == ((full, 16),)
    # Resident DSA can use the full-attention manager but requires the
    # elastic pool's own release path for MLA and the index cache.
    assert not native_block_plan([group(full, type("MLA", (dense if legacy else attention,), {}))])
    assert native_block_plan([a, b]) == ((full, 16), (window, 16))
    assert native_block_plan([c, a]) == ((state, 32), (full, 16))
    assert not native_block_plan([c])
    assert not native_block_plan([a, group(window, type("MLA", (swa if legacy else attention,), {}))])
    c.host_resident = True
    assert not native_block_plan([a, c])
    if legacy:
        a.kv_cache_spec.sliding_window = 128
        assert not native_block_plan([a])
    else:
        assert native_block_plan([a, group(dflash, attention)]) == ((full, 16), (dflash, 16))
        b.manager_cls = type("Ring", (window,), {})
        assert not native_block_plan([a, b])
        a.distinct_specs += (type("MLA", (attention,), {})(),)
        assert not native_block_plan([a])
