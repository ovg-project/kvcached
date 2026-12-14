# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Prefix retention on SGLang caches with their own request-completion methods."""

import dataclasses
import sys
import types
from typing import Any

import pytest

import kvcached.integration.sglang.patches as sgl_patches
import kvcached.prefix_cache_retention as retention


@dataclasses.dataclass
class EvictParams:
    num_tokens: int = 0
    swa_num_tokens: int = 0
    mamba_num: int = 0


PATCHES = [
    ("UnifiedRadixCacheLimitPatch", "sglang.srt.mem_cache.unified_radix_cache", "UnifiedRadixCache"),
    ("SWARadixCacheLimitPatch", "sglang.srt.mem_cache.swa_radix_cache", "SWARadixCache"),
    ("MambaRadixCacheLimitPatch", "sglang.srt.mem_cache.mamba_radix_cache", "MambaRadixCache"),
]


@pytest.fixture(autouse=True)
def enable_kvcached(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "1")


@pytest.fixture(params=PATCHES, ids=[p[2] for p in PATCHES])
def target(request):
    return request.param


def _modules(monkeypatch, full_evictable, target, swa_evictable=0):
    base: Any = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")
    base.EvictParams = EvictParams
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.base_prefix_cache", base)

    class Cache:
        def __init__(self):
            self.finished = []
            self.evicted = []

        def cache_finished_req(self, req, is_insert=True, **kwargs):
            self.finished.append(req)

        def full_evictable_size(self):
            return full_evictable

        def swa_evictable_size(self):
            return swa_evictable

        def evict(self, params):
            self.evicted.append(params)

    _, module_name, class_name = target
    mod: Any = types.ModuleType(module_name)
    setattr(mod, class_name, Cache)
    return mod, Cache


def _apply(monkeypatch, mod, cap, target):
    monkeypatch.setattr(
        retention, "_policy", retention._PrefixCacheRetentionPolicy(cap))
    patch = getattr(sgl_patches, target[0])()
    monkeypatch.setattr(patch.version_manager, "detect_version", lambda _name: "0.5.20")
    assert patch.apply(mod)
    return patch


def test_finished_request_trims_the_cache_to_the_cap(monkeypatch, target):
    original_evict = sgl_patches.evict_prefix_cache
    requests = []

    def evict_prefix_cache(cache, params):
        requests.append((cache, params))
        return original_evict(cache, params)

    monkeypatch.setattr(sgl_patches, "evict_prefix_cache", evict_prefix_cache)
    mod, cache_cls = _modules(monkeypatch, 20000, target)
    _apply(monkeypatch, mod, 16000, target)

    cache = cache_cls()
    cache.cache_finished_req("req", kv_len_to_handle=8)

    assert cache.finished == ["req"]
    assert cache.evicted == [EvictParams(num_tokens=4000)]
    assert requests == [(cache, EvictParams(num_tokens=4000))]


@pytest.mark.parametrize("evictable", [0, 16000])
def test_cache_within_the_cap_is_left_alone(monkeypatch, target, evictable):
    mod, cache_cls = _modules(monkeypatch, evictable, target)
    _apply(monkeypatch, mod, 16000, target)

    cache = cache_cls()
    cache.cache_finished_req("req", kv_len_to_handle=8)
    assert cache.evicted == []


@pytest.mark.parametrize("limit,expected", [(0, 0), (3, 3), (-1, 8)])
def test_pure_swa_uses_inherited_policy_after_native_completion(monkeypatch, limit, expected):
    base = types.ModuleType("radix_cache")
    pure = types.ModuleType("pure_swa_radix_cache")

    class RadixCache:
        def reset(self):
            pass

        def cache_finished_req(self, req, *, kv_len_to_handle):
            pytest.fail("PureSWA owns request completion")

    class PureSWARadixCache(RadixCache):
        evictable_size_ = 0

        def cache_finished_req(self, req, *, kv_len_to_handle):
            self.evictable_size_ += kv_len_to_handle

        def full_evictable_size(self):
            return 0

        def evict(self, params):
            self.evictable_size_ -= params.num_tokens

    monkeypatch.setattr(base, "RadixCache", RadixCache, raising=False)
    monkeypatch.setattr(base, "EvictParams", EvictParams, raising=False)
    monkeypatch.setattr(pure, "PureSWARadixCache", PureSWARadixCache, raising=False)
    for patch_type, mod in ((sgl_patches.RadixCacheLimitPatch, base),
                            (sgl_patches.PureSWARadixCacheLimitPatch, pure)):
        patch = patch_type()
        monkeypatch.setattr(patch.version_manager, "detect_version", lambda _: "0.5.20")
        assert patch.apply(mod)
    once = PureSWARadixCache.cache_finished_req
    assert patch.apply(pure) and PureSWARadixCache.cache_finished_req is once
    monkeypatch.setattr(retention, "_policy", retention._PrefixCacheRetentionPolicy(limit))
    cache = PureSWARadixCache()
    cache.cache_finished_req("req", kv_len_to_handle=8)
    assert cache.evictable_size_ == expected
    retention._policy.set_limit(0)
    assert cache.evictable_size_ == 0


def test_unlimited_cap_installs_runtime_hook_but_does_not_evict(
        monkeypatch, target):
    mod, cache_cls = _modules(monkeypatch, 20000, target)
    original = cache_cls.cache_finished_req
    _apply(monkeypatch, mod, -1, target)
    assert cache_cls.cache_finished_req is not original

    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted == []

    retention._policy.set_limit(16000)
    assert cache.evicted == [EvictParams(num_tokens=4000)]


def test_patch_is_idempotent(monkeypatch, target):
    mod, cache_cls = _modules(monkeypatch, 20000, target)
    _apply(monkeypatch, mod, 16000, target)
    once = cache_cls.cache_finished_req
    _apply(monkeypatch, mod, 16000, target)
    assert cache_cls.cache_finished_req is once


@pytest.mark.parametrize("target", PATCHES[:2], ids=[p[2] for p in PATCHES[:2]])
@pytest.mark.parametrize("full_cap,swa_cap,full,swa,expected", [
    (-1, 4, 20000, 12, EvictParams(swa_num_tokens=8)),
    (4, -1, 12, 20000, EvictParams(num_tokens=8)),
    (4, 4, 12, 12, EvictParams(num_tokens=8, swa_num_tokens=8)),
    (0, 0, 12, 8, EvictParams(num_tokens=12, swa_num_tokens=8)),
    (-1, 0, 20000, 12, EvictParams(swa_num_tokens=12)),
    (4, 4, 4, 4, None),
    (4, 4, 0, 12, EvictParams(swa_num_tokens=8)),
    (4, 4, 12, 0, EvictParams(num_tokens=8)),
])
def test_component_limits_are_independent(
    monkeypatch, target, full_cap, swa_cap, full, swa, expected,
):
    mod, cache_cls = _modules(monkeypatch, full, target, swa)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", swa_cap)
    _apply(monkeypatch, mod, full_cap, target)
    cache = cache_cls()
    cache.cache_finished_req("req", kv_len_to_handle=8)
    assert cache.finished == ["req"]
    # One native call lets FULL eviction contribute to the SWA request instead
    # of issuing a second stale SWA request that can evict too much.
    assert cache.evicted == ([] if expected is None else [expected])


def test_disabled_kvcached_leaves_native_swa_prefixes_alone(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "0")
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 0)
    target = PATCHES[0]
    mod, cache_cls = _modules(monkeypatch, 12, target, 12)
    _apply(monkeypatch, mod, -1, target)
    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted == []


def test_swa_setting_leaves_mamba_on_its_runtime_full_limit(monkeypatch):
    target = PATCHES[2]
    mod, cache_cls = _modules(monkeypatch, 20000, target, 20000)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 0)
    _apply(monkeypatch, mod, -1, target)
    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted == []
    retention._policy.set_limit(16000)
    assert cache.evicted == [EvictParams(num_tokens=4000)]


def test_cap_reads_accounting_only_after_native_completion(monkeypatch):
    target = PATCHES[0]
    mod, cache_cls = _modules(monkeypatch, 0, target)
    native_finished = cache_cls.cache_finished_req

    def finished(self, *args, **kwargs):
        native_finished(self, *args, **kwargs)
        self.swa_evictable_size = lambda: 12

    cache_cls.cache_finished_req = finished
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 4)
    _apply(monkeypatch, mod, -1, target)
    cache = cache_cls()
    cache.cache_finished_req("req", is_insert=False, kv_len_to_handle=8)
    assert cache.evicted == [EvictParams(swa_num_tokens=8)]


def test_native_completion_failure_does_not_start_eviction(monkeypatch):
    target = PATCHES[0]
    mod, cache_cls = _modules(monkeypatch, 20, target, 20)

    def fail(*args, **kwargs):
        raise RuntimeError("native completion failed")

    cache_cls.cache_finished_req = fail
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 0)
    _apply(monkeypatch, mod, 0, target)
    cache = cache_cls()
    with pytest.raises(RuntimeError, match="native completion failed"):
        cache.cache_finished_req("req")
    assert cache.evicted == []


@pytest.mark.parametrize("missing", ["accounting", "parameters"])
def test_unsupported_swa_contract_rejected_before_wrapping(monkeypatch, missing):
    target = PATCHES[0]
    mod, cache_cls = _modules(monkeypatch, 20, target, 20)
    original = cache_cls.cache_finished_req
    if missing == "accounting":
        del cache_cls.swa_evictable_size
    else:
        @dataclasses.dataclass
        class FullOnlyParams:
            num_tokens: int = 0

        monkeypatch.setattr(sys.modules["sglang.srt.mem_cache.base_prefix_cache"],
                            "EvictParams", FullOnlyParams)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 4)
    with pytest.raises(ValueError, match="set it to -1"):
        _apply(monkeypatch, mod, 16, target)
    assert cache_cls.cache_finished_req is original
    # The suggested compatible setting actually retains the old FULL limit.
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", -1)
    _apply(monkeypatch, mod, 16, target)
    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted[0].num_tokens == 4
