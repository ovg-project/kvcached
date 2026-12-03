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


@pytest.fixture(params=PATCHES, ids=[p[2] for p in PATCHES])
def target(request):
    return request.param


def _modules(monkeypatch, full_evictable, target):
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
