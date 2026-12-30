# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Prefix retention on SGLang caches with their own request-completion methods."""

import __future__

import ast
import dataclasses
import inspect
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import kvcached.integration.sglang.patches as sgl_patches
import kvcached.prefix_cache_retention as retention
from kvcached.integration.patch_base import PatchManager
from kvcached.integration.sglang import hicache_retention
from kvcached.utils import KVCachedConfigError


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


@dataclasses.dataclass
class WindowEvictParams:
    """SGLang 1.x: one demand per named window sub-pool, no swa_num_tokens."""
    num_tokens: int = 0
    mamba_num: int = 0
    window_num_tokens: dict = dataclasses.field(default_factory=dict)


def _window_modules(monkeypatch, full_evictable, windows):
    mod, cache_cls = _modules(monkeypatch, full_evictable, PATCHES[0])
    base: Any = sys.modules["sglang.srt.mem_cache.base_prefix_cache"]
    base.EvictParams = WindowEvictParams
    del cache_cls.swa_evictable_size
    cache_cls.window_sub_pools = lambda self: tuple((name, 4) for name in windows)
    cache_cls.window_evictable_size = lambda self, name: windows[name]
    return mod, cache_cls


@pytest.mark.parametrize("full_cap,swa_cap,full,windows,expected", [
    (-1, 4, 20000, {"swa": 12}, WindowEvictParams(window_num_tokens={"swa": 8})),
    (4, 4, 12, {"swa": 12}, WindowEvictParams(num_tokens=8, window_num_tokens={"swa": 8})),
    (4, 4, 12, {"swa": 4}, WindowEvictParams(num_tokens=8)),
    (-1, 4, 0, {"a": 12, "b": 2}, WindowEvictParams(window_num_tokens={"a": 8})),
    (-1, 0, 0, {"a": 3, "b": 5}, WindowEvictParams(window_num_tokens={"a": 3, "b": 5})),
    (4, 4, 4, {"swa": 4}, None),
])
def test_window_limits_on_sglang_1x(monkeypatch, full_cap, swa_cap, full, windows, expected):
    mod, cache_cls = _window_modules(monkeypatch, full, windows)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", swa_cap)
    _apply(monkeypatch, mod, full_cap, PATCHES[0])
    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted == ([] if expected is None else [expected])


def test_window_limit_requires_window_accounting(monkeypatch):
    mod, cache_cls = _window_modules(monkeypatch, 0, {"swa": 12})
    del cache_cls.window_evictable_size
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 4)
    _apply(monkeypatch, mod, -1, PATCHES[0])
    with pytest.raises(KVCachedConfigError, match="set it to -1"):
        cache_cls()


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
@pytest.mark.parametrize("cap", [4, -1])
def test_unsupported_swa_contract_through_patch_manager(monkeypatch, missing, cap):
    target = PATCHES[0]
    mod, cache_cls = _modules(monkeypatch, 20, target, 20)
    if missing == "accounting":
        del cache_cls.swa_evictable_size
    else:
        @dataclasses.dataclass
        class FullOnlyParams:
            num_tokens: int = 0
            mamba_num: int = 0

        monkeypatch.setattr(sys.modules["sglang.srt.mem_cache.base_prefix_cache"],
                            "EvictParams", FullOnlyParams)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", cap)
    monkeypatch.setattr(retention, "_policy", retention._PrefixCacheRetentionPolicy(16))
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    manager = PatchManager("sglang")
    monkeypatch.setattr(manager.version_manager, "detect_version", lambda _name: "0.5.20")
    manager.register_patch(sgl_patches.UnifiedRadixCacheLimitPatch())
    assert manager.apply_all_patches() == {"unified_radix_cache_limit": True}
    if cap >= 0:
        with pytest.raises(KVCachedConfigError, match="set it to -1"):
            cache_cls()
        return
    # The suggested compatible setting actually retains the old FULL limit.
    cache = cache_cls()
    cache.cache_finished_req("req")
    assert cache.evicted[0].num_tokens == 4


def test_native_release_keeps_swa_limit_for_parallel_hicache(monkeypatch):
    mod, cache_cls = _modules(monkeypatch, 20, PATCHES[0])
    setattr(cache_cls, "on_release", lambda cache, req: None)
    monkeypatch.setattr(sgl_patches, "MAX_CACHED_SWA_TOKENS", 0)
    _apply(monkeypatch, mod, 12, PATCHES[0])
    cache = cache_cls()
    cache.tp_world_size = 2
    cache.supports_swa = lambda: True
    world = types.SimpleNamespace(world_size=2, cpu_group=None)
    scheduler = types.SimpleNamespace(enable_hierarchical_cache=True, world_group=world, tree_cache=cache)
    monkeypatch.setattr("torch.distributed.all_reduce", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="KVCACHED_MAX_CACHED_SWA_TOKENS=-1"):
        hicache_retention._validate_parallel_swa_limit(scheduler)


@pytest.mark.parametrize("keyword", ["inserted", "checkpointed"])
def test_native_release_trims_after_unpin(monkeypatch, keyword):
    mod, cache_cls = _modules(monkeypatch, 20, PATCHES[0])
    delattr(cache_cls, "cache_finished_req")

    def on_release(cache, req, **kwargs):
        assert kwargs == {keyword: True}
        cache.finished.append(req)
        assert not cache.evicted
        return req

    setattr(cache_cls, "on_release", on_release)
    _apply(monkeypatch, mod, 12, PATCHES[0])
    _apply(monkeypatch, mod, 12, PATCHES[0])
    cache = cache_cls()
    assert cache.on_release("r", **{keyword: True}) == "r"
    assert cache.finished == ["r"] and cache.evicted == [EvictParams(num_tokens=8)]


@pytest.mark.parametrize("attachment", ["cache_controller", "_storage_attachment", "linker"])
def test_host_tier_and_external_caches_keep_control_of_eviction(monkeypatch, attachment):
    mod, native = _modules(monkeypatch, 20, PATCHES[0])
    setattr(native, "on_release", lambda cache, req: None)
    _apply(monkeypatch, mod, -1, PATCHES[0])

    external = type("External", (native,), {"on_release": lambda cache, req: cache.finished.append(req)})()
    delegating = type("Delegating", (native,), {"on_release": lambda cache, req: native.on_release(cache, req)})()
    host_tier = native()
    setattr(host_tier, attachment, object())
    retention._policy.set_limit(12)
    host_tier.on_release("host")
    external.on_release("external")
    delegating.on_release("delegating")
    retention._policy.set_limit(0)
    assert external.finished == ["external"] and external.evicted == []
    assert delegating.evicted == [] and host_tier.evicted == []


def test_pure_swa_inherits_native_release_and_live_cap(monkeypatch):
    module_name = "sglang.srt.mem_cache.pure_swa_radix_cache"
    base_target = ("RadixCacheLimitPatch", "sglang.srt.mem_cache.radix_cache", "RadixCache")
    mod, native = _modules(monkeypatch, 0, base_target)
    mod.EvictParams = EvictParams
    setattr(native, "reset", lambda self: None)
    setattr(native, "on_release", lambda self, req: self.finished.append(req))
    pure_module = types.ModuleType(module_name)
    pure_cls = type("PureSWARadixCache", (native,), {"evictable_size_": 8})
    setattr(pure_module, "PureSWARadixCache", pure_cls)
    monkeypatch.setitem(sys.modules, module_name, pure_module)
    _apply(monkeypatch, mod, 3, base_target)

    cache = pure_cls()
    cache.on_release("req")
    assert cache.finished == ["req"] and cache.evicted == [EvictParams(num_tokens=5)]
    cache.evictable_size_ = 3
    retention._policy.set_limit(0)
    assert cache.evicted[-1] == EvictParams(num_tokens=3)


@pytest.mark.parametrize("close", ["release_session", "release_radix_session"])
def test_native_session_close_trims_after_unlock_and_preserves_result(monkeypatch, close):
    mod, native = _modules(monkeypatch, 0, PATCHES[0])
    setattr(native, "on_release", lambda cache, req: None)

    def release_session(cache, session_id):
        cache.full_evictable_size = lambda: 20
        return session_id

    setattr(native, close, release_session)
    _apply(monkeypatch, mod, 12, PATCHES[0])
    cache = native()
    retention._policy.set_limit(12)
    assert cache.evicted == []
    assert getattr(cache, close)("s") == "s"
    assert cache.evicted == [EvictParams(num_tokens=8)]


@pytest.mark.parametrize("streaming", [False, True])
def test_native_release_kv_cache_trims_the_newly_unlocked_prefix(monkeypatch, streaming):
    release_root = os.getenv("SGLANG_RELEASE_SOURCE")
    root = Path(release_root or os.getenv("SGLANG_SOURCE") or "engine_integration/sglang")
    path = root / "python/sglang/srt/mem_cache/common.py"
    if not release_root and not path.is_file():
        pytest.skip("native SGLang release source unavailable")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    release_def = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "release_kv_cache")
    if not release_root and any(isinstance(node, ast.Attribute) and node.attr == "cache_finished_req"
                                for node in ast.walk(release_def)):
        pytest.skip("legacy release uses cache_finished_req")
    # Run SGLang's real release orchestration on CPU, with only the storage calls stubbed.
    tree.body = [release_def]
    storage = Mock()
    ns: dict[str, Any] = dict(HybridReqToTokenPool=type("Hybrid", (), {}), kv_storage_of=lambda *args: storage,
                              _release_overallocated_kv_indices=Mock())
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), ns)
    release = ns["release_kv_cache"]

    mod, cache_cls = _modules(monkeypatch, 0, PATCHES[0])
    setattr(cache_cls, "on_release", lambda cache, req, **kwargs: cache.finished.append(req))
    setattr(cache_cls, "release_session", lambda cache, session_id: cache.unlock(session_id))
    _apply(monkeypatch, mod, 12, PATCHES[0])
    cache = cache_cls()
    unlock = Mock()
    cache.full_evictable_size = lambda: 20 if unlock.called else 0
    cache.unpin = cache.unlock = unlock
    def claim_kv_row(req):
        if streaming:
            req.kv.holds_kv = False
        return streaming

    cache.claim_kv_row = claim_kv_row
    cache.insert_req = cache.checkpoint = cache.free_kv_row = Mock()
    cache.req_to_token_pool = cache.token_to_kv_pool_allocator = Mock()
    req = Mock(skip_radix_cache_insert=False, kv_rotation_base=None)
    req.kv.holds_kv, req.kv.is_kv_released = True, False
    req.owned_kv_len.return_value = 20
    flag = "checkpoint" if "checkpoint" in inspect.signature(release).parameters else "is_insert"
    release(req, cache, **{flag: True})
    if streaming:
        unlock.assert_not_called()
        assert cache.finished == [] and cache.evicted == []
        cache.release_session("s")
    else:
        assert cache.finished == [req]
    unlock.assert_called_once()
    assert cache.evicted == [EvictParams(num_tokens=8)]
