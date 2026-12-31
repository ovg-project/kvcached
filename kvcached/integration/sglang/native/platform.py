# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""SGLang platform plugin for kvcached on SGLang 1.x.

SGLang builds its paged allocator through ``current_platform``'s
``get_paged_allocator_cls()``. This plugin returns the CUDA or ROCm platform
SGLang would pick anyway, extended to serve that hook, so SGLang keeps its own
page allocator and kvcached only backs the pages it hands out.

The platform keeps its in-tree enum, so ``is_out_of_tree()`` stays false.
SGLang activates one platform plugin per process: with another plugin
installed, set ``SGLANG_PLATFORM`` to choose. If the chosen platform returns
its own paged allocator, kvcached refuses to configure its pools.
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Any, Optional

from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform

from kvcached.integration.patch_base import enable_kvcached
from kvcached.integration.sglang import SGLANG_1X_RANGE
from kvcached.integration.version_utils import VersionManager, VersionRange

NATIVE_ALLOCATOR_RANGE = SGLANG_1X_RANGE


def activate() -> Optional[str]:
    """Entry point for ``sglang.srt.platforms``; None leaves SGLang's default."""
    if os.getenv("KVCACHED_AUTOPATCH", "false").lower() not in ("true", "1"):
        return None
    if not enable_kvcached():
        return None
    version = VersionManager.get_instance().detect_version("sglang")
    if version is None or not VersionRange(NATIVE_ALLOCATOR_RANGE).contains(version):
        return None
    platform = _default_gpu_platform()
    return None if platform is None else f"{__name__}.{platform}"


def _default_gpu_platform() -> Optional[str]:
    """The kvcached platform for SGLang's own fallback, if it is CUDA or ROCm.

    Follows the order SGLang checks when no plugin activates: its CPU engine
    and SAIL come before CUDA, and ROCm is a CUDA-available torch with HIP.
    """
    from sglang.srt.platforms import _is_cpu_available

    if _is_cpu_available():
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    from sglang.srt.platforms.sail import is_sail_available

    if is_sail_available():
        return None
    if torch.version.hip is not None:
        return "KVCachedRocmPlatform"
    return "KVCachedCudaPlatform"


@functools.lru_cache(maxsize=None)
def native_paged_allocator_cls() -> type:
    import sglang.srt.mem_cache.allocator as allocator_mod
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    from kvcached.integration.sglang.native.allocator import (
        NativeBackedPagedAllocatorMixin,
        build_native_paged_allocator_cls,
        native_backing_eligible,
    )
    from kvcached.integration.sglang.rank_groups import pipeline_stages

    pipeline = pipeline_stages() > 1

    def fallback() -> type:
        # ElasticAllocatorPatch rebinds the package name to the elastic
        # allocator, which still serves every pool this slice does not cover.
        return allocator_mod.PagedTokenToKVPoolAllocator  # type: ignore[no-any-return]

    def eligible(size: int, kvcache: Any) -> bool:
        import sglang.srt.mem_cache.memory_pool as memory_pool_mod

        from kvcached.integration.sglang.scheduler.pipeline import pipeline_capacity_blocker

        attention_pools = tuple(
            cls for cls in (getattr(memory_pool_mod, "ElasticMHATokenToKVPool", None),
                            getattr(memory_pool_mod, "ElasticMLATokenToKVPool", None))
            if cls is not None)
        blocker = None
        if pipeline:
            blocker = pipeline_capacity_blocker()
            if blocker is None and getattr(kvcache, "_kvcached_qsa_index", None) is not None:
                blocker = "QSA reserves decode pages across stages in the elastic allocator"
        return native_backing_eligible(
            size, kvcache, attention_pools,
            getattr(memory_pool_mod, "ElasticHybridLinearKVPool", None),
            pipeline_blocker=blocker)

    mixin: type = NativeBackedPagedAllocatorMixin
    if pipeline:
        from kvcached.integration.sglang.native.allocator import PipelineNativeAllocatorMixin

        mixin = PipelineNativeAllocatorMixin
    return build_native_paged_allocator_cls(PagedTokenToKVPoolAllocator, fallback, eligible, mixin)


class _NativePagedAllocatorHook:
    def get_paged_allocator_cls(self) -> Optional[type]:
        return native_paged_allocator_cls()


def serves_native_allocator() -> bool:
    """Whether SGLang resolved kvcached's platform in this process.

    The same on every rank of a launch: it depends only on the environment
    and the SGLang version, not on the pools a rank builds. Reads the
    resolved platform without resolving it; SGLang has resolved it by the
    time it builds a KV allocator.
    """
    platforms = sys.modules.get("sglang.srt.platforms")
    return isinstance(getattr(platforms, "_current_platform", None), _NativePagedAllocatorHook)


def _swa_native_allocator_cls(module: Any) -> type:
    """kvcached's native allocator for the sub-pools of SGLang's SWA allocator.

    Covers an elastic MHA or MLA full or SWA sub-pool on one GPU or under
    TP. Every other pool goes to ``module``'s own paged allocator name,
    which kvcached's elastic and DSV4 patches install, unchanged: DSV4 pools
    never reach the native allocator, and a pipeline keeps the elastic one,
    since its capacity covers one token pool, not the pair.
    """
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    from kvcached.integration.sglang.native.allocator import (
        build_native_paged_allocator_cls,
        swa_sub_pool_eligible,
    )

    def fallback() -> type:
        return module.PagedTokenToKVPoolAllocator  # type: ignore[no-any-return]

    def eligible(size: int, kvcache: Any) -> bool:
        import sglang.srt.mem_cache.memory_pool as memory_pool_mod

        from kvcached.integration.sglang.rank_groups import pipeline_stages

        attention_pools = tuple(
            cls for cls in (getattr(memory_pool_mod, "ElasticMHATokenToKVPool", None),
                            getattr(memory_pool_mod, "ElasticMLATokenToKVPool", None))
            if cls is not None)
        return swa_sub_pool_eligible(size, kvcache, attention_pools, pipeline_stages() > 1)

    return build_native_paged_allocator_cls(PagedTokenToKVPoolAllocator, fallback, eligible)


class _SWASubAllocatorPlatform:
    """The active platform, with a hook that serves SWA sub-allocators."""

    def __init__(self, platform: Any, allocator_cls: type) -> None:
        self._platform = platform
        self._allocator_cls = allocator_cls

    def get_paged_allocator_cls(self) -> type:
        return self._allocator_cls

    def __getattr__(self, name: str) -> Any:
        return getattr(self._platform, name)


def _wrap_swa_decode_gate(module: Any) -> None:
    """Supply both native sub-allocators in the SWA allocator's decode gate.

    The SWA allocator inherits SGLang's gate and never calls its children's.
    Wraps whatever kvcached's other patches installed, outermost, and calls
    it unchanged when no child is native.
    """
    composite = getattr(module, "SWATokenToKVPoolAllocator", None)
    if composite is None:
        return
    inner = composite.check_decode_capacity
    if getattr(inner, "_kvcached_native_swa_gate", False):
        return
    # SGLang's own gate, beneath kvcached's wrappers of the composite.
    native_gate = module.BaseTokenToKVPoolAllocator.check_decode_capacity

    @functools.wraps(inner)
    def check_decode_capacity(self: Any, *args: Any, **kwargs: Any) -> bool:
        from kvcached.integration.sglang.native import allocator as native_allocator

        children = native_allocator.swa_native_children(self)
        if not children:
            return inner(self, *args, **kwargs)  # type: ignore[no-any-return]
        return native_allocator.check_swa_decode_capacity(
            self, children, native_gate, *args, **kwargs)

    check_decode_capacity._kvcached_native_swa_gate = True  # type: ignore[attr-defined]
    composite.check_decode_capacity = check_decode_capacity


def hide_paged_allocator_hook(module: Any) -> bool:
    """Narrow the hook on ``module``'s ``current_platform``, if it serves it.

    SGLang's SWA allocator builds both sub-allocators from the hook. The
    standalone hook would bypass the dispatch kvcached installs on that
    module, so this one serves only the sub-pools kvcached covers and hands
    every other one to that dispatch. It also wraps the SWA allocator's
    decode gate, which must supply both sides.
    """
    platform = getattr(module, "current_platform", None)
    if not isinstance(platform, _NativePagedAllocatorHook):
        return False
    module.current_platform = _SWASubAllocatorPlatform(platform, _swa_native_allocator_cls(module))
    _wrap_swa_decode_gate(module)
    return True


class KVCachedCudaPlatform(_NativePagedAllocatorHook, CudaSRTPlatform):  # type: ignore[misc]
    """CUDA, with SGLang's paged allocator backed by kvcached."""


class KVCachedRocmPlatform(_NativePagedAllocatorHook, RocmSRTPlatform):  # type: ignore[misc]
    """ROCm, with SGLang's paged allocator backed by kvcached."""
