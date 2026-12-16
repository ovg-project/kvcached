# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""SGLang platform plugin for kvcached on SGLang 1.0.0.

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
from typing import Any, Optional

from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform

from kvcached.integration.patch_base import enable_kvcached
from kvcached.integration.version_utils import VersionManager, VersionRange

NATIVE_ALLOCATOR_RANGE = "stable,>=1.0.0,<1.0.1"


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
    if os.getenv("SGLANG_USE_CPU_ENGINE", "0") == "1":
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

    from kvcached.integration.sglang.native_allocator import (
        build_native_paged_allocator_cls,
        native_backing_eligible,
    )
    from kvcached.integration.sglang.patches import _resolve_sglang_parallel_context
    from kvcached.integration.sglang.rank_groups import pipeline_stages

    def fallback() -> type:
        # ElasticAllocatorPatch rebinds the package name to the elastic
        # allocator, which still serves every pool this slice does not cover.
        return allocator_mod.PagedTokenToKVPoolAllocator  # type: ignore[no-any-return]

    def eligible(size: int, kvcache: Any) -> bool:
        import sglang.srt.mem_cache.memory_pool as memory_pool_mod

        _, tp_size, _ = _resolve_sglang_parallel_context()
        return native_backing_eligible(
            size, kvcache, getattr(memory_pool_mod, "ElasticMHATokenToKVPool", None),
            tp_size * pipeline_stages())

    return build_native_paged_allocator_cls(PagedTokenToKVPoolAllocator, fallback, eligible)


class _NativePagedAllocatorHook:
    def get_paged_allocator_cls(self) -> Optional[type]:
        return native_paged_allocator_cls()


class KVCachedCudaPlatform(_NativePagedAllocatorHook, CudaSRTPlatform):  # type: ignore[misc]
    """CUDA, with SGLang's paged allocator backed by kvcached."""


class KVCachedRocmPlatform(_NativePagedAllocatorHook, RocmSRTPlatform):  # type: ignore[misc]
    """ROCm, with SGLang's paged allocator backed by kvcached."""
