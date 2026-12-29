# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Resident DSA pools on SGLang 1.x: an MLA manager with an index-K companion.

The MLA cache is an ordinary kvcached manager with one block per native
SGLang page, so SGLang's own paged allocator takes its page IDs from it
like from an elastic MHA or MLA pool. The index-K cache of the layers that
own one is a companion bound to that manager: an ID is backed in both
caches or in neither. Older SGLang keeps ``DSAPagedTokenToKVPoolAllocator``.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable

from kvcached.integration.sglang.dsv4_backing import SWABacking
from kvcached.integration.sglang.native.companion import LeaseCompanion
from kvcached.utils import KVCachedConfigError


def native_dsa_enabled() -> bool:
    """Whether this SGLang builds resident DSA pools for native page allocation."""
    from kvcached.integration.sglang import SGLANG_1X_RANGE
    from kvcached.integration.version_utils import VersionManager, VersionRange

    version = VersionManager.get_instance().detect_version("sglang")
    return version is not None and VersionRange(SGLANG_1X_RANGE).contains(version)


def reject_tp_topk_broadcast(tp_size: int) -> None:
    """Refuse SGLANG_DSA_TOPK_BROADCAST under TP.

    The broadcast hands rank 0's physical KV indices to every rank, but each
    rank's manager picks its own page IDs, so the placements can differ.
    """
    from sglang.srt.environ import envs

    if tp_size > 1 and envs.SGLANG_DSA_TOPK_BROADCAST.get():
        raise KVCachedConfigError(
            "kvcached does not support SGLANG_DSA_TOPK_BROADCAST with TP: "
            "each rank allocates its own DSA page IDs")


class DSAIndexCompanion(LeaseCompanion):
    """The index-K cache, addressed by the MLA manager's page IDs."""

    def __init__(self, full_manager: Any, leases: SWABacking, raw_pages: list[Any]) -> None:
        self._init_companion(full_manager)
        self.leases = leases
        self.pages_per_layer = leases.native_pages
        # One (physical pages, bytes) view per layer that owns an index.
        self.raw_pages = raw_pages

    @property
    def device(self) -> Any:
        return self.raw_pages[0].device

    def _pages(self, ids: Iterable[int]) -> set[int]:
        ids = set(ids)
        if any(i <= 0 or i >= self.pages_per_layer for i in ids):
            raise KVCachedConfigError("MLA page ID exceeds the DSA index-K cache")
        return ids

    def _zero(self, pages: set[int]) -> None:
        import torch

        if not pages:
            return
        # A newly mapped page may hold another tenant's bytes; the indexer
        # reads whole pages.
        indices = torch.tensor(sorted(pages), device=self.device)
        stream = torch.cuda.current_stream(self.device)
        if self.forward_stream is None:
            for raw in self.raw_pages:
                raw.index_fill_(0, indices, 0)
            stream.synchronize()
        else:
            self.forward_stream.wait_stream(stream)
            with torch.cuda.stream(self.forward_stream):
                for raw in self.raw_pages:
                    raw.index_fill_(0, indices, 0)
            indices.record_stream(self.forward_stream)


def create_dsa_mla_manager(pool: Any, group_id: int) -> tuple[list[Any], Any]:
    """Native-shaped MLA views and the manager that picks their page IDs.

    Preallocation starts once the pool is built, after the index-K
    companion is bound.
    """
    import torch

    from kvcached.integration.sglang import interfaces
    from kvcached.kv_geometry import backing_blocks_for_capacity

    size, page_size, cache_dim = pool.size, pool.page_size, pool.kv_cache_dim
    if page_size <= 0 or size <= 0 or size % page_size:
        raise ValueError("DSA token capacity must be a positive multiple of its page size")
    native_pages = size // page_size + 1  # Native page zero is padding.
    item_bytes = cache_dim * pool.store_dtype.itemsize
    block_bytes = page_size * item_bytes
    buffers, _ = interfaces.alloc_per_layer_page_buffers(
        num_pages=native_pages, bytes_per_page=block_bytes, num_layers=pool.layer_num,
        device=pool.device, group_id=group_id, allow_subpage=True)
    # Back the last native page even when it shares a physical page with
    # blocks past the cache; the ID bound keeps those out.
    physical = interfaces.get_page_size_for_block(block_bytes, interfaces.PAGE_SIZE)
    manager = interfaces.get_kv_cache_manager(
        backing_blocks_for_capacity(native_pages, block_bytes, physical), page_size, item_bytes,
        pool.layer_num, reserve_null_block=True, num_kv_buffers=1, group_id=group_id,
        pool_name="dsa_mla", per_layer=True, defer_initial_preallocation=True,
        logical_num_blocks=native_pages, max_block_id=native_pages)
    try:
        views = [buf.view(pool.store_dtype).view(size + page_size, 1, cache_dim) for buf in buffers]
        manager.wait_ready()
        for view in views:
            view[:page_size].zero_()
        torch.cuda.current_stream(views[0].device).synchronize()
    except BaseException:
        manager.shutdown()
        raise
    return views, manager


def create_dsa_index_companion(pool: Any, group_id: int) -> tuple[Any, DSAIndexCompanion | None]:
    """SGLang's index-K cache, backed by a companion of ``pool.kvcached_allocator``.

    Returns no companion when no layer owns an index or the whole cache fits
    in one physical page; SGLang then keeps its own buffers.
    """
    from sglang.srt.mem_cache.index_key_cache import IndexKeyCache

    from kvcached.integration.sglang import interfaces

    # The native constructor sets up the facade, row width and zero-row
    # placeholders. Capacity zero allocates at most one row per owning layer.
    cache = IndexKeyCache(pool, 0)
    owners = [i for i, buf in enumerate(cache.buffer) if buf.shape[0]]
    pages = pool.size // pool.page_size + 1
    page_bytes = cache.buffer[owners[0]].shape[1] if owners else 0
    physical = interfaces.get_page_size_for_block(page_bytes, interfaces.PAGE_SIZE) if owners else 0
    if not owners or pages * page_bytes <= physical:
        return IndexKeyCache(pool, pool.index_buf_size), None
    buffers, raw = interfaces.alloc_per_layer_page_buffers(
        num_pages=pages, bytes_per_page=page_bytes, num_layers=len(owners),
        device=pool.device, group_id=group_id, allow_subpage=True)
    manager = interfaces.get_kv_cache_manager(
        -(-pages * page_bytes // physical), 1, physical, len(owners), num_kv_buffers=1,
        reserve_null_block=True, group_id=group_id, pool_name="dsa_index_k")
    try:
        leases = SWABacking(manager, native_pages=pages, native_page_bytes=page_bytes,
                            physical_page_bytes=physical)
        companion = DSAIndexCompanion(pool.kvcached_allocator, leases,
                                      [tensor.view(buffers[0].dtype).view(-1, physical) for tensor in raw])
        manager.wait_ready()
        companion._zero({0})  # padding for native page zero
        for layer, buf in zip(owners, buffers):
            cache.buffer[layer] = buf
        pool.kvcached_allocator.bind_block_backing(companion)
    except BaseException:
        manager.shutdown()
        raise
    return cache, companion


@functools.lru_cache(maxsize=None)
def native_dsa_allocator_cls() -> type:
    """SGLang's own paged allocator, taking page IDs from the MLA manager."""
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    from kvcached.integration.sglang.native.allocator import build_native_paged_allocator_cls

    def no_fallback() -> type:
        raise KVCachedConfigError("A kvcached resident DSA pool needs kvcached page allocation")

    base = build_native_paged_allocator_cls(PagedTokenToKVPoolAllocator, no_fallback,
                                            lambda size, kvcache: True)
    # Downstream type checks accept it as kvcached's paged allocator.
    return type("KVCachedNativeDSAPagedTokenToKVPoolAllocator", (base,),
                {"__module__": __name__, "_kvcached_native_dsa": True})
