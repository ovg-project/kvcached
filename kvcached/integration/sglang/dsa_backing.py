# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Physical backing for SGLang's resident MLA and index-K pages."""

import torch

from kvcached.integration.sglang import interfaces
from kvcached.integration.sglang.dsv4_backing import SWABacking


class _IndexBacking(SWABacking):
    """Initialize newly mapped index bytes without touching a live neighbor."""

    def __init__(self, manager, *, buffers, **geometry):
        super().__init__(manager, **geometry)
        self.buffers = [buf.flatten() for buf in buffers]

    def zero_pages(self, pages):
        for page in pages:
            start = page * self.physical_page_bytes
            stop = start + self.physical_page_bytes
            torch._foreach_zero_([buf[start:stop] for buf in self.buffers])
        if pages:
            # A peer can reject this reservation immediately after acquisition.
            torch.cuda.current_stream(self.buffers[0].device).synchronize()

    def acquire(self, pages):
        missing = self.missing_physical_pages(pages)
        if not super().acquire(pages):
            return False
        self.zero_pages(missing)
        return True


def _page_storage(native_pages, page_bytes, layers, device, group_id, pool_name, defer_initial_preallocation):
    buffers, _ = interfaces.alloc_per_layer_page_buffers(
        num_pages=native_pages, bytes_per_page=page_bytes,
        num_layers=layers, device=device, group_id=group_id, allow_subpage=True,
    )
    physical_bytes = interfaces.get_page_size_for_block(page_bytes, interfaces.PAGE_SIZE)
    physical_pages = (native_pages * page_bytes + physical_bytes - 1) // physical_bytes
    manager = interfaces.get_kv_cache_manager(
        physical_pages, 1, physical_bytes, layers, num_kv_buffers=1,
        reserve_null_block=True, group_id=group_id, pool_name=pool_name,
        defer_initial_preallocation=defer_initial_preallocation,
    )
    return buffers, manager, physical_bytes


def create_dsa_mla_backing(*, size: int, page_size: int, cache_dim: int,
                           store_dtype: torch.dtype, layers: int, device: str,
                           group_id: int, defer_initial_preallocation: bool = False) -> tuple[list[torch.Tensor], SWABacking]:
    """Build native-shaped MLA views and backing leases for native page IDs.

    The caller drives acquire/release at native ownership boundaries.
    """
    if page_size <= 0 or size <= 0 or size % page_size:
        raise ValueError("DSA token capacity must be a positive multiple of its page size")
    native_pages = size // page_size + 1  # Native page zero is padding.
    page_bytes = page_size * cache_dim * store_dtype.itemsize
    buffers, manager, physical_bytes = _page_storage(
        native_pages, page_bytes, layers, device, group_id, "dsa_mla", defer_initial_preallocation)
    try:
        views = [buf.view(store_dtype).view(size + page_size, 1, cache_dim) for buf in buffers]
        backing = SWABacking(manager, native_pages=native_pages,
                             native_page_bytes=page_bytes, physical_page_bytes=physical_bytes)
        manager.wait_ready()
        for view in views:
            view[:page_size].zero_()
        torch.cuda.current_stream(views[0].device).synchronize()
    except BaseException:
        manager.shutdown()
        raise
    return views, backing


def create_dsa_index_cache(pool, group_id):
    from sglang.srt.mem_cache.index_key_cache import IndexKeyCache

    # Let the native constructor establish its facade, row width and zero-row
    # placeholders. Capacity zero allocates at most one row per owning layer.
    cache = IndexKeyCache(pool, 0)
    owners = [i for i, buf in enumerate(cache.buffer) if buf.shape[0]]
    if not owners:
        return cache, None
    pages = pool._kvcached_dsa_mla_backing.native_pages
    page_bytes = cache.buffer[owners[0]].shape[1]
    if pages * page_bytes <= interfaces.get_page_size_for_block(page_bytes, interfaces.PAGE_SIZE):
        return IndexKeyCache(pool, pool.index_buf_size), None
    buffers, manager, physical_bytes = _page_storage(
        pages, page_bytes, len(owners), pool.device, group_id, "dsa_index_k", False)
    try:
        backing = _IndexBacking(manager, buffers=buffers, native_pages=pages,
                                native_page_bytes=page_bytes, physical_page_bytes=physical_bytes)
        manager.wait_ready()
        backing.zero_pages({0})
        for layer, buf in zip(owners, buffers):
            cache.buffer[layer] = buf
    except BaseException:
        manager.shutdown()
        raise
    return cache, backing
