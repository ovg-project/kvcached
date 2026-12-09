# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Main MLA storage for SGLang's standard resident DSA pool."""

import torch

from kvcached.integration.sglang import interfaces
from kvcached.integration.sglang.dsv4_backing import SWABacking


def create_dsa_mla_backing(*, size: int, page_size: int, cache_dim: int,
                           store_dtype: torch.dtype, layers: int, device: str,
                           group_id: int) -> tuple[list[torch.Tensor], SWABacking]:
    """Build native-shaped MLA views and backing leases for native page IDs.

    The caller drives acquire/release at native ownership boundaries. Index-K
    stays in its separate native pool, including empty layers sharing top-k.
    """
    if page_size <= 0 or size <= 0 or size % page_size:
        raise ValueError("DSA token capacity must be a positive multiple of its page size")
    native_pages = size // page_size + 1  # Native page zero is padding.
    page_bytes = page_size * cache_dim * store_dtype.itemsize
    buffers, _ = interfaces.alloc_per_layer_page_buffers(
        num_pages=native_pages, bytes_per_page=page_bytes,
        num_layers=layers, device=device, group_id=group_id, allow_subpage=True,
    )
    views = [
        buffer.view(store_dtype).view(size + page_size, 1, cache_dim)
        for buffer in buffers
    ]
    physical_bytes = interfaces.get_page_size_for_block(page_bytes, interfaces.PAGE_SIZE)
    physical_pages = (native_pages * page_bytes + physical_bytes - 1) // physical_bytes
    manager = interfaces.get_kv_cache_manager(
        physical_pages, 1, physical_bytes, layers, num_kv_buffers=1,
        reserve_null_block=True, group_id=group_id, pool_name="dsa_mla",
    )
    try:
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
