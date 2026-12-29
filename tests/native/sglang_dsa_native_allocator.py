# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""SGLang 1.x's paged allocator over a resident DSA MLA manager.

Real MLA manager and index-K companion on one CUDA device, SGLang's own
allocator and Triton kernels, no model. Covers BF16 and scaled FP8 rows.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

os.environ.setdefault("KVCACHED_IPC_NAME", f"dsa_native_alloc_{os.getpid()}")

from kvcached.integration.sglang import interfaces, patches  # noqa: E402
from kvcached.integration.sglang.native.dsa import (  # noqa: E402
    create_dsa_index_companion,
    create_dsa_mla_manager,
    native_dsa_allocator_cls,
)
from kvcached.utils import KVCachePoolExhausted  # noqa: E402

DEVICE = "cuda:0"
SIZE, PAGE, LAYERS = 32768, 64, 3


class Reads:
    """Count device-to-host ID reads on the allocation paths."""

    count = 0
    original = torch.Tensor.tolist

    @classmethod
    def tolist(cls, tensor):
        cls.count += 1
        return cls.original(tensor)


def extend(allocator, prefix, seq):
    def dev(values):
        return torch.tensor(values, dtype=torch.int64, device=DEVICE)

    last = [-1 if start == 0 else start - 1 for start in prefix]
    return allocator.alloc_extend(dev(prefix), torch.tensor(prefix), dev(seq), torch.tensor(seq),
                                  dev(last), sum(end - start for start, end in zip(prefix, seq)))


def page_ids(loc):
    return set((loc // PAGE).unique().tolist())


def miss(allocator, tokens):
    with patches._sglang_batch_allocation_zone() as journal:
        try:
            extend(allocator, [0], [tokens])
        except KVCachePoolExhausted:
            pass
        else:
            raise AssertionError("the allocation did not miss")
        patches._sglang_return_journaled_blocks(journal)


def run(cache_dim, store_dtype, group):
    pool = SimpleNamespace(size=SIZE, page_size=PAGE, kv_cache_dim=cache_dim, store_dtype=store_dtype,
                           layer_num=LAYERS, skip_topk_layers=[False, True, False],
                           index_head_dim=128, quant_block_size=128, index_buf_size=SIZE,
                           device=DEVICE, index_k_with_scale_buffer_dtype=torch.uint8,
                           index_kpool=1, index_bytes_per_token=132, index_page_size=PAGE,
                           memory_saver_adapter=SimpleNamespace(region=nullcontext),
                           custom_mem_pool=None, use_dsa=True, post_capture_active=False)
    manager = index = None
    try:
        views, manager = create_dsa_mla_manager(pool, group)
        pool.kvcached_allocator = manager
        cache, index = create_dsa_index_companion(pool, group + 1)
        assert index is not None and manager._block_backing is index
        manager.page_allocator.start_prealloc_thread()
        leases = index.leases
        allocator = native_dsa_allocator_cls()(SIZE, PAGE, store_dtype, DEVICE, pool, False)
        assert len(allocator.free_pages) == 0
        # Padding rows of both caches read as zeros.
        assert all(torch.count_nonzero(view[:PAGE]).item() == 0 for view in views)
        assert all(torch.count_nonzero(buf[0]).item() == 0 for buf in cache.buffer if buf.shape[0])

        torch.Tensor.tolist = Reads.tolist
        try:
            # Three requests crossing several physical MLA pages.
            loc = extend(allocator, [0, 0, 0], [1000, 64, 5000])
            torch.cuda.synchronize()
            reads = Reads.count
        finally:
            torch.Tensor.tolist = Reads.original
        assert reads == 0, "allocation read IDs back to the host"
        assert loc is not None and loc.numel() == loc.unique().numel() == 6064
        first = page_ids(loc)
        assert len(first) == 96 and 0 not in first and first == leases.live
        # The manager fills mapped pages first: at most one ID skipped per page boundary.
        assert max(first) <= 96 + 4

        pages = loc[::PAGE] // PAGE
        for i, view in enumerate(views):
            view[loc] = 7 + i
        for layer, buf in enumerate(cache.buffer):
            if buf.shape[0]:
                buf[pages] = 40 + layer

        # Decode: the gate supplies the pages, decode takes them.
        assert allocator.check_decode_capacity(num_tokens=3, tree_cache=None)
        lens = [1001, 65, 5001]
        decode = allocator.alloc_decode(torch.tensor(lens, device=DEVICE), torch.tensor(lens),
                                        loc[[999, 1063, 6063]])
        assert decode is not None and len(allocator.free_pages) == 0
        assert page_ids(decode[1:2]) <= leases.live

        # The index-K quota binds: neither cache keeps an ID.
        live = set(leases.live)
        assert leases.manager.resize(leases.physical_page_bytes)
        miss(allocator, PAGE * 300)
        assert leases.live == live and len(allocator.free_pages) == 0
        assert leases.manager.resize(leases.manager.mem_size)

        # The companion refuses after the MLA manager backed its IDs.
        with mock.patch.object(index, "acquire", return_value=False):
            miss(allocator, PAGE * 40)
        assert leases.live == live and len(allocator.free_pages) == 0

        retry = extend(allocator, [0], [PAGE * 300])
        assert retry is not None and page_ids(retry) <= leases.live

        # Frees go back to kvcached; the stored prefix survives.
        allocator.free(retry)
        allocator.free(loc[1000:1064])
        assert not page_ids(retry) & leases.live
        for i, view in enumerate(views):
            assert torch.all(view[loc[:1000]] == 7 + i).item()
        for layer, buf in enumerate(cache.buffer):
            if buf.shape[0]:
                assert torch.all(buf[pages[:16]] == 40 + layer).item()

        allocator.clear()
        assert not leases.live and not leases.refs
        assert len(allocator.free_pages) == 0

        # Every native page can be backed: the whole cache fits, and no more.
        whole = extend(allocator, [0], [SIZE])
        assert whole is not None and len(page_ids(whole)) == SIZE // PAGE
        miss(allocator, PAGE)
        allocator.clear()
    finally:
        if index is not None:
            index.manager.shutdown()
        if manager is not None:
            manager.shutdown()
    print(f"native DSA allocator, cache_dim={cache_dim}: ok")


def main():
    # One rank without SGLang's parallel state: no peer shares the queue.
    patches.queue_cpu_groups = lambda: []
    interfaces.init_kvcached(device=DEVICE)
    run(576, torch.bfloat16, 34000)
    run(656, torch.uint8, 34010)  # scaled FP8 rows are stored as bytes


if __name__ == "__main__":
    main()
