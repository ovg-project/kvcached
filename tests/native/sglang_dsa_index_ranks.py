# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Two Gloo scheduler ranks sharing one CUDA device, each with its own VMM pools."""

import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist


def run_rank(rank, rendezvous):
    # Set the IPC name before importing KVCached, which reads it at import time.
    os.environ["KVCACHED_IPC_NAME"] = f"dsa_index_{os.getpid()}"
    from kvcached.integration.sglang import interfaces
    from kvcached.integration.sglang.dsa_allocator import DSAPagedTokenToKVPoolAllocator
    from kvcached.integration.sglang.dsa_backing import (
        create_dsa_index_cache,
        create_dsa_mla_backing,
    )
    from kvcached.integration.sglang.scheduler.rank_coordination import RankCoordinator

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    coord = RankCoordinator(SimpleNamespace(
        tp_group=SimpleNamespace(world_size=2, rank_in_group=rank, ranks=[0, 1]),
        tp_cpu_group=dist.group.WORLD))
    assert coord.prepare({"p": None, "free_order": "changed" if rank == 0 else "ready"})
    assert not coord.prepare({"p": None, "free_order": "changed" if rank == 0 else None})
    assert not coord.prepare({"p": None, "free_order": "ready"})
    size = 32768
    pool = SimpleNamespace(layer_num=3, skip_topk_layers=[False, True, False],
                           page_size=64, index_head_dim=128, quant_block_size=128,
                           device="cuda:0", index_k_with_scale_buffer_dtype=torch.uint8,
                           index_kpool=1, index_bytes_per_token=132, index_page_size=64,
                           memory_saver_adapter=SimpleNamespace(region=nullcontext),
                           custom_mem_pool=None)
    interfaces.init_kvcached(device=pool.device)
    mla = index = None
    try:
        views, mla = create_dsa_mla_backing(size=size, page_size=64, cache_dim=576,
                                            store_dtype=torch.bfloat16, layers=3,
                                            device=pool.device, group_id=33000 + 2 * rank)
        pool._kvcached_dsa_mla_backing = mla
        cache, index = create_dsa_index_cache(pool, 33001 + 2 * rank)
        alloc = DSAPagedTokenToKVPoolAllocator(size, 64, torch.bfloat16, pool.device,
                                               pool, True, backing=mla, index_backing=index)
        prefix = alloc.alloc(64)
        views[0][prefix] = rank + 17
        cache.buffer[0][1].fill_(rank + 61)
        for tight in (0, 1):
            if rank == tight:
                assert index.manager.resize(index.physical_page_bytes)
            with alloc._kvcached_prepare_transaction() as transaction:
                ids = alloc.alloc(249 * 64)
            votes = coord.exchange("prepare", ids is not None)
            assert not votes[tight] and votes[1 - tight]
            transaction.rollback()
            assert mla.live == index.live == {1}
            assert not all(coord.exchange("decode", alloc.check_decode_capacity(
                num_tokens=249 * 64, tree_cache=None)))
            alloc._kvcached_release_decode_reservation()
            assert mla.live == index.live == {1}
            if rank == tight:
                assert index.manager.resize(index.manager.mem_size)
            ids = alloc.alloc(249 * 64)
            assert ids is not None
            coord.agree("retry", ids[::64].tolist())
            alloc.free(ids)
            assert torch.all(views[0][prefix] == rank + 17).item()
            assert torch.all(cache.buffer[0][1] == rank + 61).item()
        alloc.free(prefix)
        assert not mla.live and not index.live
    finally:
        for backing in (index, mla):
            if backing is not None:
                backing.manager.shutdown()
        interfaces.shutdown_kvcached()
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        uri = (Path(directory) / "rendezvous").as_uri()
        torch.multiprocessing.spawn(run_rank, args=(uri,), nprocs=2)
