# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Two TP ranks evict a higher priority's cache ask over a real Gloo group."""

import gc
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, List

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

FLOOR_PAGES = 9


def _exercise(rank, monkeypatch):
    from test_prefix_cache_shrink import (
        BLOCKS_PER_PAGE,
        _fake_priority_ledger,
        _idle_round,
        build_sglang_scheduler,
    )

    from kvcached.integration.sglang import rank_groups

    # The TP group is the real Gloo world; the reduce is not faked.
    parallel_state = NS(
        get_attn_tp_group=lambda: NS(world_size=2, cpu_group=dist.group.WORLD),
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_pp_group=lambda: NS(world_size=1, cpu_group=None))
    monkeypatch.setattr(rank_groups, "_parallel_state", lambda: parallel_state)

    scheduler = build_sglang_scheduler(monkeypatch)(tp_size=2)
    scheduler.is_fully_idle = lambda: True
    cache = scheduler.tree_cache
    manager = cache.manager
    tokens = list(cache.cached)
    if rank == 0:
        # Rank 0 also holds 2 pages of running blocks: 11 pages to rank 1's
        # 9, so with the same floor its ledger asks for 2 pages and rank 1's
        # for none.
        assert manager.alloc(2 * BLOCKS_PER_PAGE) is not None
    before = len(manager.page_allocator.inuse)
    _fake_priority_ledger(manager, monkeypatch, ask_pages=before - FLOOR_PAGES)

    _idle_round(scheduler)

    kept = [tokens.index(block) for block in cache.cached]
    return before, len(manager.page_allocator.inuse), kept


def _worker(rank, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            result = _exercise(rank, monkeypatch)
        results: List[Any] = [None, None]
        dist.all_gather_object(results, result)
        (before0, after0, kept0), (before1, after1, kept1) = results
        assert (before0, before1) == (11, 9)
        # Both ranks evict the same prefixes: the 2 pages rank 0 was asked for.
        assert kept0 == kept1 == list(range(8, 32))
        # Rank 0 releases the page the eviction emptied; rank 1, asked for
        # nothing, keeps every page mapped instead of dropping below its floor.
        assert after0 == 10
        assert after1 == FLOOR_PAGES
    finally:
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="This PyTorch build has no CPU/Gloo backend",
)
def test_tp_ranks_release_only_their_own_priority_ask(tmp_path: Path):
    mp.spawn(_worker, args=(str(tmp_path / "rank-store"),), nprocs=2, join=True)
