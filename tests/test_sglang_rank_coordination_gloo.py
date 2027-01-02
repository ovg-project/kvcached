# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Four CPU processes using Gloo, without model weights or CUDA initialization."""

import gc
import sys
import weakref
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class ProcessWorld:
    def __init__(self, rank, group):
        self.rank = rank
        self.group = group

    def gather(self, output, value, group=None):
        # Admission fixtures replace torch's tensor surface. Gloo itself uses
        # the real module, including C-extension lookups through sys.modules.
        with mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}):
            dist.all_gather_object(output, value, group=self.group)

    def run(self, worker):
        try:
            value = worker(self.rank)
        except Exception as exc:
            value = exc
        values = [None] * 4
        self.gather(values, value)
        return values


def check_startup(rank, startup):
    from kvcached.integration.sglang.scheduler.pipeline import select_rank_coordination
    from kvcached.utils import get_kvcached_logger

    startup.model_config = NS(hf_config="dsv4")
    pool = NS(_kvcached_dsv4_native_reason="speculative decoding is enabled (EAGLE)")
    startup.tp_worker = NS(model_runner=NS(token_to_kv_pool=pool))
    managed = NS(_kvcached_backing_demand=lambda need: {})
    native = NS()
    classifier = NS(is_deepseek_v4=lambda config: config == "dsv4")
    qsa = NS(parse_qsa_profile=lambda config: object() if config == "qsa" else None)
    with mock.patch.dict(sys.modules, {"sglang.srt.configs.model_config": classifier,
                                      "sglang.srt.layers.attention.qsa.config": qsa}), \
            mock.patch("kvcached.integration.sglang.scheduler.config.supports_qsa", return_value=True) as supports, \
            mock.patch.object(get_kvcached_logger(), "info") as log:
        startup.token_to_kv_pool_allocator = managed
        assert select_rank_coordination(startup)
        startup.token_to_kv_pool_allocator = native
        assert not select_rank_coordination(startup)
        # A native-layout rank must enter the same vote as its managed peers.
        startup.token_to_kv_pool_allocator = native if rank == 0 else managed
        with pytest.raises(RuntimeError, match="every TP/PP rank"):
            select_rank_coordination(startup)
        startup.model_config.hf_config = "other"
        assert not select_rank_coordination(startup)
        if startup.ps.pp_size > 1:
            supports.return_value = False
            with mock.patch.dict(sys.modules, {"sglang.srt.layers.attention.qsa.config": None}):
                assert not select_rank_coordination(startup)
            supports.return_value = True
            startup.model_config.hf_config = "qsa"
            startup.token_to_kv_pool_allocator = NS(_pipeline_index=object())
            assert select_rank_coordination(startup)
            if rank == 0:
                startup.token_to_kv_pool_allocator = native
            with pytest.raises(RuntimeError, match="every TP/PP rank"):
                select_rank_coordination(startup)
            startup.token_to_kv_pool_allocator = native
            assert not select_rank_coordination(startup)

            # New SGLang keeps topology on the runtime context. Check both
            # the startup vote and the budget consumed by native radix eviction.
            from kvcached.integration.sglang.patches import _sglang_budget_available
            from kvcached.integration.sglang.scheduler.rank_coordination import RankCoordinator

            ps = startup.ps
            del startup.ps
            try:
                runtime_context = NS(get_parallel=lambda: ps)
                full = NS(available_size=lambda: 5 if rank == 3 else 40)
                startup.token_to_kv_pool_allocator = NS(_pipeline_index=object(), kvcached_allocator=full)
                with mock.patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime_context}):
                    assert select_rank_coordination(startup)
                    runtime = RankCoordinator(startup)
                    with runtime.capacity_context():
                        assert _sglang_budget_available(full) == 5
                    assert _sglang_budget_available(full) == full.available_size()
            finally:
                startup.ps = ps
        if rank == 0:
            prefix = f"DeepSeek-V4 startup (TP={startup.ps.tp_size}, PP={startup.ps.pp_size}): "
            assert [args[0] % args[1:] for args, _ in log.call_args_list] == [
                prefix + "managed SWA, coordinated scheduling",
                prefix + "native SWA, native scheduling: speculative decoding is enabled (EAGLE)",
            ]
        else:
            log.assert_not_called()

        for model_type, name in (("glm_moe_dsa", "GLM DSA"), ("deepseek_v32", "DeepSeek-V3.2")):
            startup.model_config.hf_config = NS(model_type=model_type)
            startup.token_to_kv_pool_allocator = NS(_kvcached_dsa_mla_backing=object())
            if startup.ps.pp_size != 1:
                assert not select_rank_coordination(startup)
                continue
            assert select_rank_coordination(startup)
            if rank == 0:
                startup.token_to_kv_pool_allocator = native
            with pytest.raises(RuntimeError, match=f"{name} storage must be available on every TP/PP rank"):
                select_rank_coordination(startup)
            startup.token_to_kv_pool_allocator = native
            assert not select_rank_coordination(startup)


def _exercise(rank):
    from test_sglang_rank_coordination import Req, coord, mode
    from test_sglang_rank_prepare import decode_case, mtp_case, preparation_case

    world = ProcessWorld(rank, dist.group.WORLD)
    startup = NS(ps=NS(tp_size=4, pp_size=1, tp_rank=rank, pp_rank=0), tp_cpu_group=dist.group.WORLD)
    check_startup(rank, startup)
    # An unversioned source checkout may skip the integration altogether.
    # Its first native collective must still match the peers' native barrier.
    from kvcached.integration.sglang.scheduler.pipeline import sum_pipeline_counts

    startup.server_args = NS(dist_timeout=1)
    if rank != 0:
        with pytest.raises(RuntimeError, match="could not collect all backing counts"):
            sum_pipeline_counts(startup, 1, phase="backing")
    dist.barrier()
    for chunk in (False, True):
        for failed_rank in (0, 3):
            preparation_case(world, failing_rank=failed_rank, chunk=chunk)
    preparation_case(world, fatal=True)
    for failed_rank in (0, 3):
        decode_case(world, failing_rank=failed_rank)
    decode_case(world, rollback_error=True)
    for scenario in ("retry", "exhausted", "different_reserve", "changed_before_prepare", "rollback_error"):
        with pytest.MonkeyPatch.context() as mp_ctx:
            mtp_case(mp_ctx, world, 4, "decode_alloc_targets", scenario)

    runtime = coord.RankCoordinator(
        NS(
            tp_group=NS(world_size=4, rank_in_group=rank, ranks=list(range(4))),
            tp_cpu_group=dist.group.WORLD,
            ps=NS(pp_size=1, tp_size=4),
        )
    )
    batch = NS(
        reqs=[Req("decode", tokens=8, host=0)],
        forward_mode=mode("DECODE"),
        seq_lens_cpu=[8 if rank != 3 else 9],
    )
    with pytest.raises(coord.RankConsensusError):
        runtime.selected(batch, stage="forward")


def _worker(rank, store_path):
    store = dist.FileStore(store_path, 4)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=4, timeout=timedelta(seconds=45)
    )
    reference = weakref.ref(dist.group.WORLD)
    completed = False
    try:
        _exercise(rank)
        dist.barrier()
        completed = True
    finally:
        # Drop expected-error tracebacks and scheduler cycles before Gloo's
        # final native worker threads can meet Python interpreter shutdown.
        gc.collect()
        dist.destroy_process_group()
        gc.collect()
        if completed:
            assert reference() is None


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="This PyTorch build has no CPU/Gloo backend",
)
def test_four_process_prepare_recovery_and_forward_guard(tmp_path: Path):
    # FileStore uses an owned local path and does not need a listening TCP port.
    mp.spawn(_worker, args=(str(tmp_path / "rank-store"),), nprocs=4, join=True)
