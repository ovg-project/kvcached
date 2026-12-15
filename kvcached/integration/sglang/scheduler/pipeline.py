# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Keep the native PP output ring progressing across admission collectives."""

from collections import deque
from datetime import timedelta
from functools import wraps
from typing import Any


def _sum_startup_group(group, value, phase, timeout):
    from torch.distributed import PrefixStore
    from torch.distributed.distributed_c10d import _get_process_group_store

    # A native-only peer can already be using the group's ordinary collectives.
    # Exchange these startup values out of band so it cannot consume our vote.
    store = PrefixStore(f"kvcached/sglang/startup/{phase}", _get_process_group_store(group))
    rank = group.rank()
    generation = store.add(f"generation/{rank}", 1)
    keys = [f"{generation}/{peer}" for peer in range(group.size())]
    store.set(keys[rank], str(value))
    try:
        store.wait(keys, timeout)
    except RuntimeError as exc:
        raise RuntimeError(
            f"KVCached startup could not collect all {phase} counts. "
            "Check that every rank uses the same SGLang and KVCached installation."
        ) from exc
    return sum(int(store.get(key)) for key in keys)


def scheduler_parallel(scheduler):
    parallel = getattr(scheduler, "ps", None)
    if parallel is not None:
        return parallel
    # Older schedulers own both sizes directly, even when they have a PP group.
    if getattr(scheduler, "pp_group", None) is None or (
            hasattr(scheduler, "tp_size") and hasattr(scheduler, "pp_size")):
        return scheduler
    try:
        from sglang.srt.runtime_context import get_parallel
    except ImportError:
        return scheduler

    parallel = get_parallel()
    return parallel if parallel is not None else scheduler


def sum_pipeline_counts(scheduler, local_count, *, phase="control"):
    """Sum startup counts over each TP group, then each PP column."""
    seconds = getattr(getattr(scheduler, "server_args", None), "dist_timeout", None)
    timeout = timedelta(seconds=seconds if seconds is not None else 120)
    parallel = scheduler_parallel(scheduler)
    if parallel.tp_size > 1:
        local_count = _sum_startup_group(scheduler.tp_cpu_group, local_count, phase, timeout)
    if parallel.pp_size > 1:
        local_count = _sum_startup_group(scheduler.pp_group.cpu_group, local_count, phase, timeout)
    return local_count


def managed_dsv4_allocator(scheduler: Any) -> Any:
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    allocator = getattr(allocator, "logical_attn_allocator", allocator)
    return allocator if callable(getattr(allocator, "_kvcached_backing_demand", None)) else None


def select_rank_coordination(scheduler):
    """Every participating model rank votes, including ranks that built native storage."""
    ps = scheduler_parallel(scheduler)
    if getattr(ps, "tp_size", 1) * getattr(ps, "pp_size", 1) == 1:
        return False
    from sglang.srt.configs.model_config import is_deepseek_v4

    from kvcached.integration.sglang.dsa_pool import is_glm_dsa

    if is_glm_dsa(scheduler.model_config):
        if ps.pp_size != 1:
            return False  # Resident GLM DSA uses native storage with PP.
        allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
        local = getattr(allocator, "_kvcached_dsa_mla_backing", None) is not None
        model, cache = "GLM DSA", "MLA"
    elif is_deepseek_v4(scheduler.model_config.hf_config):
        local = managed_dsv4_allocator(scheduler) is not None
        model, cache = "DeepSeek-V4", "SWA"
    else:
        if ps.pp_size == 1:
            return False
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        if parse_qsa_profile(scheduler.model_config.hf_config) is None:
            return False
        allocator = scheduler.token_to_kv_pool_allocator
        count = sum_pipeline_counts(scheduler, int(getattr(allocator, "_pipeline_index", None) is not None),
                                    phase="qsa-index")
        if count not in (0, ps.tp_size * ps.pp_size):
            raise RuntimeError("Managed QSA index storage must be available on every TP/PP rank")
        return count != 0

    managed = sum_pipeline_counts(scheduler, int(local), phase="backing")
    if managed not in (0, ps.tp_size * ps.pp_size):
        raise RuntimeError(f"Managed {model} storage must be available on every TP/PP rank")
    if ps.tp_rank == 0 and ps.pp_rank == 0:
        from kvcached.utils import get_kvcached_logger

        if managed:
            mode = f"managed {cache}, coordinated scheduling"
        else:
            pool = scheduler.tp_worker.model_runner.token_to_kv_pool
            reason = getattr(pool, "_kvcached_dsv4_native_reason", None) or f"no managed {cache} allocator was constructed"
            mode = f"native {cache}, native scheduling: {reason}"
        get_kvcached_logger().info("%s startup (TP=%d, PP=%d): %s", model, ps.tp_size, ps.pp_size, mode)
    return managed > 0


class PipelineProgress:
    def __init__(self, scheduler, allocator=None):
        self.scheduler = scheduler
        self.allocator = allocator
        self.size = scheduler_parallel(scheduler).pp_size
        self.round = 0
        self.pending: deque[tuple[int, list[Any]]] = deque()

    def defer_output_work(self):
        scheduler = self.scheduler
        if scheduler.send_output_work:
            # Retain P2PWork.payload as well as its work handle until receipt.
            self.pending.append((self.round, scheduler.send_output_work))
            scheduler.send_output_work = []
        if len(self.pending) > 2 * (self.size + 2):
            raise RuntimeError("PP output receipts exceeded the bounded scheduling window")

    def initialize_output_link(self):
        # The last-to-first edge can be cold even after activation traffic.
        # Match the first NCCL send before either endpoint enters admission.
        import torch

        group = self.scheduler.pp_group
        if group.is_last_rank:
            group.send_tensor_dict({"warmup": torch.empty(1, device=group.device)}, dst=0)
        elif group.is_first_rank:
            group.recv_tensor_dict(src=self.size - 1)

    def before_admission(self):
        scheduler = self.scheduler
        if not scheduler.pp_group.is_last_rank and scheduler.pp_outputs is not None:
            self.defer_output_work()
            scheduler.send_output_work = scheduler._pp_send_dict_to_next_stage(
                scheduler.pp_outputs.tensors, async_send=True, msg_type="output"
            )
            scheduler.pp_outputs = None

    def after_agreement(self):
        # Only wait for sends whose receivers have already traversed the ring.
        # Waiting on the current output before admission would deadlock PP>2.
        while self.pending and self.round - self.pending[0][0] > self.size:
            _, work = self.pending[0]
            self.scheduler._pp_commit_comm_work(work)
            self.pending.popleft()
        self.round += 1
        if getattr(self.allocator, "_kvcached_parked_cuda_probe", False):
            from kvcached.integration.sglang.patches import _probe_parked_dsv4_cuda_cache

            # Peers are at the start agreement. Poll NCCL only: a CPU metadata
            # send can wait for the next receive without blocking a CUDA drain.
            groups = [self.scheduler.send_output_work, self.scheduler.send_proxy_work]
            groups.extend(work for _, work in self.pending)
            if all(item.work is None or not item.payload.is_cuda or item.work.is_completed()
                   for group in groups for item in group):
                self.allocator._kvcached_parked_cuda_probe = False
                _probe_parked_dsv4_cuda_cache(self.allocator)

    def fence_storage(self):
        # NCCL output sends may await future receives on their own streams.
        # A device-wide synchronize here would block pipeline progress.
        self.scheduler.forward_stream.synchronize()
        self.scheduler.schedule_stream.synchronize()

    def release_storage(self):
        from kvcached.pool_registry import get_registered_kv_cache_pools

        for manager, _ in get_registered_kv_cache_pools(integration="sglang"):
            manager.release_retired_pages_through(manager.capture_physical_release_marker())


def patch_pipeline_progress(scheduler_class):
    # Small CPU fixtures and TP-only integrations need not implement PP hooks.
    original_init = getattr(scheduler_class, "init_pp_loop_state", None)
    original_output = getattr(
        scheduler_class, "_pp_commit_send_output_work_and_preprocess_output_tensors", None
    )
    if original_init is None or original_output is None:
        return

    @wraps(original_init)
    def initialize(self):
        original_init(self)
        if getattr(self, "_kvcached_coordinate_ranks", False) and scheduler_parallel(self).pp_size > 1:
            allocator = managed_dsv4_allocator(self)
            from kvcached.integration.sglang.interfaces import set_pipeline_release_barrier

            progress = PipelineProgress(self, allocator)
            set_pipeline_release_barrier(progress.fence_storage)
            progress.initialize_output_link()
            self._kvcached_pipeline_progress = progress

    @wraps(original_output)
    def output(self, *args, **kwargs):
        progress = getattr(self, "_kvcached_pipeline_progress", None)
        if progress is not None:
            progress.defer_output_work()
        return original_output(self, *args, **kwargs)

    scheduler_class.init_pp_loop_state = initialize
    scheduler_class._pp_commit_send_output_work_and_preprocess_output_tensors = output
