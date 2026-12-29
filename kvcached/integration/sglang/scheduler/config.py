# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Serving configurations supported by the multi-rank scheduler."""

from __future__ import annotations

QSA_PREVIEW_VERSION = "0.5.24.dev1+gcd1dc28"


def supports_qsa() -> bool:
    """Qwen4 QSA has a narrower release set than the engine integration."""
    from packaging.version import Version

    from kvcached.integration.version_utils import VersionManager

    detected = VersionManager.get_instance().detect_version("sglang")
    if not detected:
        return False
    version = Version(detected)
    return version in (Version("0.5.20"), Version(QSA_PREVIEW_VERSION)) or version.public in (
        "1.0.0", "1.0.1",
    )


def dsv4_mtp_settings(tp_size: int, pp_size: int) -> tuple[int, int] | None:
    """Only the fixed, single-branch MTP head in the target checkpoint."""
    if tp_size <= 1 or pp_size != 1:
        return None

    from kvcached.integration.sglang import SGLANG_1X_RANGE
    from kvcached.integration.version_utils import VersionManager, VersionRange

    version = VersionManager.get_instance().detect_version("sglang")
    if not version or not VersionRange(SGLANG_1X_RANGE).contains(version):
        return None

    from sglang.srt.runtime_context import get_memory, get_model, get_parallel, get_spec

    parallel, spec, model = get_parallel(), get_spec(), get_model()
    if (parallel.tp_size != tp_size or parallel.pp_size != pp_size or parallel.dp_size != 1
            or get_memory().enable_hierarchical_cache
            or spec.speculative_algorithm != "EAGLE" or spec.speculative_eagle_topk != 1
            or spec.speculative_adaptive or spec.enable_multi_layer_eagle
            or not model.model_path or spec.speculative_draft_model_path != model.model_path
            or spec.speculative_draft_model_revision != model.revision):
        return None
    steps, tokens = spec.speculative_num_steps, spec.speculative_num_draft_tokens
    if not steps or not tokens:
        return None
    return steps, tokens


def rank_coordination_fallback_reason(*, dsv4_topology: tuple[int, int] | None = None) -> str | None:
    """First setting that requires native multi-rank backing, checked before allocation."""
    from sglang.srt.runtime_context import (
        get_device,
        get_disagg,
        get_exec,
        get_lora,
        get_memory,
        get_parallel,
        get_schedule,
        get_spec,
    )
    from sglang.srt.utils import is_cuda

    schedule, parallel = get_schedule(), get_parallel()
    slot_delay = getattr(schedule, "min_free_slots_delay", None)
    running_limit = getattr(schedule, "max_running_requests", None)
    if slot_delay is not None and running_limit is not None:
        slot_delay = min(slot_delay, running_limit)
    if str(get_device().device).split(":")[0] != "cuda" or not is_cuda():
        return "CUDA is required"
    dp_attention = (parallel.attn_dp_enabled if hasattr(parallel, "attn_dp_enabled")
                    else parallel.enable_dp_attention)
    if dp_attention:
        return "DP attention is enabled"
    if parallel.attn_cp_size != 1 or parallel.dcp_size != 1 or parallel.enable_prefill_cp:
        return "context parallelism is enabled"
    algorithm = get_spec().speculative_algorithm
    if algorithm is not None and (dsv4_topology is None or dsv4_mtp_settings(*dsv4_topology) is None):
        return f"speculative decoding is enabled ({algorithm})"
    if get_disagg().disaggregation_mode != "null":
        return "disaggregated serving is enabled"
    if get_exec().dllm.dllm_algorithm is not None:
        return "diffusion language modeling is enabled"
    if get_lora().enable_lora:
        return "LoRA is enabled"
    memory = get_memory()
    if memory.hicache_storage_backend is not None:
        return "a HiCache storage backend is configured"
    if memory.disable_radix_cache:
        return "the radix cache is disabled"
    if memory.enable_hisparse:
        return "HiSparse is enabled"
    if schedule.enable_mixed_chunk or schedule.enable_dynamic_chunking:
        return "mixed or dynamic chunking is enabled"
    if getattr(schedule, "enable_prefill_delayer", False):
        return "prefill delay is enabled"
    if slot_delay is not None and slot_delay > 1:
        return f"the effective free-slot delay is {slot_delay}"
    if schedule.enable_priority_scheduling and not schedule.disable_priority_preemption:
        return "priority preemption is enabled"
    if parallel.pp_size > 1 and parallel.pp_async_batch_depth != 0:
        return f"PP requires --pp-async-batch-depth=0 (configured {parallel.pp_async_batch_depth})"
    if parallel.pp_size > 1 and memory.enable_hierarchical_cache:
        return "hierarchical caching is enabled with PP"
    return None
