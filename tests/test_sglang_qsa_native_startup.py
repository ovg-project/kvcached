# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Single-device startup smoke for the SGLang release with native QSA pools."""

import inspect
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest


@pytest.mark.parametrize(("version", "storage"), [
    ("1.0.0", "bf16"),
    ("0.5.24.dev1+gcd1dc28", "fp4"),
])
def test_release_autopatch_creates_qsa_pipeline_index(version, storage):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and the built kvcached extension")
    if pytest.importorskip("sglang").__version__ != version:
        pytest.skip(f"requires SGLang {version}")
    env = dict(os.environ, ENABLE_KVCACHED="1", KVCACHED_AUTOPATCH="1", KVCACHED_PAGE_SIZE_MB="2")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), storage], env=env, check=True, timeout=120)


def _start(storage):
    import torch

    from kvcached.integration.sglang import (  # noqa: F401
        autopatch,
        interfaces,
    )
    from kvcached.integration.sglang.scheduler import pipeline
    # isort: split
    from sglang.srt import runtime_context
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache import allocator
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    model = NS(architectures=["Qwen4MoeForCausalLM"], indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
               indexer_budget=2048, indexer_compress_ratio=4)
    singleton = NS(rank_in_group=0, world_size=1, cpu_group=None)
    pipe = NS(rank_in_group=0, world_size=2, cpu_group=object())
    config = {
        "process_model_config": NS(hf_config=model),
        "get_device": NS(device="cuda"), "get_disagg": NS(disaggregation_mode="null"),
        "get_exec": NS(dllm=NS(dllm_algorithm=None), features=NS(enable_memory_saver=False)),
        "get_lora": NS(enable_lora=False), "get_spec": NS(speculative_algorithm=None),
        "get_schedule": NS(enable_mixed_chunk=False, enable_dynamic_chunking=False,
                           enable_priority_scheduling=False),
        "get_memory": NS(hicache_storage_backend=None, disable_radix_cache=False,
                         enable_hisparse=False, enable_hierarchical_cache=False),
    }
    with ExitStack() as ctx:
        ctx.enter_context(runtime_context.get_parallel().override(
            tp_rank=0, tp_size=1, tp_group=singleton, pp_rank=0, pp_size=2, pp_group=pipe,
            attn_tp_size=1, attn_tp_group=singleton, attn_dp_size=1, attn_dp_enabled=False,
            attn_cp_size=1, attn_cp_group=singleton, dcp_size=1, enable_prefill_cp=False,
            pp_async_batch_depth=0,
        ))
        for name, value in config.items():
            ctx.enter_context(patch.object(runtime_context, name, return_value=value))
        try:
            quantization = {}
            dtype = torch.bfloat16
            if storage == "fp4":
                from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
                    FP4E4M3Block16KVCacheMethod,
                )

                dtype = torch.uint8
                quantization["quant_method"] = FP4E4M3Block16KVCacheMethod()
            pool = QSATokenToKVPool(
                size=4096, page_size=64, dtype=dtype, head_num=1, head_dim=256,
                full_attention_layer_ids=[3, 7], device="cuda:0", mamba_pool=NS(mem_usage=0.0),
                qsa_index_kv_heads=1, qsa_index_head_dim=128, qsa_compress_ratio=4,
                qsa_token_topk=2048, num_request_slots=8, qsa_indexer_dtype=torch.bfloat16, **quantization,
            )
            pages = allocator.PagedTokenToKVPoolAllocator(4096, 64, dtype, "cuda:0", pool, False)
            assert pages._pipeline_index is pool._kvcached_qsa_index
            if storage == "fp4":
                full = pool.full_kv_pool
                assert full.cell_size == 128 and full.kvcached_allocator.block_mem_size == 64 * 128
                for codes in full.k_buffer + full.v_buffer:
                    assert codes.dtype == torch.uint8 and codes.shape == (4160, 1, 128)
                backing = pages._pipeline_index.storage
                assert full.k_scale_buffer is backing.k_scales and full.v_scale_buffer is backing.v_scales
                assert all(scale.shape == (4160, 1, 16) for scale in backing.k_scales + backing.v_scales)

            def start_worker(scheduler, model_config, resources):
                scheduler.pp_group = resources.pp_group
                scheduler.model_config = model_config
                scheduler.token_to_kv_pool_allocator = resources.pages
                scheduler.tp_worker = resources.tp_worker
                scheduler.schedule_stream = resources.stream
                scheduler.enable_overlap = False
                scheduler.tree_cache = None

            # Stub the bare upstream bootstrap, which loads model weights. All
            # installed KVCached constructor wrappers still run on a real Scheduler.
            stream = torch.cuda.current_stream()
            resources = NS(pp_group=pipe, stream=torch.cuda.Stream(), pages=pages,
                           tp_worker=NS(model_runner=NS(forward_stream=stream)))
            native_init = inspect.unwrap(Scheduler.__init__)
            assert native_init.__module__ == "sglang.srt.managers.scheduler"
            with pytest.MonkeyPatch.context() as worker:
                worker.setattr(native_init, "__code__", start_worker.__code__)
                worker.setattr(pipeline, "sum_pipeline_counts", lambda _, local, **kw: 2 * local)
                scheduler = Scheduler(NS(hf_config=model), resources)
            assert scheduler.schedule_stream.cuda_stream != stream.cuda_stream
            assert pages._pipeline_index.forward_stream is stream
            assert not hasattr(scheduler, "ps")
            assert scheduler._kvcached_coordinate_ranks
            interfaces.set_pipeline_release_barrier(torch.cuda.current_stream().synchronize)
        finally:
            interfaces.shutdown_kvcached()


if __name__ == "__main__":
    _start(sys.argv[1] if len(sys.argv) > 1 else "bf16")
