# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Single-device startup smoke for the SGLang release with native QSA pools."""

import importlib.metadata
import importlib.util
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
    ("1.0.1", "bf16"),
    ("1.0.1", "fp4"),
    ("1.0.1", "fp4-empty"),
    ("0.5.24.dev1+gcd1dc28", "fp4"),
    ("0.5.24.dev1+gcd1dc28", "fp4-empty"),
])
def test_release_autopatch_creates_qsa_pipeline_index(version, storage):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and the built kvcached extension")
    if importlib.util.find_spec("sglang") is None:
        pytest.skip("requires SGLang")
    import sglang

    if sglang.__version__ != version:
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
    import sglang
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
            widened_ring = sglang.__version__ == "1.0.1"
            if widened_ring:
                # This getter is bound when Scheduler imports disaggregation.mode.
                ctx.enter_context(patch("sglang.srt.disaggregation.mode.get_disagg", return_value=config["get_disagg"]))
            quantization = {}
            dtype = torch.bfloat16
            if storage in ("fp4", "fp4-empty"):
                from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
                    FP4E4M3Block16KVCacheMethod,
                )

                dtype = torch.float4_e2m1fn_x2
                quantization["quant_method"] = FP4E4M3Block16KVCacheMethod()
            capacity = 262144 if storage == "fp4" else 4096
            pool = QSATokenToKVPool(
                size=capacity, page_size=64, dtype=dtype, head_num=1, head_dim=256,
                full_attention_layer_ids=[] if storage == "fp4-empty" else [3, 7],
                device="cuda:0", mamba_pool=NS(mem_usage=0.0),
                qsa_index_kv_heads=1, qsa_index_head_dim=128, qsa_compress_ratio=4,
                qsa_token_topk=2048, num_request_slots=8, qsa_indexer_dtype=torch.bfloat16,
                **({"qsa_max_rows_per_request": 3} if widened_ring else {}), **quantization,
            )
            ring_rows = 8 * (8 if widened_ring else 4)
            assert pool.qsa_rope_position_buffer.shape == (ring_rows, 3)
            assert all(t.shape[0] == ring_rows for t in pool.qsa_key_state_buffer_pool)
            assert pool.qsa_compressed_capacity == (capacity + 64) // 4
            pages = allocator.PagedTokenToKVPoolAllocator(capacity, 64, dtype, "cuda:0", pool, False)
            if storage == "fp4-empty":
                full = pool.full_kv_pool
                from sglang.srt.layers.attention import triton_backend

                backend = NS(runner_ids=NS(window_sub_pools=()), sliding_window_size=None)
                runner = NS(model_config=NS(v_head_dim=256, swa_v_head_dim=256), token_to_kv_pool=pool)
                with patch.object(triton_backend, "mambaish_config", return_value=model):
                    assert triton_backend.TritonAttnBackend._value_widths(backend, runner) == (256, ())
                assert full.kvcached_allocator is None
                assert full.k_buffer == full.v_buffer == full.k_scale_buffer == full.v_scale_buffer == []
                scheduler = NS(pp_group=pipe, model_config=NS(hf_config=model), token_to_kv_pool_allocator=pages)
                with patch.object(pipeline, "sum_pipeline_counts", return_value=1) as vote:
                    with pytest.raises(RuntimeError, match="index storage must be available on every TP/PP rank"):
                        pipeline.select_rank_coordination(scheduler)
                vote.assert_called_once_with(scheduler, 0, phase="qsa-index")
                return
            assert pages._pipeline_index is pool._kvcached_qsa_index
            if storage == "fp4":
                full = pool.full_kv_pool
                with patch.object(full, "get_value_buffer", side_effect=AssertionError("geometry read KV data")):
                    assert pool.get_v_head_dim() == 256
                assert full.cell_size == 128 and full.kvcached_allocator.block_mem_size == 64 * 128
                for codes in full.k_buffer + full.v_buffer:
                    assert codes.dtype == torch.uint8 and codes.shape == (capacity + 64, 1, 128)
                backing = pages._pipeline_index.storage
                assert full.k_scale_buffer is backing.k_scales and full.v_scale_buffer is backing.v_scales
                assert all(scale.shape == (capacity + 64, 1, 16) for scale in backing.k_scales + backing.v_scales)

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
            if storage == "fp4":
                _check_mapped_fp4_page(pages, pool.full_kv_pool, capacity * 3 // (4 * 64))
        finally:
            interfaces.shutdown_kvcached()


def _check_mapped_fp4_page(pages, full, page):
    import torch

    index = pages._pipeline_index
    tiles = index._pages([page])
    missing = index.leases.missing_physical_pages(tiles)
    row = page * 64
    arena = index.storage
    for scale in (full.k_scale_buffer[0], full.v_scale_buffer[0]):
        offset = scale[row].data_ptr() - arena.raw_pages.data_ptr()
        assert offset // arena.physical in missing
    assert pages.kvcached_allocator.alloc_exact([page]) == [page]
    try:
        assert not index.leases.missing_physical_pages(tiles)
        # This placement uses four index tiles and one tile per scale plane.
        # Each newly mapped physical page still has only one full KV owner.
        owners, _ = arena.shrink_geometry(index.leases)
        assert missing and all(owners[physical] == 1 for physical in missing)
        loc = torch.tensor([row], device="cuda", dtype=torch.int64)
        k = torch.full((1, 1, 256), 6.0, device="cuda", dtype=torch.float16)
        v = -k
        kb, vb = full.k_buffer[0], full.v_buffer[0]
        ks, vs = full.k_scale_buffer[0], full.v_scale_buffer[0]
        native_fp8 = torch.cuda.get_device_capability() >= (8, 9)
        if native_fp8:
            full.quant_method.quantize_and_store(kb, vb, ks, vs, loc, k, v)
        else:
            # Packed +/-6 with distinct E4M3 scales also detects aliased planes.
            kb[row].fill_(0x77)
            vb[row].fill_(0xFF)
            ks[row].fill_(0x38)
            vs[row].fill_(0x30)
            v = v / 2
        for codes, scales, original in ((kb, ks, k), (vb, vs, v)):
            if not native_fp8 and importlib.metadata.version("sglang") == "1.0.1":
                # Both 1.0.1 kernels use fp8e4nv. Check the mapped bytes on Turing.
                assert torch.all(codes[row] == (0x77 if codes is kb else 0xFF))
                assert torch.all(scales[row] == (0x38 if scales is ks else 0x30))
            else:
                restored = full.quant_method.dequantize_kv_tensor(codes[row:row + 1], scales[row:row + 1], 0, k.dtype)
                torch.testing.assert_close(restored, original)
    finally:
        torch.cuda.synchronize()
        pages.kvcached_allocator.free([page])
    assert index.leases.missing_physical_pages(tiles)


if __name__ == "__main__":
    _start(sys.argv[1] if len(sys.argv) > 1 else "bf16")
