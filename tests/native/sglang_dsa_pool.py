# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Exercise SGLang's process-wide autopatches in an isolated interpreter."""

import os
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from kvcached.integration.sglang import autopatch, interfaces  # noqa: F401

# isort: split
# Import after installing the same late-import hooks as the SGLang server.
from sglang.srt.distributed import parallel_state
from sglang.srt.managers import schedule_batch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.registry import default_radix_cache_factory
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from kvcached.integration.sglang.dsa_allocator import DSAPagedTokenToKVPoolAllocator
from kvcached.integration.sglang.patches import (
    SGLangPrefillCapacityMiss,
    _sglang_begin_preemption,
    _sglang_end_preemption,
)


def check_page_retirement(pool, allocator):
    manager = allocator.backing.manager
    reader = torch.cuda.Stream()
    tokens = 4096
    loc = allocator.alloc(tokens)
    for reset in (False, True):
        assert loc is not None
        row = loc[-1].item()
        value = pool.kv_buffer[0][row]
        value.fill_(45)
        saved = torch.empty_like(value)
        occupied = manager.occupied_pages()
        reserved = manager.page_allocator.get_num_reserved_pages()
        reader.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(reader):
            torch.cuda._sleep(10_000_000)
            saved.copy_(value)
            done = reader.record_event()
        with patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected device wait")):
            if reset:
                allocator.clear()
            else:
                allocator.free(loc)
        released = occupied - manager.occupied_pages()
        assert released > 0
        retained = manager.page_allocator.get_num_reserved_pages() - reserved
        print(f"DSA {'clear' if reset else 'free'}: released={released}, retained={retained}")
        if int(os.environ.get("KVCACHED_MAX_RESERVED_PAGES", "10")) == 0:
            assert retained == 0
            assert done.query()  # Actual unmap waits for the outstanding reader.
        else:
            assert retained == released
        torch.cuda.current_stream().wait_event(done)
        allocator.merge_and_sort_free()
        reused = allocator.alloc(tokens)
        assert reused is not None and torch.equal(loc, reused)
        pool.kv_buffer[0][row].fill_(17)
        assert torch.all(saved == 45).item()
        loc = reused
    allocator.free(loc)
    allocator.clear()


def check_scheduler_capacity(config, args, pool, allocator):
    rows = ReqToTokenPool(4, 8192, "cuda", enable_memory_saver=False)
    tree = default_radix_cache_factory(SimpleNamespace(
        server_args=args, params=CacheInitParams(False, rows, allocator, 64),
        disable_radix_cache=False, effective_chunked_prefill_size=None,
        is_hybrid_swa=False, is_hybrid_ssm=False, enable_hierarchical_cache=False))
    manager = allocator.backing.manager
    # A priority request can retract a batch, but must preserve the last request.
    live = allocator.alloc(64)
    scheduler = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    _sglang_begin_preemption(scheduler, 1)
    try:
        assert not allocator.check_decode_capacity(num_tokens=64, tree_cache=tree,
                                                   requests=[object(), object()])
        assert allocator.check_decode_capacity(num_tokens=64, tree_cache=tree, requests=[object()])
    finally:
        _sglang_end_preemption()
        allocator._kvcached_release_decode_reservation()
        allocator.free(live)
    for case in ("decode", "shrink", "prefill", "retry"):
        allocator.clear()
        assert manager.resize(manager.mem_size)
        live = allocator.alloc(64)
        pool.kv_buffer[0][live] = 17
        if case == "decode":
            # Return three fundable IDs behind IDs that need a new mapping.
            # Aggregate bytes fit one more token page, but its exact ID cannot.
            region = allocator.alloc(41 * 64)
            retained = region[3 * 64:26 * 64]
            allocator.free(region[:3 * 64])
            allocator.free(region[26 * 64:])
        elif case == "shrink":
            retained = allocator.alloc(26 * 64)
            # The oldest leaf occupies two physical pages. Shrinking takes
            # both on eviction. The second leaf shares page zero with live KV.
            older = allocator.alloc(57 * 64)
            tree.insert(InsertParams(key=RadixKey(array("q", range(20000, 20000 + len(older)))),
                                     value=older))
        else:
            retained = allocator.alloc(26 * 64)
        retained_tokens = len(retained)
        resized = manager.resize(allocator.backing.physical_page_bytes)
        assert resized or (case == "shrink" and manager.in_shrink)
        tree.insert(InsertParams(key=RadixKey(array("q", range(retained_tokens))), value=retained))
        length = 4096 if case == "retry" else 64
        req = schedule_batch.Req(case, "", array("q", range(10000, 10000 + length)), SamplingParams(max_new_tokens=1))
        batch = schedule_batch.ScheduleBatch.init_new(
            [req], rows, allocator, tree, config.model_config, False, SpeculativeAlgorithm.NONE)
        if case in ("decode", "shrink"):
            req.kv.kv_committed_len = 64
            assert batch.check_decode_mem()
            seq = torch.tensor([65])
            loc = allocator.alloc_decode(seq.cuda(), seq, live[-1:])
        else:
            req.prefix_indices = torch.empty(0, device="cuda", dtype=torch.int64)
            batch.prefix_lens, batch.extend_lens, batch.extend_num_tokens = [0], [length], length
            batch.seq_lens_cpu = torch.tensor([length])
            batch.seq_lens = batch.seq_lens_cpu.cuda()
            if case == "retry":
                available_rows = rows.available_size()
                try:
                    schedule_batch.alloc_for_extend(batch)
                except SGLangPrefillCapacityMiss:
                    assert rows.available_size() == available_rows and not req.kv.holds_kv
                else:
                    raise AssertionError("Expected a retryable prefill capacity miss")
                assert allocator.backing.live == {int(live[0]) // 64}
                assert manager.resize(manager.mem_size)
            loc, _, _ = schedule_batch.alloc_for_extend(batch)
            rows.free(req)
        assert loc is not None
        assert tree.full_evictable_size() == 0
        assert torch.all(pool.kv_buffer[0][live] == 17).item()
        allocator.free(loc)
        allocator.free(live)
        assert not allocator.backing.live


def check_pool():
    args = ServerArgs(model_path="unused-fixed-budget-native-factory")
    args.cuda_graph_config = CudaGraphConfig(prefill=PhaseConfig(backend="disabled"))
    args.page_size = 64
    args.mem_fraction_static = 0.8
    args.disaggregation_mode = "null"
    args.enable_memory_saver = False
    with patch.object(ServerArgs, "resolve_once", lambda self: None):
        set_global_server_args_for_scheduler(args)
    # Model profiling and weights are outside this fixed-capacity boundary.
    config = object.__new__(KVCacheConfigurator)
    hf = SimpleNamespace(model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLM"],
                         index_topk=2048, index_head_dim=128,
                         indexer_types=["full", "full", "full", "shared"])
    config.model_config = SimpleNamespace(hf_config=hf, hf_text_config=hf,
                                          kv_lora_rank=512, qk_rope_head_dim=64, vocab_size=98304,
                                          is_multimodal=False)
    config.layer_info = SimpleNamespace(start_layer=0, end_layer=4, num_effective_layers=4)
    config.spec_algorithm = SpeculativeAlgorithm.NONE
    config.is_draft_worker = config.is_hybrid_swa = False
    config.page_size, config.kv_cache_dtype, config.device = 64, torch.bfloat16, "cuda:0"
    config.gpu_id, config.mambaish_config, config.post_capture_kv_active = 0, None, False
    size = 8192
    with TemporaryDirectory() as directory:
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="gloo",
            distributed_init_method=(Path(directory) / "rendezvous").as_uri(),
        )
        parallel_state.initialize_model_parallel(backend="gloo")
        backing = None
        try:
            with (patch.dict(os.environ, KVCACHED_CONTIGUOUS_LAYOUT="true"),
                  patch("sglang.srt.mem_cache.kv_cache_configurator.get_available_gpu_memory",
                        return_value=1.5) as read_free):
                assert config._profile_available_bytes(0) == 3 * (1 << 29)
                read_free.assert_called_once()
            pool = config._build_dsa_kv_pool(max_total_num_tokens=size, max_running_requests=4)
            backing = pool._kvcached_dsa_mla_backing
            assert type(pool) is DSATokenToKVPool
            assert [not buf.shape[0] for buf in pool.index_key_cache.buffer] == [
                False, False, False, True]
            alloc = config._build_token_to_kv_pool_allocator(
                sizes=SimpleNamespace(max_total_num_tokens=size), token_to_kv_pool=pool,
                is_dsv4_model=False, req_to_token_pool=None, token_to_kv_pool_allocator=None,
            )
            assert isinstance(alloc, DSAPagedTokenToKVPoolAllocator)
            loc = alloc.alloc(2048)
            assert loc is not None and len(backing.live) == 32
            pool.kv_buffer[0][loc] = 45
            assert torch.all(pool.kv_buffer[0][loc] == 45).item()
            alloc.free(loc)
            assert not backing.live
            alloc.clear()
            check_page_retirement(pool, alloc)
            check_scheduler_capacity(config, args, pool, alloc)
        finally:
            if backing is not None:
                assert backing.manager.shutdown()
            assert interfaces.shutdown_kvcached()
            parallel_state.destroy_model_parallel()
            parallel_state.destroy_distributed_environment()


if __name__ == "__main__":
    check_pool()
