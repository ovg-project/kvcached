# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Exercise SGLang's process-wide autopatches in an isolated interpreter."""

import os
import sys
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


def check_sibling_reserve_before_first_allocation():
    # Native allocation IDs with a controlled ledger: one idle MLA mapping
    # can fund the index page only after both cached capacity views refresh.
    mla, index = Mock(), Mock()
    for backing in (mla, index):
        backing.live = set()
        backing.refs = {}
        backing.missing_physical_pages.side_effect = set
        backing._span.side_effect = lambda page, pool=backing: pool.missing_physical_pages({page})
    mla.available_pages.return_value = 2
    index.available_pages.return_value = 0
    mla.manager.page_allocator.get_num_reserved_pages.return_value = 1
    index.manager.page_allocator.get_num_reserved_pages.return_value = 0
    mla.manager.page_allocator.get_avail_physical_bytes.return_value = 0
    mla.manager.exact_recovery_quote.return_value = (0, [7], 0)
    mla.manager._memory_limit_page_bundle_bytes.return_value = 1
    index.manager.exact_recovery_quote.side_effect = lambda ids: (len(ids), [], 0)
    index.acquire.side_effect = lambda ids: (
        mla.manager.trim_selected_reserves.called and index.manager.invalidate_physical_capacity.called)
    allocator = DSAPagedTokenToKVPoolAllocator(128, 64, torch.bfloat16, "cpu", None,
                                               True, backing=mla, index_backing=index)
    with patch("kvcached.integration.sglang.dsa_allocator.monotonic", return_value=1):
        assert allocator.available_size() == 64
        index.manager.exact_recovery_quote.reset_mock()
        assert allocator.available_size() == 64
        index.manager.exact_recovery_quote.assert_not_called()
    assert allocator.alloc(64).tolist() == list(range(64, 128))
    assert not allocator._missed_prefix
    assert index.acquire.call_count == 1  # selective trim preceded the native claim
    mla.manager.trim_selected_reserves.assert_called_once_with([7])
    mla.manager.invalidate_physical_capacity.assert_called_once()
    index.manager.invalidate_physical_capacity.assert_called_once()
    allocator.clear()
    index.available_pages.return_value = 1
    mla.manager.page_allocator.get_avail_physical_bytes.return_value = 1
    mla.manager.trim_selected_reserves.reset_mock()
    assert allocator.available_size() == 128
    assert allocator.check_decode_capacity(num_tokens=128, tree_cache=None)
    mla.manager.trim_selected_reserves.assert_called_once_with([7])
    allocator._kvcached_release_decode_reservation()
    allocator.clear()
    with patch("kvcached.integration.sglang.dsa_allocator.monotonic", return_value=1):
        counts = allocator._kvcached_budget_counts()
        assert counts == (128,)
        index.manager.exact_recovery_quote.reset_mock()
        assert allocator._kvcached_budget_counts() == counts
        index.manager.exact_recovery_quote.assert_not_called()
    with allocator._kvcached_budget_context(counts):
        assert allocator.available_size() >= 100  # enough for the waiting prefill
        tree = Mock()
        tree.is_chunk_cache.return_value = False
        tree.token_to_kv_pool_allocator = allocator
        assert allocator.check_decode_capacity(num_tokens=128, tree_cache=tree)
        tree.evict_for_alloc.assert_not_called()
    allocator._kvcached_release_decode_reservation()
    allocator.clear()
    # Slack belongs to another ID. Even a fresh allocator with a positive
    # estimate must try a fundable trim after its first exact claim misses.
    index.available_pages.return_value = 2
    mla.manager.page_allocator.get_avail_physical_bytes.return_value = 0
    mla.manager.trim_selected_reserves.reset_mock()
    assert allocator.check_decode_capacity(num_tokens=64, tree_cache=None)
    mla.manager.trim_selected_reserves.assert_called_once_with([7])
    allocator._kvcached_release_decode_reservation()
    allocator.clear()
    # The MLA claim itself has already released its last reserve. Index-K's
    # cached zero must be invalidated even though no further trim is needed.
    mla.manager.page_allocator.get_num_reserved_pages.return_value = 0
    mla.manager.page_allocator.get_avail_physical_bytes.return_value = 1
    mla.manager.exact_recovery_quote.return_value = (0, [], 0)
    index.manager.invalidate_physical_capacity.reset_mock()
    index.acquire.side_effect = lambda ids: index.manager.invalidate_physical_capacity.called
    mla.manager.trim_selected_reserves.reset_mock()
    assert allocator.alloc(64).tolist() == list(range(64, 128))
    mla.manager.trim_selected_reserves.assert_not_called()

    # Aggregate slack lives behind an expensive free-list head. Admit the
    # first placement attempt so coordinated rollback can reorder every rank.
    allocator = DSAPagedTokenToKVPoolAllocator(256, 64, torch.bfloat16, "cpu", None,
                                               True, backing=mla, index_backing=index)
    mla.manager.page_allocator.get_num_reserved_pages.return_value = 1
    mla.manager.exact_recovery_quote.side_effect = lambda ids: None if ids else (0, [], 0)
    mla.missing_physical_pages.side_effect = lambda pages: {17} if 1 in pages else set()
    index.missing_physical_pages.side_effect = lambda pages: set()
    mla.physical_demand.return_value = index.physical_demand.return_value = 0
    assert allocator._kvcached_budget_counts() == (128,)
    index.available_pages.return_value = 1
    with patch("kvcached.integration.sglang.dsa_allocator.monotonic", return_value=2):
        assert allocator._kvcached_budget_counts() == (64,)
        expected = [(mla.manager, 1), (index.manager, 0)]
        assert allocator._kvcached_backing_demand(2) == expected
        mla.missing_physical_pages.reset_mock()
        assert allocator._kvcached_backing_demand(2) == expected
        mla.missing_physical_pages.assert_not_called()
    allocator._kvcached_invalidate_token_capacity()
    mla.manager.exact_recovery_quote.reset_mock()
    assert allocator.check_decode_capacity(num_tokens=0, tree_cache=None)
    mla.manager.exact_recovery_quote.assert_not_called()

    # Native frees prepend 3 ahead of 1 and 2. With zero raw index room,
    # the existing coordinated rollback can sort to a fundable two-page run.
    for staged in (False, True):
        allocator = DSAPagedTokenToKVPoolAllocator(320, 64, torch.bfloat16, "cpu", None,
                                                   staged, backing=mla, index_backing=index)
        mla.acquire.side_effect = lambda ids: mla.live.update(ids) or True
        mla.release.side_effect = mla.live.difference_update
        index.acquire.side_effect = lambda ids: True
        ids = allocator.alloc(256)
        with patch("torch.cuda.synchronize"):
            allocator.free(ids[:128])
            allocator.free(ids[128:192])
        mla.missing_physical_pages.side_effect = lambda ids: {17} if {3, 4, 5} & ids else set()
        mla.manager.exact_recovery_quote.side_effect = lambda ids: None if ids else (0, [7], 0)
        mla.manager.page_allocator.get_avail_physical_bytes.return_value = 0
        index.missing_physical_pages.side_effect = lambda ids: {8} if ids else set()
        index.available_pages.return_value = 0
        original = allocator.get_all_free_pages().tolist()
        assert original[0] in (3, 5)
        assert allocator._kvcached_budget_counts() == (0,)
        admission = ("request", 100)
        with patch("kvcached.integration.sglang.dsa_allocator.monotonic", return_value=1):
            allocator._kvcached_invalidate_token_capacity()
            assert allocator._kvcached_budget_counts() == (0,)
            assert allocator._kvcached_prefill_order(admission) == "changed"
            restore = allocator._kvcached_stage_prefill_order(admission)
            assert allocator._kvcached_budget_counts() == (128,)
            restore()
            assert allocator._kvcached_budget_counts() == (0,)
            assert allocator._kvcached_prefill_order(admission) == "ready"
            assert allocator._kvcached_prefill_order(("another", 100)) == "changed"
            restore(no_gain=True)
            assert allocator._kvcached_prefill_order(("another", 100)) == "ready"
            assert allocator._kvcached_prefill_order(("another", 128)) == "changed"
        assert allocator.get_all_free_pages().tolist() == original
        with patch("kvcached.integration.sglang.dsa_allocator.monotonic", return_value=1):
            counts = allocator._kvcached_budget_counts()
            old_admission = ("same request", counts)
            trial = allocator._kvcached_stage_prefill_order(old_admission)
            previous = trial(after_native=True)
            allocator._kvcached_invalidate_token_capacity()
            assert allocator._kvcached_budget_counts() == counts
            allocator._kvcached_keep_prefill_rejection(previous, old_admission, counts)
            assert allocator._kvcached_prefill_order(old_admission) == "ready"
        restore = allocator._kvcached_stage_prefill_order(admission)
        assert allocator._kvcached_prefill_order(admission) == "ready"
        assert allocator._kvcached_budget_counts() == (128,)
        rows = [{"context": 32, "tokens": 96}, {"context": 0, "tokens": 128}]
        assert allocator._kvcached_prefill_funding({"rows": rows}, None) == (1, None)
        tree = Mock()
        tree.is_chunk_cache.return_value = False
        tree.evictable_size.return_value = 64
        assert allocator._kvcached_prefill_funding({"rows": rows}, tree) == (1, 1)
        large = [{"context": 0, "tokens": 192}, *rows]
        assert allocator._kvcached_prefill_funding({"rows": large}, tree) == (0, 1)
        tree.evict_for_alloc.assert_not_called()  # native allocation owns eviction after selection
        # A ready peer can enter a collective trial with an empty staging list.
        peer_restore = allocator._kvcached_stage_prefill_order(admission) if staged else None
        with patch("torch.cuda.synchronize"):
            allocator.free(ids[192:])  # unlocked radix leaf, evicted during actual prepare
        if peer_restore:
            peer_restore(after_native=True)
            assert allocator.num_staged_pages == 1
        restore(after_native=True)
        assert allocator.get_all_free_pages().tolist() == original + [4]
        if staged:
            allocator._kvcached_stage_prefill_order(admission)
            mla.manager.trim_selected_reserves.reset_mock()
            index.acquire.side_effect = lambda ids: mla.manager.trim_selected_reserves.called
            index.acquire.reset_mock()
            assert allocator.alloc(64) is not None and index.acquire.call_count == 1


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


def check_pool(model_type):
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
    hf = SimpleNamespace(model_type=model_type, index_topk=2048, index_head_dim=128)
    if model_type == "deepseek_v32":
        hf.architectures = ["DeepseekV32ForCausalLM"]
        index_layers = 4
    else:
        hf.architectures = ["GlmMoeDsaForCausalLM"]
        hf.indexer_types = ["full", "full", "full", "shared"]
        index_layers = 3
    config.model_config = SimpleNamespace(hf_config=hf, hf_text_config=hf,
                                          kv_lora_rank=512, qk_rope_head_dim=64, vocab_size=98304,
                                          is_multimodal=False)
    config.layer_info = SimpleNamespace(start_layer=0, end_layer=4, num_effective_layers=4)
    config.spec_algorithm = SpeculativeAlgorithm.NONE
    config.is_draft_worker = config.is_hybrid_swa = False
    config.page_size, config.kv_cache_dtype, config.device = 64, torch.bfloat16, "cuda:0"
    config.gpu_id, config.mambaish_config, config.post_capture_kv_active = 0, None, False
    size = 32768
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
            index = pool._kvcached_dsa_index_backing
            assert index is not None and len(index.buffers) == index_layers
            assert [tuple(buf.shape) for buf in pool.index_key_cache.buffer] == [
                (513 if layer < index_layers else 0, 8448) for layer in range(4)]
            logical_bytes = sum(buf.numel() for buf in pool.index_key_cache.buffer)
            bundle = index.manager._memory_limit_page_bundle_bytes()
            assert index.manager.occupied_pages() == 1 and bundle < logical_bytes
            alloc = config._build_token_to_kv_pool_allocator(
                sizes=SimpleNamespace(max_total_num_tokens=size), token_to_kv_pool=pool,
                is_dsv4_model=False, req_to_token_pool=None, token_to_kv_pool_allocator=None,
            )
            assert isinstance(alloc, DSAPagedTokenToKVPoolAllocator)
            check_sibling_reserve_before_first_allocation()
            # Native IDs 248 and 249 cross the first index-K physical boundary.
            prefix = alloc.alloc(64)
            pool.index_key_cache.buffer[0][1].fill_(91)
            pool.kv_buffer[0][prefix] = 45
            assert index.manager.resize(index.physical_page_bytes)
            free_before = alloc.get_all_free_pages().clone()
            assert alloc.alloc(249 * 64) is None
            assert backing.live == index.live == {1}
            assert torch.equal(free_before, alloc.get_all_free_pages())
            assert index.manager.resize(index.manager.mem_size)
            more = alloc.alloc(249 * 64)
            assert more is not None and backing.live == index.live
            assert index.manager.occupied_pages() == 2
            index_rows = more[::64] // 64
            saved_ptrs = [buf.data_ptr() for buf in pool.index_key_cache.buffer]
            assert torch.count_nonzero(pool.index_key_cache.buffer[1][index_rows]).item() == 0
            # Two native rows span a VMM boundary. Read them through SGLang's
            # Triton accessors, which address key bytes and FP32 scales separately.
            boundary = index_rows[-3:-1].contiguous()
            assert boundary.tolist() == [248, 249]
            keys = torch.arange(128 * 128, device=pool.device).remainder(251).byte().view(128, 128)
            scales = torch.arange(128, dtype=torch.float32, device=pool.device).add_(0.5).view(128, 1)
            buf = pool.get_index_k_with_scale_buffer(1)
            buf[boundary, :64 * 128] = keys.view(2, -1)
            buf[boundary, 64 * 128:] = scales.view(torch.uint8).view(2, -1)
            assert torch.equal(pool.get_index_k_continuous(1, 128, boundary), keys)
            assert torch.equal(pool.get_index_k_scale_continuous(1, 128, boundary), scales.view(torch.uint8))
            last_index = pool.index_key_cache.buffer[index_layers - 1]
            last_index[index_rows] = 83
            saved = pool.get_cpu_copy(more)
            last_index[index_rows] = 7
            pool.load_cpu_copy(saved, more)
            assert torch.all(last_index[index_rows] == 83).item()
            alloc.free(more)
            assert backing.live == index.live == {1}
            assert torch.all(pool.index_key_cache.buffer[0][1] == 91).item()
            assert torch.all(pool.kv_buffer[0][prefix] == 45).item()
            assert saved_ptrs == [buf.data_ptr() for buf in pool.index_key_cache.buffer]
            alloc.free(prefix)
            alloc.clear()
            loc = alloc.alloc(2048)
            assert loc is not None and len(backing.live) == 32
            pool.kv_buffer[0][loc] = 45
            assert torch.all(pool.kv_buffer[0][loc] == 45).item()
            alloc.free(loc)
            assert not backing.live
            alloc.clear()
            check_page_retirement(pool, alloc)
            check_scheduler_capacity(config, args, pool, alloc)
            short = config._build_dsa_kv_pool(max_total_num_tokens=1024, max_running_requests=4)
            try:
                assert short._kvcached_dsa_index_backing is None
                assert [tuple(buf.shape) for buf in short.index_key_cache.buffer] == [
                    (17 if layer < index_layers else 0, 8448) for layer in range(4)]
                assert not torch.count_nonzero(short.get_index_k_with_scale_buffer(0)).item()
            finally:
                assert short._kvcached_dsa_mla_backing.manager.shutdown()
            with patch.object(hf, "index_kpool", 2, create=True):
                pooled = config._build_dsa_kv_pool(max_total_num_tokens=1024, max_running_requests=4)
                try:
                    assert pooled.index_kpool == 2
                    assert getattr(pooled, "_kvcached_dsa_index_backing", None) is None
                    assert pooled.index_key_cache.buffer[0].shape[0] > 0
                finally:
                    assert pooled._kvcached_dsa_mla_backing.manager.shutdown()
        finally:
            if backing is not None:
                index = getattr(pool, "_kvcached_dsa_index_backing", None)
                if index is not None:
                    assert index.manager.shutdown()
                assert backing.manager.shutdown()
            assert interfaces.shutdown_kvcached()
            parallel_state.destroy_model_parallel()
            parallel_state.destroy_distributed_environment()


if __name__ == "__main__":
    check_pool(sys.argv[1] if len(sys.argv) > 1 else "glm_moe_dsa")
