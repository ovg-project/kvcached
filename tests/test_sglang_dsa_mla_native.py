# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Standard resident DSA storage, using SGLang's page IDs and CPU-copy path."""

import gc
import importlib.metadata

import pytest
from test_vmm_transaction import _compiled_vmm_ops


@pytest.mark.parametrize("elastic", [False, True], ids=["native", "elastic-mla"])
@pytest.mark.parametrize("shared", [False, True], ids=["all-index", "shared-topk"])
@pytest.mark.parametrize("layout", ["bf16", "raw-fp8", "scaled-fp8"])
def test_dsa_pool_storage(monkeypatch, elastic, shared, layout):
    _compiled_vmm_ops()
    pytest.importorskip("sglang")
    if importlib.metadata.version("sglang") != "0.5.20":
        pytest.skip("Pinned native pool and CPU-copy API")
    import torch
    if torch.version.hip:
        pytest.skip("This fixture exercises CUDA's 64-token DSA page layout")
    from sglang.srt import runtime_context
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    from kvcached import kv_cache_manager
    from kvcached.integration.sglang import interfaces
    from kvcached.integration.sglang.dsa_backing import create_dsa_mla_backing

    args = ServerArgs(model_path="unused-native-pool-fixture")
    args.cuda_graph_config = CudaGraphConfig(prefill=PhaseConfig(backend="disabled"))
    monkeypatch.setattr(ServerArgs, "resolve_once", lambda self: None)
    parallel = runtime_context.ParallelContext()
    monkeypatch.setattr(runtime_context, "_PARALLEL", parallel)
    monkeypatch.setattr(runtime_context, "_CONTEXT", runtime_context.RuntimeContext(parallel=parallel))
    set_global_server_args_for_scheduler(args)
    monkeypatch.setattr(interfaces, "_contiguous_layout", False)
    monkeypatch.setattr(kv_cache_manager, "CONTIGUOUS_LAYOUT", False)
    monkeypatch.setattr(kv_cache_manager, "PAGE_PREALLOC_ENABLED", False)
    monkeypatch.setattr(interfaces, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    size, page_size, layers = 32768, 64, 8
    # First eight local layers of GLM-5.2/5.3; shared layers retain MLA.
    skip = [False, False, False, True, True, True, False, True] if shared else [False] * layers
    dtype = torch.bfloat16 if layout == "bf16" else torch.float8_e4m3fn
    cache_dim = 656 if layout == "scaled-fp8" else 576
    device = "cuda:0"
    backing = None

    class MainMLAPool(DSATokenToKVPool):
        def _create_buffers(self):
            nonlocal backing
            self.kv_buffer, backing = create_dsa_mla_backing(
                size=self.size, page_size=self.page_size, cache_dim=self.kv_cache_dim,
                store_dtype=self.store_dtype, layers=self.layer_num, device=self.device,
                group_id=31001,
            )

    def free_hbm():
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(device)[0]

    # Initialize CUDA before taking the device-wide free memory sample.
    torch.empty(1, device=device)
    baseline = free_hbm()
    try:
        if elastic:
            interfaces.init_kvcached(device=device)
        cls = MainMLAPool if elastic else DSATokenToKVPool
        pool = cls(
            size=size, page_size=page_size, kv_lora_rank=512, dtype=dtype,
            qk_rope_head_dim=64, layer_num=layers, device=device, index_head_dim=128,
            enable_memory_saver=False, kv_cache_dim=cache_dim, skip_topk_layers=skip,
        )
        assert (backing is not None) == elastic
        allocator = PagedTokenToKVPoolAllocator(size, page_size, dtype, device, pool, False)
        idle = free_hbm()
        pointers = [buf.data_ptr() for buf in pool.kv_buffer]
        for buf in pool.kv_buffer:
            assert buf.is_contiguous() and tuple(buf.shape) == (size + page_size, 1, cache_dim)
            assert torch.count_nonzero(buf[:page_size]).item() == 0
        assert [buf.shape[0] == 0 for buf in pool.index_key_cache.buffer] == skip

        # Cross several physical-page boundaries and keep the first prefix page live.
        loc = allocator.alloc(size // 4)
        assert loc is not None
        pages = loc[::page_size] // page_size
        ids = set(pages.tolist())
        if backing:
            assert backing.acquire(ids)
        for i, (mla, index) in enumerate(zip(pool.kv_buffer, pool.index_key_cache.buffer)):
            mla[loc] = 11 + i
            if not skip[i]:
                index[pages] = 33 + i
        active = free_hbm()
        saved = pool.get_cpu_copy(loc)
        assert len(saved["kv"]) == len(saved["index_k"]) == layers
        for i, (mla, index) in enumerate(zip(pool.kv_buffer, pool.index_key_cache.buffer)):
            mla[loc] = 0
            if not skip[i]:
                index[pages] = 0
        pool.load_cpu_copy(saved, loc)
        for i, (mla, index) in enumerate(zip(pool.kv_buffer, pool.index_key_cache.buffer)):
            assert torch.all(mla[loc] == 11 + i).item()
            if not skip[i]:
                assert torch.all(index[pages] == 33 + i).item()
        allocator.free(loc[page_size:])
        if backing:
            backing.release(ids - {pages[0].item()})
        for i, mla in enumerate(pool.kv_buffer):
            assert torch.all(mla[loc[:page_size]] == 11 + i).item()
        retired_prefix = free_hbm()
        if backing:
            # The manager's real quota leaves only the physical page holding
            # padding and the first prefix page. Retry the same native IDs.
            assert backing.manager.resize(backing.physical_page_bytes)
            assert not backing.acquire(ids)
            assert backing.live == {pages[0].item()}
            for i, mla in enumerate(pool.kv_buffer):
                assert torch.all(mla[loc[:page_size]] == 11 + i).item()
            assert backing.manager.resize(backing.manager.mem_size)
            assert backing.acquire(ids)
            backing.release(ids - {pages[0].item()})
        allocator.free(loc[:page_size])
        if backing:
            backing.release({pages[0].item()})
            assert not backing.live and not backing.refs
        if backing:
            backing.manager.trim()
        trimmed = free_hbm()
        assert pointers == [buf.data_ptr() for buf in pool.kv_buffer]
        print(f"HBM delta MiB (create, 8192 live, 64 retained, after trim): "
              f"{[(baseline - v) // 1024**2 for v in (idle, active, retired_prefix, trimmed)]}")
    finally:
        if backing is not None:
            assert backing.manager.shutdown()
        if elastic:
            assert interfaces.shutdown_kvcached()


def test_dsa_subpage_pool_preserves_native_extent(monkeypatch):
    _compiled_vmm_ops()
    import torch

    from kvcached import kv_cache_manager
    from kvcached.integration.sglang import interfaces
    from kvcached.integration.sglang.dsa_backing import create_dsa_mla_backing

    monkeypatch.setattr(interfaces, "_contiguous_layout", False)
    monkeypatch.setattr(kv_cache_manager, "CONTIGUOUS_LAYOUT", False)
    monkeypatch.setattr(kv_cache_manager, "PAGE_PREALLOC_ENABLED", False)
    monkeypatch.setattr(interfaces, "PAGE_SIZE", 2 * 1024**2)
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    backing = None
    try:
        interfaces.init_kvcached(device="cuda:0")
        views, backing = create_dsa_mla_backing(
            size=1024, page_size=64, cache_dim=576, store_dtype=torch.bfloat16,
            layers=1, device="hip:0", group_id=31002,
        )
        assert views[0].shape == (1088, 1, 576)
        assert torch.count_nonzero(views[0][:64]).item() == 0
        assert backing.acquire({16}) and not backing.refs
        views[0][-1].fill_(23)
        assert torch.all(views[0][-1] == 23).item()
        backing.release({16})
        assert not backing.live
    finally:
        if backing is not None:
            assert backing.manager.shutdown()
        assert interfaces.shutdown_kvcached()
