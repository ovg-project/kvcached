# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Standard resident DSA storage, using SGLang's page IDs and CPU-copy path."""

import gc
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_vmm_transaction import _compiled_vmm_ops


@pytest.mark.parametrize("model_type,reserve", [("glm_moe_dsa", 0), ("glm_moe_dsa", 10), ("deepseek_v32", 0)],
                         ids=["unmap", "retain", "deepseek-v32"])
def test_resident_dsa_native_builder(model_type, reserve):
    _compiled_vmm_ops()
    import torch

    pytest.importorskip("sglang")
    if torch.version.hip or importlib.metadata.version("sglang") != "0.5.20":
        pytest.skip("Requires the released SGLang 0.5.20 CUDA DSA builder")
    env = dict(os.environ, ENABLE_KVCACHED="true", KVCACHED_AUTOPATCH="true",
               KVCACHED_PAGE_SIZE_MB="2", KVCACHED_MIN_RESERVED_PAGES="0",
               KVCACHED_MAX_RESERVED_PAGES=str(reserve),
               KVCACHED_PAGE_PREALLOC_ENABLED="false", KVCACHED_IPC_NAME=f"dsa_native_{os.getpid()}")
    env.pop("KVCACHED_CONTIGUOUS_LAYOUT", None)
    subprocess.run([sys.executable, str(Path(__file__).parent / "native/sglang_dsa_pool.py"), model_type],
                   env=env, check=True, timeout=120)


def test_dsa_paired_rank_rollback():
    _compiled_vmm_ops()
    import torch

    pytest.importorskip("sglang")
    if torch.version.hip or importlib.metadata.version("sglang") != "0.5.20":
        pytest.skip("Requires the released SGLang 0.5.20 CUDA index cache")
    env = dict(os.environ, KVCACHED_CONTIGUOUS_LAYOUT="false", KVCACHED_PAGE_SIZE_MB="2",
               KVCACHED_PAGE_PREALLOC_ENABLED="false", GLOO_SOCKET_IFNAME="lo")
    subprocess.run([sys.executable, str(Path(__file__).parent / "native/sglang_dsa_index_ranks.py")],
                   env=env, check=True, timeout=150)


def test_native_allocator_over_the_dsa_mla_manager():
    _compiled_vmm_ops()
    import torch

    pytest.importorskip("sglang")
    from kvcached.integration.sglang import SGLANG_1X_RANGE
    from kvcached.integration.version_utils import VersionRange

    if torch.version.hip or not VersionRange(SGLANG_1X_RANGE).contains(importlib.metadata.version("sglang")):
        pytest.skip("Requires SGLang 1.x on CUDA")
    root = Path(__file__).parents[1]
    env = dict(os.environ, KVCACHED_CONTIGUOUS_LAYOUT="false", KVCACHED_PAGE_SIZE_MB="2",
               KVCACHED_PAGE_PREALLOC_ENABLED="false",
               PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))
    subprocess.run([sys.executable, str(root / "tests/native/sglang_dsa_native_allocator.py")],
                   env=env, check=True, timeout=150)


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
    from kvcached.integration.sglang.dsa_allocator import DSAPagedTokenToKVPoolAllocator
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
            interfaces.init_kvcached(device=device, async_sched=True)
        cls = MainMLAPool if elastic else DSATokenToKVPool
        pool = cls(
            size=size, page_size=page_size, kv_lora_rank=512, dtype=dtype,
            qk_rope_head_dim=64, layer_num=layers, device=device, index_head_dim=128,
            enable_memory_saver=False, kv_cache_dim=cache_dim, skip_topk_layers=skip,
        )
        assert (backing is not None) == elastic
        allocator_args = (size, page_size, dtype, device, pool, shared)
        allocator = (DSAPagedTokenToKVPoolAllocator(*allocator_args, backing=backing)
                     if elastic else PagedTokenToKVPoolAllocator(*allocator_args))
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
            assert backing.live == ids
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
        allocator.free_group_begin()
        allocator.free_page_ids(pages[1:])
        if backing:
            assert backing.live == ids
        allocator.free_group_end()
        for i, mla in enumerate(pool.kv_buffer):
            assert torch.all(mla[loc[:page_size]] == 11 + i).item()
        retired_prefix = free_hbm()
        if backing:
            # The manager's real quota leaves only the physical page holding
            # padding and the first prefix page. Retry the same native IDs.
            assert backing.manager.resize(backing.physical_page_bytes)
            free_before = allocator.get_all_free_pages().sort().values
            assert allocator.alloc(size // 4) is None
            capacity, = allocator._kvcached_budget_counts()
            assert 0 <= capacity < size // 4
            assert allocator.available_size() == capacity
            assert not allocator.check_decode_capacity(num_tokens=size // 4, tree_cache=None)
            assert torch.equal(allocator.get_all_free_pages().sort().values, free_before)
            assert backing.live == {pages[0].item()}
            for i, mla in enumerate(pool.kv_buffer):
                assert torch.all(mla[loc[:page_size]] == 11 + i).item()
            assert backing.manager.resize(backing.manager.mem_size)
            assert allocator.available_size() >= size // 4
            # A rejected preparation may have borrowed the retained prefix's
            # tail as well as allocating one new page. Roll back only the latter.
            prefix = torch.tensor([1])
            seq = prefix + page_size
            with allocator._kvcached_budget_context((3 * page_size,)):
                with allocator._kvcached_prepare_transaction() as prepared:
                    tentative = allocator.alloc_extend(
                        prefix.to(device), prefix, seq.to(device), seq, loc[:1], page_size)
                    assert tentative is not None and len(prepared.pages) == 1
                    assert allocator.available_size() == 2 * page_size
                prepared.rollback()
                assert allocator.available_size() == 3 * page_size
            assert backing.live == {pages[0].item()}
            assert not allocator.staged_pages
            assert torch.equal(allocator.free_pages, free_before)
            # Extend across one native page boundary. Decode once into the
            # existing tail, then into a new page after filling that tail.
            prefix = torch.tensor([page_size])
            seq = prefix + page_size - 1
            extension = allocator.alloc_extend(prefix.to(device), prefix, seq.to(device), seq,
                                               loc[page_size - 1:page_size], page_size - 1)
            assert extension is not None and len(backing.live) == 2
            seq += 1
            assert allocator.check_decode_capacity(num_tokens=page_size, tree_cache=None)
            tail = allocator.alloc_decode(seq.to(device), seq, extension[-1:])
            assert tail is not None and len(backing.live) == 2
            seq += 1
            assert allocator.check_decode_capacity(num_tokens=page_size, tree_cache=None)
            new_page = allocator.alloc_decode(seq.to(device), seq, tail)
            assert new_page is not None and len(backing.live) == 3
            allocator.free(torch.cat((extension, tail, new_page)))
        allocator.free(loc[:page_size])
        if backing:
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
        interfaces.init_kvcached(device="cuda:0", async_sched=True)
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
