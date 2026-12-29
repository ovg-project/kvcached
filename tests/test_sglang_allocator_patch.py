# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import inspect
import sys
import types
from typing import Any
from unittest.mock import Mock, call

import pytest

from kvcached.integration.sglang.patches import (
    ElasticAllocatorPatch,
    ElasticSWAAllocatorPatch,
)


class FakeTensor:
    def __init__(self, data=None, shape=None, dtype=None, device=None):
        self.data = data
        self.shape = shape
        self.dtype = dtype
        self.device = device

    def __len__(self):
        if self.shape:
            return self.shape[0]
        return len(self.data)


class FakeKVCachedAllocator:
    def __init__(self):
        self.alloc_calls = []
        self.packed_calls = []

    def available_size(self):
        return 100

    def alloc(self, num_pages):
        self.alloc_calls.append(num_pages)
        return list(range(num_pages))

    def alloc_packed(self, num_pages):
        self.packed_calls.append(num_pages)
        return list(range(num_pages))

class FakeKVCache:
    def __init__(self):
        self.kvcached_allocator = FakeKVCachedAllocator()


class FakeBaseTokenToKVPoolAllocator:
    def __init__(self, size, page_size, dtype, device, kvcache, *args, **kwargs):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self.kvcache = kvcache
        self._kvcache = kvcache
        self.is_not_in_free_group = True
        self.free_group = []


class FakeTritonKernel:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []
        self.arg_names = tuple(inspect.signature(fn).parameters)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if args:
                inspect.signature(self.fn).bind(*args, **kwargs)
                self.calls.append({"grid": grid, "args": args, "kwargs": kwargs})
                return
            expected_names = tuple(inspect.signature(self.fn).parameters)
            if set(kwargs) != set(expected_names):
                missing = set(expected_names) - set(kwargs)
                unexpected = set(kwargs) - set(expected_names)
                raise AssertionError(
                    f"kernel kwargs mismatch: missing={missing}, unexpected={unexpected}"
                )
            self.calls.append({"grid": grid, "kwargs": kwargs})

        return launch


class FakeKernelFn:
    def __init__(self, parameter_names):
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in parameter_names
            ]
        )

    def __call__(self, *args, **kwargs):
        pass


def _install_fake_torch(monkeypatch):
    torch: Any = types.ModuleType("torch")
    torch.Tensor = FakeTensor
    torch.int64 = "int64"

    def empty(shape, dtype=None, device=None):
        return FakeTensor(shape=shape, dtype=dtype, device=device)

    def tensor(data, dtype=None, device=None):
        return FakeTensor(data=list(data), shape=(len(data),), dtype=dtype, device=device)

    torch.empty = empty
    torch.tensor = tensor
    monkeypatch.setitem(sys.modules, "torch", torch)


def _install_fake_sglang_utils(monkeypatch, *, fixed_scan=False, new_pages=0):
    sglang: Any = types.ModuleType("sglang")
    srt: Any = types.ModuleType("sglang.srt")
    utils: Any = types.ModuleType("sglang.srt.utils")

    def next_power_of_2(value):
        return 1 << (value - 1).bit_length()

    page_utils = types.ModuleType("sglang.srt.mem_cache.utils") if fixed_scan else utils
    setattr(page_utils, "get_num_new_pages", lambda **kwargs: new_pages)
    if fixed_scan:
        monkeypatch.setitem(sys.modules, page_utils.__name__, page_utils)
    utils.next_power_of_2 = next_power_of_2
    sglang.srt = srt
    srt.utils = utils

    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", utils)


def _make_allocator_module(monkeypatch, alloc_extend_kernel):
    alloc_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator")
    alloc_mod.BaseTokenToKVPoolAllocator = FakeBaseTokenToKVPoolAllocator
    _install_allocator_kernel_module(
        monkeypatch, "sglang.kernels.ops.memory.allocator", alloc_extend_kernel)
    return alloc_mod


def _install_allocator_kernel_module(monkeypatch, module_name, alloc_extend_kernel):
    allocator_kernels: Any = types.ModuleType(module_name)
    allocator_kernels.alloc_extend_kernel = alloc_extend_kernel
    allocator_kernels.alloc_decode_kernel = FakeTritonKernel(
        FakeKernelFn(
            (
                "seq_lens_ptr",
                "last_loc_ptr",
                "free_page_ptr",
                "out_indices",
                "bs_upper",
                "page_size",
            )
        )
    )

    parent_name, child_name = module_name.rsplit(".", 1)
    parent: Any = types.ModuleType(parent_name)
    setattr(parent, child_name, allocator_kernels)
    monkeypatch.setitem(sys.modules, parent_name, parent)
    monkeypatch.setitem(sys.modules, module_name, allocator_kernels)


def test_token_allocator_recovers_after_allocation_miss(monkeypatch):
    _install_fake_torch(monkeypatch)
    alloc_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator")
    alloc_mod.BaseTokenToKVPoolAllocator = FakeBaseTokenToKVPoolAllocator
    assert ElasticAllocatorPatch().inject_elastic_allocator(alloc_mod) is True

    kv_cache = FakeKVCache()
    alloc = Mock(side_effect=[None, [3, 5], []])
    monkeypatch.setattr(kv_cache.kvcached_allocator, "alloc", alloc)
    allocator = alloc_mod.ElasticTokenToKVPoolAllocator(
        size=16, dtype=object(), device="cuda:0", kvcache=kv_cache
    )

    assert allocator.alloc(2) is None

    indices = allocator.alloc(2)
    assert isinstance(indices, FakeTensor)
    assert indices.data == [3, 5]
    assert indices.dtype == "int64"
    assert indices.device == "cuda:0"

    empty = allocator.alloc(0)
    assert isinstance(empty, FakeTensor)
    assert empty.data == []
    assert empty.dtype == "int64"
    assert empty.device == "cuda:0"
    assert alloc.call_args_list == [call(2), call(2), call(0)]


@pytest.mark.parametrize(
    "module_name",
    [
        "sglang.kernels.ops.memory.allocator",
        "sglang.srt.mem_cache.triton_ops.allocator",
    ],
    ids=["sglang-0.5.16+", "sglang-0.5.15-and-earlier"],
)
def test_paged_allocator_resolves_versioned_kernel_module(monkeypatch, module_name):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch)
    alloc_extend_kernel = FakeTritonKernel(
        FakeKernelFn(
            (
                "pre_lens_ptr",
                "seq_lens_ptr",
                "last_loc_ptr",
                "free_page_ptr",
                "out_indices",
                "bs_upper",
                "page_size",
            )
        )
    )
    _install_allocator_kernel_module(monkeypatch, module_name, alloc_extend_kernel)
    alloc_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator")
    alloc_mod.BaseTokenToKVPoolAllocator = FakeBaseTokenToKVPoolAllocator

    assert ElasticAllocatorPatch().inject_elastic_paged_allocator(alloc_mod) is True
    assert hasattr(alloc_mod, "ElasticPagedTokenToKVPoolAllocator")


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.parametrize("with_req_index", [False, True])
def test_retracted_request_copies_through_the_kv_pool(monkeypatch, page_size, with_req_index):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch)
    alloc_mod = _make_allocator_module(monkeypatch, FakeTritonKernel(FakeKernelFn(())))
    patch = ElasticAllocatorPatch()
    pool = types.SimpleNamespace(
        kvcached_allocator=FakeKVCachedAllocator(), get_cpu_copy=Mock(), load_cpu_copy=Mock()
    )
    if page_size == 1:
        assert patch.inject_elastic_allocator(alloc_mod)
        allocator = alloc_mod.ElasticTokenToKVPoolAllocator(64, object(), "cuda:0", pool)
    else:
        assert patch.inject_elastic_paged_allocator(alloc_mod)
        allocator = alloc_mod.ElasticPagedTokenToKVPoolAllocator(64, page_size, object(), "cuda:0", pool)

    # The resumed request can own different KV, Mamba and request slots.
    old = {"mamba_indices": 3}
    new = {"mamba_indices": 5}
    if with_req_index:  # Older SGLang pools do not accept req_pool_index.
        old["req_pool_index"] = 0
        new["req_pool_index"] = 2
    backup = allocator.get_cpu_copy([8, 9], **old)
    allocator.load_cpu_copy(backup, [16, 17], **new)

    pool.get_cpu_copy.assert_called_once_with([8, 9], **old)
    pool.load_cpu_copy.assert_called_once_with(pool.get_cpu_copy.return_value, [16, 17], **new)


def test_request_window_pool_keeps_native_paged_allocator(monkeypatch):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch)
    kernel = FakeTritonKernel(FakeKernelFn(("pre_lens_ptr", "page_size")))
    alloc_mod = _make_allocator_module(monkeypatch, kernel)
    alloc_mod.PagedTokenToKVPoolAllocator = FakeBaseTokenToKVPoolAllocator
    patch = ElasticAllocatorPatch()
    assert patch.inject_elastic_paged_allocator(alloc_mod)
    assert patch.alias_paged_allocator_to_elastic(alloc_mod)
    pool = types.SimpleNamespace(needs_paged_swa_allocator=False)
    allocator = alloc_mod.PagedTokenToKVPoolAllocator(64, 4, object(), "cuda:0", pool)
    assert type(allocator) is FakeBaseTokenToKVPoolAllocator
    assert allocator.kvcache is pool


@pytest.mark.parametrize("fixed_scan", [False, True])
def test_alloc_extend_kernel(monkeypatch, fixed_scan):
    parameter_names: tuple[str, ...] = (
        "pre_lens_ptr", "seq_lens_ptr", "last_loc_ptr", "free_page_ptr",
        "out_indices", "bs_upper", "page_size",
    )
    if fixed_scan:
        parameter_names = tuple(name for name in parameter_names if name != "bs_upper")
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch, fixed_scan=fixed_scan)
    alloc_extend_kernel = FakeTritonKernel(FakeKernelFn(parameter_names))
    alloc_mod = _make_allocator_module(monkeypatch, alloc_extend_kernel)

    assert ElasticAllocatorPatch().inject_elastic_paged_allocator(alloc_mod) is True

    allocator = alloc_mod.ElasticPagedTokenToKVPoolAllocator(
        size=64,
        page_size=4,
        dtype=object(),
        device="cuda:0",
        kvcache=FakeKVCache(),
    )
    prefix_lens = FakeTensor(shape=(2,))
    seq_lens = FakeTensor(shape=(2,))
    out_indices = allocator.alloc_extend(
        prefix_lens=prefix_lens,
        prefix_lens_cpu=prefix_lens,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        last_loc=FakeTensor(shape=(2,)),
        extend_num_tokens=5,
        num_new_pages=2,
    )

    assert isinstance(out_indices, FakeTensor)
    assert len(alloc_extend_kernel.calls) == 1
    call = alloc_extend_kernel.calls[0]
    kwargs = call["kwargs"]
    assert call["grid"] == (2,)
    if not fixed_scan:
        assert kwargs["bs_upper"] == 2
    assert kwargs["page_size"] == 4
    assert kwargs["free_page_ptr"].data == [0, 1]
    assert kwargs["out_indices"] is out_indices
    assert set(kwargs) == set(parameter_names)


@pytest.mark.parametrize("fixed_scan", [False, True])
def test_paged_decode_uses_packed_allocation(monkeypatch, fixed_scan):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch, fixed_scan=fixed_scan, new_pages=2)
    alloc_mod = _make_allocator_module(
        monkeypatch,
        FakeTritonKernel(
            FakeKernelFn(
                (
                    "pre_lens_ptr",
                    "seq_lens_ptr",
                    "last_loc_ptr",
                    "free_page_ptr",
                    "out_indices",
                    "bs_upper",
                    "page_size",
                )
            )
        )
    )

    kernels: Any = sys.modules["sglang.kernels.ops.memory.allocator"]
    if fixed_scan:
        kernels.alloc_decode_kernel = FakeTritonKernel(FakeKernelFn(
            ("seq_lens_ptr", "last_loc_ptr", "free_page_ptr", "out_indices", "page_size")
        ))
    assert ElasticAllocatorPatch().inject_elastic_paged_allocator(alloc_mod) is True

    kv_cache = FakeKVCache()
    allocator = alloc_mod.ElasticPagedTokenToKVPoolAllocator(
        size=64,
        page_size=4,
        dtype=object(),
        device="cuda:0",
        kvcache=kv_cache,
    )
    seq_lens = FakeTensor(shape=(3,))
    allocator.alloc_decode(
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        last_loc=FakeTensor(shape=(3,)),
    )

    assert kv_cache.kvcached_allocator.alloc_calls == []
    assert kv_cache.kvcached_allocator.packed_calls == [2]
    assert kernels.alloc_decode_kernel.calls[0]["kwargs"]["page_size"] == 4


@pytest.mark.parametrize("pp_size", [None, 1, 2])
def test_only_qsa_pools_query_pipeline_size_at_construction(monkeypatch, pp_size):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch)
    alloc_mod = _make_allocator_module(monkeypatch, FakeTritonKernel(FakeKernelFn(("unused",))))
    assert ElasticAllocatorPatch().inject_elastic_paged_allocator(alloc_mod)
    cache = FakeKVCache()
    index = Mock()
    if pp_size is not None:
        setattr(cache, "_kvcached_qsa_index", index)
    stages = Mock(return_value=pp_size or 1)
    monkeypatch.setattr("kvcached.integration.sglang.patches.pipeline_stages", stages)

    allocator = alloc_mod.ElasticPagedTokenToKVPoolAllocator(1024, 64, object(), "cuda:0", cache)
    if pp_size is None:
        stages.assert_not_called()
    assert allocator._pipeline_index is (index if pp_size == 2 else None)


def test_paged_allocator_caps_backing_capacity_at_logical_size(monkeypatch):
    _install_fake_torch(monkeypatch)
    _install_fake_sglang_utils(monkeypatch)
    alloc_mod = _make_allocator_module(
        monkeypatch,
        FakeTritonKernel(FakeKernelFn(("unused",)))
    )

    assert ElasticAllocatorPatch().inject_elastic_paged_allocator(alloc_mod) is True

    allocator = alloc_mod.ElasticPagedTokenToKVPoolAllocator(
        size=1024,
        page_size=64,
        dtype=object(),
        device="cuda:0",
        kvcache=FakeKVCache(),
    )
    assert allocator.available_size() == 1024


def test_swa_allocator_uses_elastic_sub_allocators(monkeypatch):
    allocator_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator")

    class ElasticTokenAllocator:
        pass

    class ElasticPagedAllocator:
        pass

    allocator_mod.ElasticTokenToKVPoolAllocator = ElasticTokenAllocator
    allocator_mod.ElasticPagedTokenToKVPoolAllocator = ElasticPagedAllocator

    mem_cache_mod: Any = types.ModuleType("sglang.srt.mem_cache")
    mem_cache_mod.allocator = allocator_mod
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache", mem_cache_mod)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.mem_cache.allocator", allocator_mod
    )

    swa_mod: Any = types.ModuleType("sglang.srt.mem_cache.allocator.swa")
    swa_mod.TokenToKVPoolAllocator = object()
    swa_mod.PagedTokenToKVPoolAllocator = object()

    patch = ElasticSWAAllocatorPatch()
    assert patch.alias_swa_sub_allocators(swa_mod) is True
    assert swa_mod.TokenToKVPoolAllocator is ElasticTokenAllocator
    assert swa_mod.PagedTokenToKVPoolAllocator is ElasticPagedAllocator

    # Applying the alias twice must preserve the installed classes.
    assert patch.alias_swa_sub_allocators(swa_mod) is True
    assert swa_mod.TokenToKVPoolAllocator is ElasticTokenAllocator
    assert swa_mod.PagedTokenToKVPoolAllocator is ElasticPagedAllocator
