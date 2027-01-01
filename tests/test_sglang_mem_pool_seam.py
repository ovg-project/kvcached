# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the elastic pool overrides across SGLang buffer layouts.

SGLang 0.5.16 split ``MHATokenToKVPool._create_buffers()`` into
``_create_buffers_normal()`` plus a tail that derives ``_kv_buffer_descs``
(read by PD transfer, prefill-decode disaggregation) and the
``data_ptrs``/``data_strides`` tensors (read by the speculative-decode kv
copy). The elastic pool overrides the inner stage there so the native tail
still runs, but the pointer tables and the accessors built on them assume
independently contiguous K/V rows: the copy kernel
(``kernels/ops/kvcache/cache_move.py``) uses one scalar per buffer as both
the token-address pitch and the bytes to copy, and PD transfer walks pages
at ``ptr + page * item_len``. The default elastic layout interleaves all
layers and K/V within each token row, so PD transfer is refused there and
the copy kernel gets one whole-row buffer instead of per-layer tables.
SGLang 0.5.13 renamed the MLA sparse-attention attributes from
``use_nsa``/``nsa_kv_cache_store_fp8`` to
``use_dsa``/``dsa_kv_cache_store_fp8``, and inherited write paths read the
new spelling on every call.
"""

import sys
import types
from typing import Any, Dict, List

import pytest
import torch

from kvcached.integration.sglang.patches import (
    ElasticMemoryPoolPatch,
    ElasticMLAMemoryPoolPatch,
)


def _storage_bytes(t: torch.Tensor) -> torch.Tensor:
    """1-D uint8 view of the whole allocation backing ``t``."""
    u8 = torch.empty(0, dtype=torch.uint8)
    u8.set_(t.untyped_storage())
    return u8


def _emulate_copy_all_layer_kv_cache(buffers, data_ptrs, data_strides,
                                     tgt_loc, src_loc):
    """CPU mirror of the sglang copy-kernel address math.

    ``copy_all_layer_kv_cache_tiled`` (v0.5.16..v0.5.20,
    kernels/ops/kvcache/cache_move.py) loads one scalar per buffer and
    uses it both as the token-address pitch (``base + loc * stride``) and
    as the byte count (``byte_off < stride``). All loads happen before
    stores per buffer, as in the kernel.
    """
    for buf, base_ptr, stride in zip(buffers, data_ptrs, data_strides):
        mem = _storage_bytes(buf)
        base = int(base_ptr) - buf.untyped_storage().data_ptr()
        stride = int(stride)
        rows = [
            mem[base + int(s) * stride:base + int(s) * stride +
                stride].clone() for s in src_loc.tolist()
        ]
        for d, row in zip(tgt_loc.tolist(), rows):
            mem[base + int(d) * stride:base + int(d) * stride +
                stride] = row


def _reference_move(k_buffers, v_buffers, tgt_loc, src_loc):
    """Token-slot move on cloned views: the intended copy semantics."""
    k_out = [t.clone() for t in k_buffers]
    v_out = [t.clone() for t in v_buffers]
    for k, v in zip(k_out, v_out):
        k[tgt_loc] = k[src_loc]
        v[tgt_loc] = v[src_loc]
    return k_out, v_out


# Pool events in order: ("launch", num_locs_upper) per copy-kernel launch,
# "synchronize" per stream sync, "manager" when the kvcached manager is
# created.
_EVENTS: List[Any] = []


def _make_elastic_env(monkeypatch, interleaved):
    """Stub the kvcached interfaces module and allow cpu-device pools."""
    calls: Dict[str, Any] = {}
    _EVENTS.clear()
    stub: Any = types.ModuleType("kvcached.integration.sglang.interfaces")

    def init_kvcached(**kwargs):
        calls["init_kvcached"] = kwargs

    def alloc_kv_cache(**kwargs):
        calls["alloc_kv_cache"] = kwargs
        shape = tuple(kwargs["kvcache_shape"])
        num_layers = kwargs["num_layers"]
        kv_layout = kwargs.get("kv_layout", "NHD")
        page_size = kwargs.get("page_size", 1)
        per_layer = bool(kwargs.get("per_layer", False))
        use_interleaved = interleaved and not per_layer

        def make_buffer(buf_shape=shape):
            return torch.zeros(buf_shape, dtype=kwargs["dtype"])

        if kwargs["attention_type"] == "MLA":
            if use_interleaved:
                # interfaces.py contiguous layout for MLA: one
                # (tokens, layers, *rest) buffer, per-layer views.
                big = torch.zeros((shape[0], num_layers) + shape[1:],
                                  dtype=kwargs["dtype"])
                calls["mla_buffers"] = [big[:, i] for i in range(num_layers)]
            else:
                calls["mla_buffers"] = [
                    make_buffer() for _ in range(num_layers)]
            return calls["mla_buffers"]
        if kv_layout == "HND":
            assert not use_interleaved
            # Return extra backing blocks to verify _create_buffers_elastic slices to rows.
            blocks = shape[0] // page_size + 4
            k_shape: tuple[int, ...] = (blocks, shape[1], page_size, shape[2])
            v_shape: tuple[int, ...] = k_shape
            k_buffers = [make_buffer(k_shape) for _ in range(num_layers)]
            v_buffers = [make_buffer(v_shape) for _ in range(num_layers)]
        elif kv_layout == "VECTORIZED_5D":
            assert not use_interleaved
            x = 16 // kwargs["dtype"].itemsize
            blocks = shape[0] // page_size + 4
            k_shape = (blocks, shape[1], shape[2] // x, page_size, x)
            v_shape = (blocks, shape[1], page_size // x, shape[2], x)
            k_buffers = [make_buffer(k_shape) for _ in range(num_layers)]
            v_buffers = [make_buffer(v_shape) for _ in range(num_layers)]
        elif use_interleaved:
            # Mirror the interfaces.py contiguous layout: one
            # (tokens, layers, 2, *rest) buffer, per-layer K/V views
            # strided across tokens.
            big = torch.zeros((shape[0], num_layers, 2) + shape[1:],
                              dtype=kwargs["dtype"])
            calls["mha_backing"] = big
            k_buffers = [big[:, i, 0] for i in range(num_layers)]
            v_buffers = [big[:, i, 1] for i in range(num_layers)]
        else:
            k_buffers = [make_buffer() for _ in range(num_layers)]
            v_buffers = [make_buffer() for _ in range(num_layers)]
        calls["mha_buffers"] = (k_buffers, v_buffers)
        return k_buffers, v_buffers

    def get_kv_cache_manager(*args, **kwargs):
        calls["get_kv_cache_manager"] = (args, kwargs)
        _EVENTS.append("manager")
        return object()

    stub.init_kvcached = init_kvcached
    stub.alloc_kv_cache = alloc_kv_cache
    stub.get_kv_cache_manager = get_kv_cache_manager

    import kvcached.integration.sglang as sglang_integration_pkg
    monkeypatch.setitem(
        sys.modules, "kvcached.integration.sglang.interfaces", stub
    )
    monkeypatch.setattr(
        sglang_integration_pkg, "interfaces", stub, raising=False
    )

    from kvcached.integration.sglang import patches
    monkeypatch.setattr(
        patches, "_is_supported_gpu_device", lambda device: True
    )
    stream = types.SimpleNamespace(
        synchronize=lambda: _EVENTS.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    return calls


@pytest.fixture
def elastic_env(monkeypatch):
    """Per-layer buffers, each independently contiguous."""
    return _make_elastic_env(monkeypatch, interleaved=False)


@pytest.fixture
def interleaved_elastic_env(monkeypatch):
    """The default contiguous layout: K/V views interleaved per token."""
    return _make_elastic_env(monkeypatch, interleaved=True)


class SeamMHATokenToKVPool:
    """Mirrors the sglang 0.5.16..0.5.20 buffer-creation dispatch."""

    def __init__(
        self,
        size,
        page_size,
        dtype,
        head_num,
        head_dim,
        layer_num,
        device,
        enable_memory_saver,
        start_layer=None,
        end_layer=None,
        kv_cache_layout=None,
        quant_method=None,
        enable_kv_cache_copy=False,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.store_dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        self.layer_num = layer_num
        self.device = device
        self.kv_cache_layout = kv_cache_layout or "nhd"
        self.use_hnd = self.kv_cache_layout == "hnd"
        self.use_native_move_kv_cache = False
        self.quant_method = quant_method
        self.native_normal_calls = 0
        self.native_quantized_calls = 0
        self.native_warmup_calls = 0
        self.native_kernel_moves = 0
        self._create_buffers()
        # Same gate as the native __init__: spec-decode call sites pass
        # enable_kv_cache_copy=True.
        if enable_kv_cache_copy and not self.use_hnd:
            self._init_kv_copy_and_warmup()
        else:
            self._kv_copy_config = None

    @property
    def is_quantized_kv_cache(self):
        return self.quant_method is not None

    def _create_buffers(self):
        # Same dispatch as sglang v0.5.16..v0.5.20 memory_pool.py.
        if self.is_quantized_kv_cache:
            self._create_quantized_buffers()
        else:
            self.k_scale_buffer = None
            self.v_scale_buffer = None
            self.dq_k_buffer = None
            self.dq_v_buffer = None
            self._create_buffers_normal()
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _buffer_shape(self):
        return (self.size + self.page_size, self.head_num, self.head_dim)

    def _create_buffers_normal(self):
        self.native_normal_calls += 1
        self.k_buffer = [
            torch.zeros(self._buffer_shape(), dtype=self.dtype)
            for _ in range(self.layer_num)
        ]
        self.v_buffer = [
            torch.zeros(self._buffer_shape(), dtype=self.dtype)
            for _ in range(self.layer_num)
        ]

    def _create_quantized_buffers(self):
        self.native_quantized_calls += 1
        self.k_buffer = []
        self.v_buffer = []

    def _build_kv_buffer_descs(self):
        return [tuple(t.shape) for t in (*self.k_buffer, *self.v_buffer)]

    def _init_data_ptrs_and_strides(self):
        # Same formula as sglang v0.5.16..v0.5.20: one scalar per buffer,
        # prod(shape[1:]) * itemsize.
        buffers = [*self.k_buffer, *self.v_buffer]
        self.k_data_ptrs = [t.data_ptr() for t in self.k_buffer]
        self.v_data_ptrs = [t.data_ptr() for t in self.v_buffer]
        self.data_ptrs = [t.data_ptr() for t in buffers]
        self.data_strides = [
            t[0].numel() * t.element_size() for t in buffers
        ]

    def _init_kv_copy_and_warmup(self: Any):
        # Mirrors the native tile-config math and the warmup launch of the
        # copy kernel with loc 0 -> 0.
        if self.layer_num == 0:
            self._kv_copy_config = None
            return
        stride_bytes = int(self.data_strides[0])
        if stride_bytes >= 8192:
            bytes_per_tile = 512
        elif stride_bytes >= 4096:
            bytes_per_tile = 256
        else:
            bytes_per_tile = 128
        self._kv_copy_config = {
            "bytes_per_tile": bytes_per_tile,
            "byte_tiles": (stride_bytes + bytes_per_tile - 1)
            // bytes_per_tile,
            "num_locs_upper": 128 if bytes_per_tile >= 512 else 256,
        }
        self.native_warmup_calls += 1
        _EVENTS.append(("launch", self._kv_copy_config["num_locs_upper"]))
        dummy = torch.zeros(1, dtype=torch.int64)
        _emulate_copy_all_layer_kv_cache(
            [*self.k_buffer, *self.v_buffer], self.data_ptrs,
            self.data_strides, dummy, dummy)

    def move_kv_cache(self, tgt_loc, src_loc):
        # Base flow minus the OOB checks and the HND arm (elastic pools
        # refuse HND before buffers exist).
        if self.layer_num == 0:
            return
        self._move_kv_cache_impl(tgt_loc, src_loc)

    def _move_kv_cache_impl(self: Any, tgt_loc, src_loc):
        if self.use_native_move_kv_cache:
            for k_cache, v_cache in zip(self.k_buffer, self.v_buffer):
                k_cache[tgt_loc] = k_cache[src_loc]
                v_cache[tgt_loc] = v_cache[src_loc]
            return
        if tgt_loc.numel() == 0:
            return
        assert self._kv_copy_config is not None, (
            "KV copy not initialized. Set enable_kv_cache_copy=True "
            "in __init__")
        self.native_kernel_moves += 1
        # Same chunking as native: one launch per num_locs_upper locations,
        # each specialized on the next power of two.
        cap = self._kv_copy_config["num_locs_upper"]
        for start in range(0, tgt_loc.numel(), cap):
            n = min(cap, tgt_loc.numel() - start)
            _EVENTS.append(("launch", 1 << (n - 1).bit_length()))
        _emulate_copy_all_layer_kv_cache(
            [*self.k_buffer, *self.v_buffer], self.data_ptrs,
            self.data_strides, tgt_loc, src_loc)

    def get_contiguous_buf_infos(self):
        # Mirrors the native (ptrs, lens, item_lens) math for the NHD
        # slot-row layout (tokens_per_row == 1).
        assert not self.use_hnd
        buffers = [*self.k_buffer, *self.v_buffer]
        row_bytes = [t[0].numel() * t.element_size() for t in buffers]
        rows = self.size + self.page_size
        ptrs = [t.data_ptr() for t in buffers]
        lens = [rows * rb for rb in row_bytes]
        item_lens = [self.page_size * rb for rb in row_bytes]
        return ptrs, lens, item_lens

    def get_kv_size_bytes(self):
        return 0, 0


class PreSeamMHATokenToKVPool:
    """Mirrors the 0.5.13–0.5.14 single-stage allocation and copy dispatch."""

    def __init__(
        self,
        size,
        page_size,
        dtype,
        head_num,
        head_dim,
        layer_num,
        device,
        enable_memory_saver,
        start_layer=None,
        end_layer=None,
        kv_cache_layout=None,
        enable_kv_cache_copy=False,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.layer_num = layer_num
        self.device = device
        self.kv_cache_layout = kv_cache_layout or "nhd"
        self.use_hnd = self.kv_cache_layout == "hnd"
        self.native_create_calls = 0
        self.native_warmup_calls = 0
        self.native_kernel_moves = 0
        self.use_native_move_kv_cache = False
        self._create_buffers()
        if enable_kv_cache_copy:
            self._init_kv_copy_and_warmup()
        else:
            self._kv_copy_config = None

    _init_kv_copy_and_warmup = SeamMHATokenToKVPool._init_kv_copy_and_warmup

    def _create_buffers(self):
        self.native_create_calls += 1
        self.k_buffer = []
        self.v_buffer = []

    def get_contiguous_buf_infos(self):
        # Pre-0.5.16 native method: the same per-layer page walk.
        buffers = [*self.k_buffer, *self.v_buffer]
        ptrs = [t.data_ptr() for t in buffers]
        lens = [t.nbytes for t in buffers]
        item_lens = [t[0].nbytes * self.page_size for t in buffers]
        return ptrs, lens, item_lens

    def get_kv_size_bytes(self):
        return 0, 0

    def move_kv_cache(self, tgt_loc, src_loc):
        if self.layer_num == 0:
            return
        size_limit = self.size + self.page_size
        _check_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
        _check_oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
        SeamMHATokenToKVPool._move_kv_cache_impl(self, tgt_loc, src_loc)


class PreSeamMoveHookMHATokenToKVPool(PreSeamMHATokenToKVPool):
    """SGLang 0.5.15 split the move strategy from the entry point."""

    _move_kv_cache_impl = SeamMHATokenToKVPool._move_kv_cache_impl

    def move_kv_cache(self, tgt_loc, src_loc):
        if self.layer_num == 0:
            return
        size_limit = self.size + self.page_size
        _check_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
        _check_oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
        self._move_kv_cache_impl(tgt_loc, src_loc)


def _check_oob(locations, lower, upper, name):
    if torch.any((locations < lower) | (locations >= upper)):
        raise ValueError(name)


def _inject_mha(pool_cls):
    module: Any = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    module.MHATokenToKVPool = pool_cls
    module.maybe_detect_oob = _check_oob
    assert ElasticMemoryPoolPatch().inject_elastic_mem_pool(module)
    return module


def _make_mha_pool(module, **kwargs):
    return module.ElasticMHATokenToKVPool(
        8, 4, torch.float16, 2, 4, 2, "cpu", False, **kwargs
    )


@pytest.mark.parametrize("pool_cls", [PreSeamMHATokenToKVPool, SeamMHATokenToKVPool])
@pytest.mark.parametrize("size,page_size,head_dim,bound,backing", [
    (256, 1, 64, 257, 8192),  # Qwen2.5-0.5B including the null block (#592).
    (8191, 1, 64, 8192, 8192),
    (8192, 1, 64, 8193, 16384),
    (8192, 64, 96, 129, 171),  # 24 KiB blocks straddle 2 MiB pages.
    (257, 64, 64, 5, 128),  # A partial tail cannot hold another block.
])
def test_mha_backs_whole_pages_without_exposing_padding(
        elastic_env, monkeypatch, pool_cls, size, page_size, head_dim, bound, backing):
    from kvcached.integration.sglang import patches

    monkeypatch.setenv("KVCACHED_PAGE_SIZE_MB", "2")
    monkeypatch.setattr(patches, "PAGE_SIZE", 2 * 1024 * 1024)
    pool = _inject_mha(pool_cls).ElasticMHATokenToKVPool(
        size, page_size, torch.bfloat16, 2, head_dim, 1, "cpu", False
    )

    args, kwargs = elastic_env["get_kv_cache_manager"]
    assert args[:3] == (backing, page_size, 2 * head_dim * 2)
    assert kwargs["max_block_id"] == bound
    assert pool.size == size
    assert bound * page_size <= pool.size + page_size
    assert elastic_env["alloc_kv_cache"]["kvcache_shape"] == (size + page_size, 2, head_dim)


def test_mha_rejects_explicit_page_smaller_than_block(elastic_env, monkeypatch):
    from kvcached.integration.sglang import patches
    from kvcached.utils import KVCachedConfigError

    monkeypatch.setenv("KVCACHED_PAGE_SIZE_MB", "2")
    monkeypatch.setattr(patches, "PAGE_SIZE", 2 * 1024 * 1024)
    module = _inject_mha(SeamMHATokenToKVPool)
    # 256 tokens x 64 heads x 128 BF16 values make one 4 MiB block.
    with pytest.raises(KVCachedConfigError, match="larger than the page.*KVCACHED_PAGE_SIZE_MB"):
        module.ElasticMHATokenToKVPool(
            256, 256, torch.bfloat16, 64, 128, 1, "cpu", False
        )


def test_asymmetric_value_width_is_rejected_before_backing(elastic_env):
    from kvcached.utils import KVCachedConfigError

    class AsymmetricPool(SeamMHATokenToKVPool):
        def _create_buffers(self):
            self.v_head_dim = 2
            super()._create_buffers()

    with pytest.raises(KVCachedConfigError, match="equal K and V head dimensions"):
        _make_mha_pool(_inject_mha(AsymmetricPool))
    assert "alloc_kv_cache" not in elastic_env


def test_hicache_uses_dense_kv_for_device_pointer_tables(monkeypatch, elastic_env):
    class CurrentPool(SeamMHATokenToKVPool):
        def _kv_tokens_per_row(self):
            return 1

    ctx = types.SimpleNamespace(get_memory=lambda: types.SimpleNamespace(enable_hierarchical_cache=True))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    pool = _make_mha_pool(_inject_mha(CurrentPool))
    assert elastic_env["alloc_kv_cache"]["per_layer"]
    assert elastic_env["get_kv_cache_manager"][1]["per_layer"]
    assert pool.data_ptrs == [t.data_ptr() for t in (*pool.k_buffer, *pool.v_buffer)]


def test_seam_layout_keeps_native_descriptor_tail(elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    elastic_k, elastic_v = elastic_env["mha_buffers"]
    assert pool.k_buffer is elastic_k
    assert pool.v_buffer is elastic_v
    # The native torch.zeros stage must not run in addition.
    assert pool.native_normal_calls == 0
    # The native tail ran over the elastic buffers.
    assert pool._kv_buffer_descs == [
        tuple(t.shape) for t in (*elastic_k, *elastic_v)
    ]
    assert pool.data_ptrs == [
        t.data_ptr() for t in (*elastic_k, *elastic_v)
    ]
    assert len(pool.data_strides) == 4
    # For independently contiguous rows the copy-kernel contract holds:
    # the recorded scalar equals both the token pitch and the row bytes.
    assert pool.data_strides == [
        t.stride(0) * t.element_size() for t in (*elastic_k, *elastic_v)
    ]


def test_seam_layout_pins_quant_adjacent_attributes(elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    assert pool.k_scale_buffer is None
    assert pool.v_scale_buffer is None
    assert pool.dq_k_buffer is None
    assert pool.dq_v_buffer is None


@pytest.mark.parametrize("layout,dtype,head_dim,expected_k,expected_v", [
    ("hnd", torch.float16, 8, (3, 2, 16, 8), (3, 2, 16, 8)),
    ("vectorized_5d", torch.float16, 8, (3, 2, 1, 16, 8), (3, 2, 2, 8, 8)),
    ("vectorized_5d", torch.float8_e4m3fn, 32, (3, 2, 2, 16, 16), (3, 2, 1, 32, 16)),
])
def test_seam_layout_supports_hnd_and_vectorized_5d(
    interleaved_elastic_env, layout, dtype, head_dim, expected_k, expected_v
):
    module = _inject_mha(SeamMHATokenToKVPool)

    # Even when KVCACHED_CONTIGUOUS_LAYOUT is active, paged block-outermost
    # layouts switch their group to per-layer dense buffers and slice dim 0
    # to (size + page_size) // page_size (= 3 pages for size=32, page_size=16).
    pool = module.ElasticMHATokenToKVPool(
        32, 16, dtype, 2, head_dim, 2, "cpu", False, kv_cache_layout=layout
    )

    assert interleaved_elastic_env["alloc_kv_cache"]["kv_layout"] == layout.upper()
    assert interleaved_elastic_env["alloc_kv_cache"]["per_layer"] is True
    assert interleaved_elastic_env["get_kv_cache_manager"][1]["per_layer"] is True
    assert [tuple(t.shape) for t in pool.k_buffer] == [expected_k, expected_k]
    assert [tuple(t.shape) for t in pool.v_buffer] == [expected_v, expected_v]
    assert all(t.is_contiguous() for t in (*pool.k_buffer, *pool.v_buffer))


@pytest.mark.parametrize("layout", ["hnd", "vectorized_5d"])
def test_seam_layout_moves_kv_for_hnd_and_vectorized_5d(elastic_env, layout):
    module = _inject_mha(SeamMHATokenToKVPool)
    size, page_size, heads, head_dim, layers = 32, 16, 2, 16, 2
    pool = module.ElasticMHATokenToKVPool(
        size,
        page_size,
        torch.float16,
        heads,
        head_dim,
        layers,
        "cpu",
        False,
        kv_cache_layout=layout,
        enable_kv_cache_copy=True,
    )
    assert pool._kv_copy_config is None
    assert pool.native_warmup_calls == 0

    total_slots = size + page_size
    x = 16 // torch.float16.itemsize
    k_linear = [
        torch.arange(
            total_slots * heads * head_dim, dtype=torch.float16
        ).reshape(total_slots, heads, head_dim)
        + layer * 100
        for layer in range(layers)
    ]
    v_linear = [
        torch.arange(
            total_slots * heads * head_dim, dtype=torch.float16
        ).reshape(total_slots, heads, head_dim)
        + layer * 200
        + 50
        for layer in range(layers)
    ]
    for layer in range(layers):
        for slot in range(total_slots):
            p, off = divmod(slot, page_size)
            if layout == "hnd":
                pool.k_buffer[layer][p, :, off, :] = k_linear[layer][slot]
                pool.v_buffer[layer][p, :, off, :] = v_linear[layer][slot]
            else:
                pool.k_buffer[layer][p, :, :, off, :] = k_linear[layer][slot].view(
                    heads, head_dim // x, x
                )
                pool.v_buffer[layer][p, :, off // x, :, off % x] = v_linear[layer][slot]

    src = torch.tensor([3, 19, 35], dtype=torch.int64)
    tgt = torch.tensor([19, 41, 2], dtype=torch.int64)
    for layer in range(layers):
        k_linear[layer][tgt] = k_linear[layer][src]
        v_linear[layer][tgt] = v_linear[layer][src]

    pool.move_kv_cache(tgt, src)

    for layer in range(layers):
        for slot in range(total_slots):
            p, off = divmod(slot, page_size)
            if layout == "hnd":
                got_k = pool.k_buffer[layer][p, :, off, :]
                got_v = pool.v_buffer[layer][p, :, off, :]
            else:
                got_k = pool.k_buffer[layer][p, :, :, off, :].reshape(heads, head_dim)
                got_v = pool.v_buffer[layer][p, :, off // x, :, off % x]
            torch.testing.assert_close(got_k, k_linear[layer][slot])
            torch.testing.assert_close(got_v, v_linear[layer][slot])

    with pytest.raises(ValueError, match="move_kv_cache src_loc"):
        pool.move_kv_cache(tgt[:1], torch.tensor([-1]))


def test_seam_layout_rejects_unknown_or_misaligned_layouts(elastic_env):
    from kvcached.utils import KVCachedConfigError

    module = _inject_mha(SeamMHATokenToKVPool)

    with pytest.raises(NotImplementedError, match="vectorized_5d"):
        _make_mha_pool(module, kv_cache_layout="unknown_4d")

    # vectorized_5d with fp16 needs X = 8, so page_size=4 / head_dim=4 is invalid.
    with pytest.raises(KVCachedConfigError, match="divisible by 8"):
        _make_mha_pool(module, kv_cache_layout="vectorized_5d")

    # Unaligned total slots (size=10, page_size=8 -> 18 % 8 != 0).
    with pytest.raises(KVCachedConfigError, match="divisible by page_size"):
        module.ElasticMHATokenToKVPool(
            10, 8, torch.float16, 2, 16, 2, "cpu", False, kv_cache_layout="hnd"
        )


def test_interfaces_alloc_kv_cache_hnd_and_vectorized_5d_shapes_and_offsets(
    monkeypatch,
):
    import importlib
    from unittest import mock

    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "posix_ipc", mock.MagicMock())
    monkeypatch.delitem(sys.modules, "kvcached.integration.sglang.interfaces", raising=False)
    kvi = importlib.import_module("kvcached.integration.sglang.interfaces")

    page_bytes = 2 * 1024 * 1024
    # Simulate 16 MiB total GPU memory across 2 layers and K+V (= 4 MiB per layer K or V).
    monkeypatch.setattr(kvi, "_kvcached_initialized", True)
    monkeypatch.setattr(kvi, "_contiguous_layout", True)
    monkeypatch.setattr(kvi, "PAGE_SIZE", page_bytes)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: types.SimpleNamespace(total_memory=16 * 1024 * 1024),
    )
    monkeypatch.setattr(kvi, "resolve_gpu_device_index", lambda _dev: 0)
    monkeypatch.setattr(
        kvi,
        "create_kv_tensors",
        lambda size_bytes, _itemsize, _dev, num_layers, **_kw: [
            torch.zeros(size_bytes, dtype=torch.uint8) for _ in range(num_layers)
        ],
    )

    # Without per_layer=True under _contiguous_layout=True, HND and VECTORIZED_5D reject.
    with pytest.raises(ValueError, match="per_layer=True"):
        kvi.alloc_kv_cache(
            (64, 4, 16), torch.float16, "cuda:0", 2, page_size=16, kv_layout="HND"
        )

    # 4 MiB per plane / (16 * 4 * 16 * 2 = 2048 B/block) = 2048 blocks.
    k_hnd, v_hnd = cast_kv = kvi.alloc_kv_cache(
        (64, 4, 16),
        torch.float16,
        "cuda:0",
        2,
        page_size=16,
        kv_layout="HND",
        per_layer=True,
    )
    assert isinstance(cast_kv, tuple)
    assert [tuple(t.shape) for t in k_hnd] == [(2048, 4, 16, 16)] * 2
    assert [tuple(t.shape) for t in v_hnd] == [(2048, 4, 16, 16)] * 2
    assert all(t.is_contiguous() for t in (*k_hnd, *v_hnd))
    assert k_hnd[0].storage_offset() == 0
    assert v_hnd[0].storage_offset() == (4 * 1024 * 1024) // 2

    # Asymmetric head_dim (32) vs page_size (16) with fp16 (X=8):
    # 4 MiB per plane / (16 * 4 * 32 * 2 = 4096 B/block) = 1024 blocks.
    k_5d, v_5d = kvi.alloc_kv_cache(
        (64, 4, 32),
        torch.float16,
        "cuda:0",
        2,
        page_size=16,
        kv_layout="VECTORIZED_5D",
        per_layer=True,
    )
    assert isinstance(k_5d, list) and isinstance(v_5d, list)
    assert [tuple(t.shape) for t in k_5d] == [(1024, 4, 4, 16, 8)] * 2
    assert [tuple(t.shape) for t in v_5d] == [(1024, 4, 2, 32, 8)] * 2
    assert all(t.is_contiguous() for t in (*k_5d, *v_5d))
    assert v_5d[0].storage_offset() == (4 * 1024 * 1024) // 2

    # 1-byte FP8 storage (X = 16 // 1 = 16, page_size=16, head_dim=32):
    # 4 MiB per plane / (16 * 4 * 32 * 1 = 2048 B/block) = 2048 blocks.
    k_fp8, v_fp8 = kvi.alloc_kv_cache(
        (64, 4, 32),
        torch.float8_e4m3fn,
        "cuda:0",
        2,
        page_size=16,
        kv_layout="VECTORIZED_5D",
        per_layer=True,
    )
    assert [tuple(t.shape) for t in k_fp8] == [(2048, 4, 2, 16, 16)] * 2
    assert [tuple(t.shape) for t in v_fp8] == [(2048, 4, 1, 32, 16)] * 2
    assert all(t.is_contiguous() for t in (*k_fp8, *v_fp8))
    assert v_fp8[0].storage_offset() == 4 * 1024 * 1024


def test_rank_groups_tolerates_uninitialized_sglang_1x_getters(monkeypatch):
    from kvcached.integration.sglang import rank_groups

    def raise_runtime():
        raise RuntimeError("ParallelContext not published yet")

    def raise_value():
        raise ValueError("parallel group not initialized")

    fake_ctx = types.SimpleNamespace(get_parallel=raise_runtime)
    fake_ps = types.SimpleNamespace(
        get_attn_tp_group=raise_runtime,
        get_attn_cp_group=raise_value,
        get_pipeline_model_parallel_world_size=raise_value,
        get_pp_group=raise_runtime,
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", fake_ctx)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.distributed.parallel_state", fake_ps
    )

    token = rank_groups.pool_runner.set(
        types.SimpleNamespace(
            ps=None,
            dp_rank=3,
            server_args=types.SimpleNamespace(
                dp_size=4, enable_dp_attention=False
            ),
        )
    )
    try:
        assert rank_groups.independent_replica() == 3
    finally:
        rank_groups.pool_runner.reset(token)

    assert rank_groups.queue_cpu_groups() == []
    assert rank_groups.pipeline_stages() == 1
    assert rank_groups.pp_cpu_group() is None


def test_seam_layout_rejects_quantized_recipes(elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    with pytest.raises(NotImplementedError, match="quantized KV cache"):
        _make_mha_pool(module, quant_method=object())


def test_pre_seam_layout_still_replaces_create_buffers(elastic_env):
    module = _inject_mha(PreSeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    elastic_k, elastic_v = elastic_env["mha_buffers"]
    assert pool.k_buffer is elastic_k
    assert pool.v_buffer is elastic_v
    assert pool.native_create_calls == 0
    assert elastic_env["alloc_kv_cache"]["kv_layout"] == "NHD"


def test_pre_seam_layout_rejects_non_nhd_layouts(elastic_env):
    module = _inject_mha(PreSeamMHATokenToKVPool)

    with pytest.raises(NotImplementedError, match="NHD"):
        _make_mha_pool(module, kv_cache_layout="hnd")


@pytest.mark.parametrize("pool_cls", [
    PreSeamMHATokenToKVPool, PreSeamMoveHookMHATokenToKVPool,
    SeamMHATokenToKVPool,
])
@pytest.mark.parametrize("interleaved", [False, True], ids=["per-layer", "interleaved"])
def test_speculative_decode_moves_kv(monkeypatch, pool_cls, interleaved):
    _make_elastic_env(monkeypatch, interleaved)
    module = _inject_mha(pool_cls)

    pool = _make_mha_pool(module, enable_kv_cache_copy=True)

    # The warmup copies slot 0, which the manager can remap as soon as it
    # starts, so the stream must drain first. The interleaved warmup
    # launches the capped tile that runtime moves use; this row would get
    # the native 256-location tile.
    upper = 64 if interleaved else 256
    assert _EVENTS == [("launch", upper), "synchronize", "manager"]
    assert pool._kv_copy_config["num_locs_upper"] == upper
    _EVENTS.clear()

    buffers = [*pool.k_buffer, *pool.v_buffer]
    for layer, buf in enumerate(buffers):
        buf.copy_(torch.arange(buf.numel()).reshape(buf.shape) + layer * 100)
    src = torch.tensor([2, 4])
    tgt = torch.tensor([4, 1])
    expected_k, expected_v = _reference_move(pool.k_buffer, pool.v_buffer, tgt, src)

    pool.move_kv_cache(tgt, src)

    for buf, expected in zip(buffers, [*expected_k, *expected_v]):
        torch.testing.assert_close(buf, expected)
    assert _EVENTS == [("launch", 2)]
    if interleaved:
        assert len(pool.data_ptrs) == 1
        assert not hasattr(pool, "k_data_ptrs")

    if pool_cls is not SeamMHATokenToKVPool:
        with pytest.raises(ValueError, match="move_kv_cache src_loc"):
            pool.move_kv_cache(tgt[:1], torch.tensor([-1]))


def test_native_stride_formula_corrupts_interleaved_copy():
    """CPU mirror of the T4 failure: 2 layers, 2 heads, head_dim 8, fp16.

    The native formula records prod(shape[1:]) * itemsize = 32 bytes while
    the interleaved views' token pitch is 128 bytes. Walking the kernel's
    address math with the recorded scalar leaves every intended
    destination row unchanged and rewrites 64 unrelated elements; the same
    walk over independently contiguous buffers matches the reference.
    """
    tokens, layers, heads, dim = 8, 2, 2, 8
    big = torch.arange(
        tokens * layers * 2 * heads * dim, dtype=torch.float16
    ).reshape(tokens, layers, 2, heads, dim)
    k_views = [big[:, i, 0] for i in range(layers)]
    v_views = [big[:, i, 1] for i in range(layers)]
    buffers = [*k_views, *v_views]

    native_strides = [t[0].numel() * t.element_size() for t in buffers]
    true_pitches = [t.stride(0) * t.element_size() for t in buffers]
    assert native_strides == [32, 32, 32, 32]
    assert true_pitches == [128, 128, 128, 128]

    src = torch.tensor([2], dtype=torch.int64)
    tgt = torch.tensor([6], dtype=torch.int64)
    before = big.clone()
    before_views = [before[:, i, 0] for i in range(layers)]
    before_views += [before[:, i, 1] for i in range(layers)]
    expected_k, expected_v = _reference_move(k_views, v_views, tgt, src)

    _emulate_copy_all_layer_kv_cache(
        buffers, [t.data_ptr() for t in buffers], native_strides, tgt, src)

    for view, old, expected in zip(buffers, before_views,
                                   [*expected_k, *expected_v]):
        # Every intended destination row kept its old value instead of
        # receiving the source row.
        assert torch.equal(view[6], old[6])
        assert not torch.equal(view[6], expected[6])
    changed = int((big != before).sum().item())
    assert changed == 64

    # Control: independently contiguous buffers, same emulated walk.
    contiguous = [t.clone() for t in buffers]
    exp_k, exp_v = _reference_move(contiguous[:layers], contiguous[layers:],
                                   tgt, src)
    _emulate_copy_all_layer_kv_cache(
        contiguous, [t.data_ptr() for t in contiguous],
        [t[0].numel() * t.element_size() for t in contiguous], tgt, src)
    for view, expected in zip(contiguous, [*exp_k, *exp_v]):
        assert torch.equal(view, expected)


def test_seam_interleaved_pool_publishes_one_row_table(
        interleaved_elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module, enable_kv_cache_copy=True)

    elastic_k, elastic_v = interleaved_elastic_env["mha_buffers"]
    big = interleaved_elastic_env["mha_backing"]
    assert pool.k_buffer is elastic_k
    assert pool.v_buffer is elastic_v
    # One buffer whose pitch and payload are the whole
    # (layers, 2, heads, dim) token row.
    assert pool.data_ptrs.tolist() == [big.data_ptr()]
    assert pool.data_strides.tolist() == [big[0].numel() * big.element_size()]
    # HiCache reads these as per-layer regions; keep them unset.
    for attr in ("k_data_ptrs", "v_data_ptrs"):
        assert not hasattr(pool, attr)
    assert pool._kv_copy_config["num_locs_upper"] == 64
    # The native warmup would launch the 256-location tile for this row.
    assert pool.native_warmup_calls == 0
    assert _EVENTS[0] == ("launch", 64)
    # The layout-independent part of the tail still ran.
    assert pool._kv_buffer_descs == [
        tuple(t.shape) for t in (*elastic_k, *elastic_v)
    ]


def test_seam_interleaved_move_kv_cache_matches_reference(
        interleaved_elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module, enable_kv_cache_copy=True)

    big = interleaved_elastic_env["mha_backing"]
    big.copy_(torch.arange(big.numel(), dtype=big.dtype).reshape(big.shape))
    before = big.clone()
    src = torch.tensor([2, 4], dtype=torch.int64)
    tgt = torch.tensor([6, 1], dtype=torch.int64)
    expected_k, expected_v = _reference_move(pool.k_buffer, pool.v_buffer,
                                             tgt, src)
    _EVENTS.clear()

    pool.move_kv_cache(tgt, src)

    for view, expected in zip((*pool.k_buffer, *pool.v_buffer),
                              (*expected_k, *expected_v)):
        assert torch.equal(view, expected)
    # Untouched token rows stayed intact (no neighbouring-byte writes).
    untouched = [t for t in range(big.shape[0]) if t not in (1, 6)]
    assert torch.equal(big[untouched], before[untouched])
    # One kernel launch moved every layer.
    assert _EVENTS == [("launch", 2)]


def test_seam_unrecognized_views_refuse_kv_copy(monkeypatch):
    calls = _make_elastic_env(monkeypatch, interleaved=True)
    stub: Any = sys.modules["kvcached.integration.sglang.interfaces"]

    def alloc_padded_rows(**kwargs):
        # A spare (heads, dim) slot per layer breaks the dense row.
        shape = tuple(kwargs["kvcache_shape"])
        layers = kwargs["num_layers"]
        big = torch.zeros((shape[0], layers, 3) + shape[1:], dtype=kwargs["dtype"])
        calls["mha_backing"] = big
        return ([big[:, i, 0] for i in range(layers)],
                [big[:, i, 1] for i in range(layers)])

    monkeypatch.setattr(stub, "alloc_kv_cache", alloc_padded_rows)
    module = _inject_mha(SeamMHATokenToKVPool)

    # Without speculative decoding the pool still builds, with no tables.
    pool = _make_mha_pool(module)
    assert not hasattr(pool, "data_ptrs")

    with pytest.raises(NotImplementedError, match="cannot copy KV"):
        _make_mha_pool(module, enable_kv_cache_copy=True)


def test_seam_contiguous_move_keeps_native_kernel_path(elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module, enable_kv_cache_copy=True)

    assert pool._kv_copy_config["num_locs_upper"] == 256
    assert pool.native_warmup_calls == 1
    for buf in (*pool.k_buffer, *pool.v_buffer):
        buf.copy_(torch.arange(buf.numel(),
                               dtype=buf.dtype).reshape(buf.shape))
    src = torch.tensor([2, 4], dtype=torch.int64)
    tgt = torch.tensor([6, 1], dtype=torch.int64)
    expected_k, expected_v = _reference_move(pool.k_buffer, pool.v_buffer,
                                             tgt, src)

    pool.move_kv_cache(tgt, src)

    assert pool.native_kernel_moves == 1
    for view, expected in zip((*pool.k_buffer, *pool.v_buffer),
                              (*expected_k, *expected_v)):
        assert torch.equal(view, expected)


def test_seam_interleaved_buf_infos_refused(interleaved_elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    with pytest.raises(NotImplementedError,
                       match="per-layer contiguous regions"):
        pool.get_contiguous_buf_infos()


def test_seam_contiguous_buf_infos_stay_native(elastic_env):
    module = _inject_mha(SeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
    buffers = (*pool.k_buffer, *pool.v_buffer)
    assert ptrs == [t.data_ptr() for t in buffers]
    assert lens == [
        (pool.size + pool.page_size) * t[0].numel() * t.element_size()
        for t in buffers
    ]
    assert item_lens == [
        pool.page_size * t[0].numel() * t.element_size() for t in buffers
    ]


def test_pre_seam_interleaved_buf_infos_refused(interleaved_elastic_env):
    module = _inject_mha(PreSeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    with pytest.raises(NotImplementedError,
                       match="per-layer contiguous regions"):
        pool.get_contiguous_buf_infos()


def test_pre_seam_contiguous_buf_infos_stay_native(elastic_env):
    module = _inject_mha(PreSeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    ptrs, _, _ = pool.get_contiguous_buf_infos()
    assert ptrs == [t.data_ptr() for t in (*pool.k_buffer, *pool.v_buffer)]


@pytest.mark.parametrize("interleaved", [False, True], ids=["per-layer", "interleaved"])
def test_pre_seam_pool_skips_copy_setup_when_disabled(monkeypatch, interleaved):
    env = _make_elastic_env(monkeypatch, interleaved)
    module = _inject_mha(PreSeamMHATokenToKVPool)

    pool = _make_mha_pool(module)

    elastic_k, elastic_v = env["mha_buffers"]
    assert pool.k_buffer is elastic_k
    assert pool.v_buffer is elastic_v
    assert pool.native_warmup_calls == 0
    for attr in ("data_ptrs", "data_strides", "k_data_ptrs", "v_data_ptrs"):
        assert not hasattr(pool, attr)


class KVCache:
    def __init__(
        self,
        size,
        page_size,
        dtype,
        layer_num,
        device,
        enable_memory_saver,
        start_layer,
        end_layer,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.layer_num = layer_num
        self.device = device
        self.start_layer = start_layer or 0
        self.end_layer = end_layer or layer_num - 1


class MLATokenToKVPool(KVCache):
    # Set by the elastic subclass constructor; declared for mypy.
    use_dsa: bool
    dsa_kv_cache_store_fp8: bool
    kv_buffer: list[torch.Tensor]

    def native_write_gate(self):
        """Mirrors the sglang 0.5.13+ set_kv_buffer entry assertion."""
        assert not self.dsa_kv_cache_store_fp8
        return self.use_dsa

    def get_contiguous_buf_infos(self):
        # Mirrors the native MLA (ptrs, lens, item_lens) math.
        ptrs = [t.data_ptr() for t in self.kv_buffer]
        lens = [t.nbytes for t in self.kv_buffer]
        item_lens = [t[0].nbytes * self.page_size for t in self.kv_buffer]
        return ptrs, lens, item_lens

    def get_kv_size_bytes(self):
        return 0


def _inject_mla():
    module: Any = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    module.KVCache = KVCache
    module.MLATokenToKVPool = MLATokenToKVPool
    assert ElasticMLAMemoryPoolPatch().inject_elastic_mla_mem_pool(module)
    return module


def _make_mla_pool(module, dtype=torch.float16, **kwargs):
    return module.ElasticMLATokenToKVPool(
        8, 4, dtype, 4, 2, 2, "cpu", False, **kwargs
    )


@pytest.mark.parametrize("start, expected", [(None, (0, 1)), (13, (13, 14))])
def test_mla_hicache_uses_global_layer_ids_without_separate_scales(elastic_env, start, expected):
    pool = _make_mla_pool(_inject_mla(), start_layer=start)
    assert pool.model_layer_ids == expected
    assert pool.kv_scale_buffer is None


def test_mla_pool_sets_renamed_dsa_attributes(elastic_env):
    module = _inject_mla()

    pool = _make_mla_pool(module)

    assert pool.use_dsa is False
    assert pool.dsa_kv_cache_store_fp8 is False
    assert pool.kv_cache_dim == 6
    assert pool.native_write_gate() is False
    assert elastic_env["alloc_kv_cache"]["kvcache_shape"] == (12, 1, 6)


@pytest.mark.parametrize("replicated", [False, True])
def test_mla_preserves_native_layout_options(elastic_env, replicated):
    module = _inject_mla()
    pool = module.ElasticMLATokenToKVPool(
        8, 4, torch.float8_e4m3fn, 4, 2, 2, "cpu", False,
        None, None, True, 8, dcp_replicated=replicated,
    )
    assert pool.use_dsa and pool.dsa_kv_cache_store_fp8
    assert pool.kv_cache_dim == 8
    assert pool.dcp_replicated is replicated
    assert elastic_env["alloc_kv_cache"]["kvcache_shape"] == (12, 1, 8)


def test_mla_interleaved_buf_infos_refused(interleaved_elastic_env):
    module = _inject_mla()

    pool = _make_mla_pool(module)

    with pytest.raises(NotImplementedError,
                       match="per-layer contiguous regions"):
        pool.get_contiguous_buf_infos()


def test_mla_contiguous_buf_infos_stay_native(elastic_env):
    module = _inject_mla()

    pool = _make_mla_pool(module)

    ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
    assert ptrs == [t.data_ptr() for t in pool.kv_buffer]
    assert lens == [t.nbytes for t in pool.kv_buffer]
    assert item_lens == [t[0].nbytes * pool.page_size for t in pool.kv_buffer]


@pytest.mark.parametrize("size,page_size,logical,backing", [
    (8192, 64, 129, 143), (16320, 64, 256, 256), (8192, 32, 257, 285),
])
def test_mla_manager_capacity_uses_page_count(elastic_env, size, page_size, logical, backing):
    module = _inject_mla()

    module.ElasticMLATokenToKVPool(
        size, page_size, torch.float16, 512, 64, 1, "cpu", False
    )

    manager_args, manager_kwargs = elastic_env["get_kv_cache_manager"]
    assert manager_args[:2] == (backing, page_size)
    assert manager_kwargs["pool_name"] == "mla"
    assert manager_kwargs["logical_num_blocks"] == logical
    # The backing tensor remains measured in token rows.
    assert elastic_env["alloc_kv_cache"]["kvcache_shape"] == (size + page_size, 1, 576)


def test_mla_manager_small_capacity_has_one_physical_page(elastic_env):
    module = _inject_mla()

    module.ElasticMLATokenToKVPool(
        1024, 64, torch.float16, 512, 64, 1, "cpu", False
    )

    manager_args, manager_kwargs = elastic_env["get_kv_cache_manager"]
    # 17 logical blocks occupy less than the default 2 MiB physical page.
    # 29 backing blocks retain one page after PageAllocator rounds down.
    assert manager_args[:2] == (29, 64)
    assert manager_kwargs["logical_num_blocks"] == 17


@pytest.mark.parametrize("size,page_size,logical", [
    (8192, 64, 129), (16320, 64, 256), (8192, 32, 257),
])
def test_mla_manager_never_hands_out_backing_padding_ids(
        elastic_env, size, page_size, logical):
    from kvcached.integration.sglang import patches

    module = _inject_mla()

    module.ElasticMLATokenToKVPool(
        size, page_size, torch.float16, 512, 64, 1, "cpu", False
    )

    manager_args, manager_kwargs = elastic_env["get_kv_cache_manager"]
    num_blocks, block_size, cell_size = manager_args[:3]
    assert num_blocks >= logical
    block_bytes = block_size * cell_size
    physical_page = patches.get_page_size_for_block(block_bytes, patches.PAGE_SIZE)
    extent = num_blocks * block_bytes // physical_page * physical_page
    assert extent >= logical * block_bytes
    bound = manager_kwargs["max_block_id"]
    served = range(min(bound, extent // block_bytes))
    assert len(served) == logical

    # The native writers assert token indices below size + page_size
    # (memory_pool.py set_kv_buffer / set_mla_kv_buffer); block id b
    # spans rows [b * page_size, (b + 1) * page_size).
    assert served
    assert (max(served) + 1) * page_size <= size + page_size
    # The Mamba pool hides its padding ids the same way (#614).
    assert manager_kwargs["max_block_id"] == logical


@pytest.mark.parametrize("block_mib,explicit_mb,backing", [
    (4, None, 17), (2.5, None, 20), (4, 6, 18), (2.5, 10, 20),
])
def test_mla_capacity_uses_selected_physical_page(
        elastic_env, monkeypatch, block_mib, explicit_mb, backing):
    from kvcached.integration.sglang import patches

    mib = 1024 * 1024
    monkeypatch.delenv("KVCACHED_PAGE_SIZE_MB", raising=False)
    if explicit_mb is not None:
        monkeypatch.setenv("KVCACHED_PAGE_SIZE_MB", str(explicit_mb))
    configured_page = (explicit_mb or 2) * mib
    monkeypatch.setattr(patches, "PAGE_SIZE", configured_page)
    block_bytes = int(block_mib * mib)
    dimension = block_bytes // 16 // torch.float16.itemsize
    module = _inject_mla()

    module.ElasticMLATokenToKVPool(
        256, 16, torch.float16, dimension - 64, 64, 1, "cpu", False
    )

    manager_args, manager_kwargs = elastic_env["get_kv_cache_manager"]
    assert manager_args[:3] == (backing, 16, block_bytes // 16)
    assert manager_kwargs["logical_num_blocks"] == 17
    assert patches.PAGE_SIZE == configured_page


def test_mla_pool_uses_dsa_fp8_layout(elastic_env):
    module = _inject_mla()

    pool = _make_mla_pool(
        module,
        dtype=torch.float8_e4m3fn,
        override_kv_cache_dim=16,
        use_dsa=True,
    )

    assert pool.use_dsa is True
    assert pool.dsa_kv_cache_store_fp8 is True
    assert pool.kv_cache_dim == 16
    assert elastic_env["alloc_kv_cache"]["kvcache_shape"] == (12, 1, 16)


def test_mla_pool_fp8_flag_requires_override_dim(elastic_env):
    module = _inject_mla()

    pool = _make_mla_pool(module, dtype=torch.float8_e4m3fn, use_dsa=True)

    # Native derivation on every version since 0.5.9: without
    # override_kv_cache_dim the fp8 store flag stays off and the pool
    # keeps the kv_lora_rank + qk_rope_head_dim layout.
    assert pool.dsa_kv_cache_store_fp8 is False
    assert pool.kv_cache_dim == 6
    assert pool.native_write_gate() is True
