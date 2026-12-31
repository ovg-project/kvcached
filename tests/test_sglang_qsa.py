# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Layer-major compressed index layout and physical ownership, without CUDA."""

import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from kvcached.integration import sglang
from kvcached.integration.sglang import patches, qsa


@pytest.mark.parametrize("compressed_dtype", [None, torch.bfloat16, torch.float8_e4m3fn])
def test_compressed_allocation_uses_index_storage_dtype(monkeypatch, compressed_dtype):
    full = Mock()
    full_pool = SimpleNamespace(kvcached_allocator=full, enable_custom_mem_pool=False,
                                k_buffer=[torch.empty(0)])
    pool = SimpleNamespace(full_kv_pool=full_pool, index_state_dtype=torch.bfloat16,
                           qsa_index_kv_heads=1, qsa_index_head_dim=4,
                           qsa_compress_ratio=4, qsa_compressed_capacity=16)
    if compressed_dtype is not None:
        pool.qsa_compressed_dtype = compressed_dtype
    dtype = compressed_dtype or torch.bfloat16
    options = dict(full_attention_layer_ids=[3], page_size=4, size=60)
    api = Mock()
    api.create_kv_tensors.side_effect = lambda size, *a, **kw: [torch.empty(size, dtype=torch.uint8)]
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 64)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())

    with qsa._CompressedAllocation(pool, options) as allocation:
        pending = torch.zeros((1, 64), dtype=pool.index_state_dtype)
        pool.qsa_rope_position_buffer = torch.zeros((8, 3), dtype=torch.int64)
        if dtype != pool.index_state_dtype:
            torch.zeros((1, 64), dtype=pool.index_state_dtype)
        api.create_kv_tensors.assert_not_called()
        compressed = torch.zeros((1, 64), dtype=dtype)

    assert pending.dtype == torch.bfloat16
    assert compressed is allocation.backing.flat
    assert compressed.dtype == dtype
    assert allocation.backing.leases.native_page_bytes == 4 * dtype.itemsize
    assert api.create_kv_tensors.call_args.args[0] == compressed.nbytes


@pytest.mark.parametrize("key_width,value_width", [(0, 0), (8, 8), (96, 96), (128, 64)])
def test_fp4_pool_rejects_unsupported_geometry_before_allocation(key_width, value_width):
    pool = qsa._fp4_qsa_pool(object, {})()
    pool.head_dim, pool.v_head_dim = key_width, value_width
    with pytest.raises(qsa.KVCachedConfigError, match="equal power-of-two"):
        pool._create_quantized_buffers()


def test_fp4_pool_rejects_changed_scale_geometry_before_allocation():
    pool = qsa._fp4_qsa_pool(object, {})()
    pool.head_dim = 256
    pool.quant_method = SimpleNamespace(SCALE_BLOCK_SIZE=32)
    with pytest.raises(qsa.KVCachedConfigError, match="one E4M3 scale per 16"):
        pool._create_quantized_buffers()


def test_fp4_qsa_layout_matches_native_recipe_on_cpu(monkeypatch):
    recipes = pytest.importorskip("sglang.srt.layers.quantization.fp4_kv_cache_quant_method")
    if not hasattr(recipes, "FP4E4M3Block16KVCacheMethod"):
        pytest.skip("SGLang does not provide the Qwen4 FP4 KV recipe")
    method = recipes.FP4E4M3Block16KVCacheMethod()
    api = SimpleNamespace(create_kv_tensors=lambda size, *a, **kw: [torch.empty(size, dtype=torch.uint8)])
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 4096)

    class CPUFullPool:
        _packed_kv_width: int
        store_dtype: torch.dtype
        dq_k_buffer: torch.Tensor | None
        dq_v_buffer: torch.Tensor | None
        native_k_scale_buffer: torch.Tensor | None
        native_v_scale_buffer: torch.Tensor | None
        device = "cpu"
        quant_method = method
        head_dim = v_head_dim = 256
        head_num = layer_num = 2
        page_size, size = 64, 128

        def _create_buffers_elastic(self):
            def allocate():
                return [torch.empty((self.size + self.page_size, self.head_num, self._packed_kv_width),
                                    dtype=self.store_dtype) for _ in range(self.layer_num)]

            self.k_buffer, self.v_buffer = allocate(), allocate()

        def _check_quantized_buffer_access_requirements(self):
            assert self.dq_k_buffer is self.dq_v_buffer is None
            assert self.native_k_scale_buffer is self.native_v_scale_buffer is None

    options = dict(qsa_compress_ratio=4, qsa_index_kv_heads=1, qsa_index_head_dim=128,
                   qsa_indexer_dtype=torch.float8_e4m3fn)
    pool = qsa._fp4_qsa_pool(CPUFullPool, options)()
    pool._create_quantized_buffers()
    rows = pool.size + pool.page_size
    reference = method.create_buffers(rows, pool.head_num, pool.head_dim, pool.layer_num, pool.device)
    for name in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        actual = getattr(pool, name)
        assert [(x.shape, x.dtype, x.stride()) for x in actual] == [
            (x.shape, x.dtype, x.stride()) for x in reference[name]
        ]
    assert pool._qsa_storage.flat.shape == (pool.layer_num, rows // 4 * 128)
    assert pool._qsa_storage.flat.dtype == torch.float8_e4m3fn


@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fp4_scale_planes_follow_full_page_lifetime(monkeypatch, index_dtype):
    manager = Mock()
    manager.page_allocator.get_num_reserved_pages.return_value = 0
    manager.available_size.return_value = 64
    manager._memory_limit_page_bundle_bytes.return_value = 64  # one layer of physical pages
    full = Mock()
    full.page_allocator.get_num_reserved_pages.return_value = 0
    full._memory_limit_page_bundle_bytes.return_value = 64

    def make_manager(*args, permanent_block_ids, **kwargs):
        manager.permanent_block_ids = set(permanent_block_ids)
        return manager

    api = SimpleNamespace(create_kv_tensors=lambda size, *a, **kw: [torch.full((size,), 255, dtype=torch.uint8)],
                          get_kv_cache_manager=make_manager)
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 64)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    pages, layers, page_size = 32, 2, 4
    storage = qsa._QSAStorage((layers, pages * 8), index_dtype, "cpu", pages,
                              scale_shape=(pages * page_size, 2, 3))
    pool = SimpleNamespace(qsa_compress_ratio=4, qsa_index_kv_heads=1, qsa_index_head_dim=8,
                           full_kv_pool=SimpleNamespace(kvcached_allocator=full, _qsa_storage=storage))
    backing = qsa.QSAIndexBacking(pool, storage.flat.shape, index_dtype, "cpu", page_size, pages)
    assert backing.flat.data_ptr() == storage.flat.data_ptr()
    assert all(t.is_contiguous() and t.dtype == torch.uint8 for t in storage.k_scales + storage.v_scales)
    assert backing.available_size() == pages - 1
    manager.alloc_exact.side_effect = lambda ids: None
    assert not backing.acquire([17])
    assert not backing.leases.live
    manager.alloc_exact.side_effect = lambda ids: list(ids)
    assert backing.acquire([16, 17])
    storage.flat.view(layers, pages, -1)[:, 17].view(torch.uint8).fill_(42)
    planes = storage.k_scales + storage.v_scales
    for n, plane in enumerate(planes):
        plane[17 * page_size:18 * page_size].fill_(n + 7)
    # Calculate the physical IDs from the real index and scale tensor views,
    # independently of the lease mapper. Each row may span multiple pages.
    def physical_ids(page):
        rows = list(storage.flat.view(layers, pages, -1)[:, page].unbind())
        rows.extend(plane[page * page_size:(page + 1) * page_size] for plane in planes)
        physical: set[int] = set()
        for row in rows:
            start = row.data_ptr() - storage.raw_pages.data_ptr()
            physical.update(range(start // storage.physical, (start + row.nbytes - 1) // storage.physical + 1))
        return physical - manager.permanent_block_ids - {0}

    owned16, owned17 = physical_ids(16), physical_ids(17)
    assert owned16 & owned17
    backing.release([16])
    freed = {p for call in manager.free.call_args_list for p in call.args[0]}
    assert freed == owned16 - owned17
    manager.free.reset_mock()
    assert backing.available_size() == pages - 2
    assert all(plane[17 * page_size:18 * page_size].eq(n + 7).all() for n, plane in enumerate(planes))
    assert storage.flat.view(layers, pages, -1)[:, 17].view(torch.uint8).eq(42).all()
    backing.release([17])
    manager.free.assert_called_once_with(sorted(owned17))
    assert backing.available_size() == pages - 1
    assert not backing.leases.live and not backing.leases.refs


@pytest.mark.parametrize("index_width,scale_width", [(16, 4), (12, 5), (80, 3)])
def test_shrink_counts_distinct_full_pages_across_unequal_planes(monkeypatch, index_width, scale_width):
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    api = SimpleNamespace(create_kv_tensors=lambda size, *a, **kw: [torch.empty(size, dtype=torch.uint8)])
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 64)
    layers, pages = 2, 67
    storage = qsa._QSAStorage((layers, pages * index_width), torch.uint8, "cpu", pages,
                              scale_shape=(pages, 1, scale_width))
    planes = [*storage.flat.view(layers, pages, index_width).unbind(), *storage.k_scales, *storage.v_scales]
    pins = frozenset(storage.padding_pages())
    leases = SWABacking(Mock(permanent_block_ids=pins - {0}), native_pages=pages * storage.tiles_per_page,
                        native_page_bytes=storage.tile_bytes, physical_page_bytes=storage.physical,
                        permanent_pages=pins)

    def backing_pages(page):
        result: set[int] = set()
        for plane in planes:
            row = plane[page]
            start = row.data_ptr() - storage.raw_pages.data_ptr()
            result.update(range(start // 64, (start + row.nbytes - 1) // 64 + 1))
        return result - pins

    live = set(range(1, pages))
    assert leases.acquire(storage.tiles(live))
    for removed in (set(), set(range(3, pages, 3)), set(range(2, pages))):
        leases.release(storage.tiles(removed))
        live -= removed
        owners, _ = storage.shrink_geometry(leases)
        assert owners == Counter(physical for page in live for physical in backing_pages(page))


@pytest.mark.parametrize("pages,initial,excess,expected_evictions,expected_steps", [
    (4097, [1535, 3001], 4, 1, [1]),
    (32769, list(range(1024, 32768, 1024)), 60, 20, [12, 5, 2, 1]),
    (32769, [*range(1034, 1046), *range(2048, 32768, 1024), *range(1046, 1056)],
     60, 32, [12, 12, 5, 2, 1]),
    (32769, [*range(1034, 1070), *range(2048, 32768, 1024), *range(1070, 1080)],
     60, 56, [12, 12, 12, 12, 5, 2, 1]),
])
def test_fp4_shrink_batches_split_rows(monkeypatch, pages, initial, excess, expected_evictions, expected_steps):
    from kvcached.integration.sglang.dsv4_backing import SWABacking

    physical = 2 << 20
    api = SimpleNamespace(create_kv_tensors=lambda size, *a, **kw: [torch.empty(size, dtype=torch.uint8)])
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", physical)
    storage = qsa._QSAStorage((1, pages * 2048), torch.uint8, "cpu", pages, scale_shape=(pages, 1, 4096))
    pins = frozenset(storage.padding_pages())
    manager = Mock(permanent_block_ids=pins - {0}, page_size=physical, block_mem_size=physical)
    leases = SWABacking(manager, native_pages=pages * storage.tiles_per_page, native_page_bytes=storage.tile_bytes,
                        physical_page_bytes=physical, permanent_pages=pins)
    victims = list(initial)
    scheduler = Mock(token_to_kv_pool_allocator=None)
    scheduler.tree_cache = SimpleNamespace(page_size=64, full_evictable_size=lambda: 64 * len(victims))
    companion = object.__new__(qsa.QSAIndexBacking)
    companion.leases, companion.storage = leases, storage
    # No live tile: nothing for a shrink to evict.
    assert companion.shrink_geometry() == ({}, storage.max_pages_per_run, -(-physical // storage.tile_bytes))
    assert leases.acquire(storage.tiles(victims))
    target = len(leases.refs) - excess
    manager.shrink_excess_pages.side_effect = lambda: max(0, len(leases.refs) - target)
    reclaimer = patches._CompanionShrinkReclaimer(scheduler, companion)
    steps = []
    while vote := reclaimer.shrink_tokens():
        count, remainder = divmod(vote, 64)
        assert not remainder and 0 < count <= len(victims)
        leases.release(storage.tiles(victims[:count]))
        del victims[:count]
        steps.append(count)
    assert steps == expected_steps, (steps, excess + target - len(leases.refs))
    assert len(leases.refs) == target
    assert victims == initial[expected_evictions:]
    assert leases.live == storage.tiles(victims)
    if excess == 4:
        manager.free.assert_called_once_with([1, 6, 7, 15])


def test_qsa_initializer_checks_pipeline_size_before_allocating(monkeypatch):
    memory_pool = SimpleNamespace(ElasticMHATokenToKVPool=object)
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.memory_pool", memory_pool)
    parallel = SimpleNamespace(get_pipeline_model_parallel_world_size=lambda: 2)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", parallel)
    monkeypatch.setattr(sglang, "interfaces", SimpleNamespace(), raising=False)
    monkeypatch.setattr(qsa, "enable_kvcached", lambda: True)
    monkeypatch.setattr("kvcached.integration.sglang.scheduler.rank_coordination.installed", lambda: False)

    initialize = qsa.qsa_initializer(object)
    with pytest.raises(qsa.KVCachedConfigError, match="pipeline parallel size 1"):
        initialize(object(), device="cuda")


def test_pipeline_rejects_lazy_mamba_tracking_before_allocation(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.memory_pool",
                        SimpleNamespace(ElasticMHATokenToKVPool=object))
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.static_kv_storage",
                        SimpleNamespace(StaticKVStorage=SimpleNamespace(take_decode=lambda: None)))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context",
                        SimpleNamespace(get_exec=lambda: SimpleNamespace(mamba=SimpleNamespace(
                            enable_mamba_extra_buffer_lazy=True)), get_memory=Mock()))
    monkeypatch.setattr(sglang, "interfaces", SimpleNamespace(), raising=False)
    monkeypatch.setattr(qsa, "enable_kvcached", lambda: True)
    monkeypatch.setattr("kvcached.integration.sglang.rank_groups.pipeline_stages", lambda: 2)
    monkeypatch.setattr("kvcached.integration.sglang.scheduler.rank_coordination.installed", lambda: True)
    monkeypatch.setattr("kvcached.integration.sglang.scheduler.config.rank_coordination_fallback_reason", lambda: None)
    with pytest.raises(qsa.KVCachedConfigError, match="use --mamba-radix-cache-strategy extra_buffer"):
        qsa.qsa_initializer(object)(object(), device="cuda")


def test_decode_reservation_reuses_exact_pages_and_returns_only_unused_ones():
    backing = object.__new__(qsa.QSAIndexBacking)
    backing.flat = torch.empty(0)
    backing._pp_decode_pages = []
    backing.full_manager = Mock()
    backing.full_manager.alloc_packed.side_effect = [[8, 19], None]
    freed: list[int] = []
    backing.full_manager.free.side_effect = freed.extend

    assert backing.reserve_pipeline_decode(2)
    assert backing.reserve_pipeline_decode(1)
    assert not backing.reserve_pipeline_decode(3)
    with pytest.raises(qsa.KVCachedConfigError, match="exceeded"):
        backing.take_pipeline_decode(3)
    assert backing.take_pipeline_decode(1) == [8]
    backing.release_pipeline_decode()
    backing.release_pipeline_decode()
    assert freed == [19]
    assert [call.args for call in backing.full_manager.alloc_packed.call_args_list] == [(2,), (1,)]


def test_shared_index_tiles_are_mapped_and_zeroed_once(monkeypatch):
    raw = torch.full((320,), 255, dtype=torch.uint8)
    manager = Mock(permanent_block_ids={2})
    manager.page_allocator.get_num_reserved_pages.return_value = 1
    manager._memory_limit_page_bundle_bytes.return_value = 64  # one layer of physical pages
    manager.exact_recovery_quote.return_value = None
    manager.page_allocator.get_avail_physical_bytes.return_value = 0
    full = Mock()
    full.exact_recovery_quote.return_value = (0, [], 0)
    full.page_allocator.get_num_reserved_pages.return_value = 0
    manager.available_size.return_value = 3
    manager.alloc_exact.side_effect = [None, [1, 3], [1, 3]]
    api = SimpleNamespace(create_kv_tensors=Mock(return_value=[raw]),
                          get_kv_cache_manager=Mock(return_value=manager))
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 64)
    current_stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    fence = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", fence)

    pool = SimpleNamespace(qsa_compress_ratio=4, qsa_index_kv_heads=1, qsa_index_head_dim=4,
                           full_kv_pool=SimpleNamespace(kvcached_allocator=full))
    backing = qsa.QSAIndexBacking(pool, (2, 72), torch.bfloat16, "cpu", 4, 18)
    # Two 8-byte native padding slots occupy the permanently mapped tiles.
    assert backing.leases.physical_demand(15) == 1
    assert api.get_kv_cache_manager.call_args.kwargs["permanent_block_ids"] == (2,)
    assert not raw[:64].any() and not raw[128:192].any()
    assert (raw[64:128] == 255).all() and (raw[256:] == 255).all()
    with pytest.raises(qsa.KVCachedConfigError):
        backing.acquire([18])
    assert not backing.acquire([8]) and not backing.leases.live
    assert backing.acquire([8])
    manager.alloc_exact.assert_called_with([1, 3])
    rows = backing.flat.view(2, 18, 4)
    assert not rows[:, 8:10].any()
    rows[:, 8] = 42
    assert backing.acquire([9]) and (rows[:, 8] == 42).all()
    rows[:, 9] = 17
    backing.release([8])
    assert (rows[:, 9] == 17).all()
    fence.assert_not_called()
    manager.free.assert_not_called()
    backing.clear()
    manager.trim.assert_called_once()
    fence.assert_not_called()
    manager.free.assert_called_once_with([1, 3])
    manager.trim_selected_reserves.assert_not_called()
    assert backing.acquire([8]) and not rows[:, 8:10].any()
    assert (raw[256:] == 255).all()

    full.exact_recovery_quote.return_value = (64, [], 0)
    manager.exact_recovery_quote.return_value = (64, [], 0)
    manager.page_allocator.get_avail_physical_bytes.return_value = 64
    assert not backing.can_acquire([16])
    manager.page_allocator.get_avail_physical_bytes.return_value = 128
    assert backing.can_acquire([16])


def test_first_decode_miss_survives_smaller_successful_reservation():
    backing = object.__new__(qsa.QSAIndexBacking)
    backing.full_manager = Mock()
    backing.failed_decode = ()

    def reserve(count, *, packed):
        assert packed
        backing._decode_attempt = tuple(range(1, count + 1))
        return count == 1

    backing.full_manager.try_to_reserve.side_effect = reserve
    assert not backing.reserve_decode(3, packed=True)
    assert not backing.reserve_decode(2, packed=True)
    assert backing.reserve_decode(1, packed=True)
    assert backing.failed_decode == (1, 2, 3)
    assert backing._decode_attempt is None


@pytest.mark.parametrize(("prefill_bytes", "decode_bytes"), [(0, 64), (96, 32)])
def test_fallback_decode_and_prefill_publish_the_larger_shortfall(monkeypatch, prefill_bytes, decode_bytes):
    backing = object.__new__(qsa.QSAIndexBacking)
    req = object()
    backing.full_manager = Mock(group_id=4)
    backing.failed_prefill = ((id(req),), (8,))
    backing.failed_decode = (12, 13)
    backing.posted_bytes = 0
    prices = Mock(side_effect=[0, prefill_bytes, decode_bytes])
    monkeypatch.setattr(backing, "_demand_bytes", prices)
    publish = Mock()
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", SimpleNamespace(set_kv_demand=publish))
    failed = SimpleNamespace(requests=(req,), requested=1)
    backing.post_demand(5, allocated=1, failed=failed, prefill_need=4)
    assert [c.args for c in prices.call_args_list] == [(5,), (4, (8,)), (3, (12, 13))]
    publish.assert_called_once_with(max(prefill_bytes, decode_bytes), 4)
    assert not backing.failed_decode and backing.failed_prefill == ((), ())


@pytest.mark.parametrize(("all_reused", "matching_batch", "admission_blocks", "expected"), [
    (False, True, 0, 128), (True, True, 0, 32), (False, False, 0, 0),
    (False, True, 5, 256),
])
def test_report_prices_only_the_native_failed_batch(monkeypatch, all_reused, matching_batch, admission_blocks, expected):
    req = object()
    full = Mock(group_id=4, reserved_blocks=[], _priority_reserve_debt=0)
    full.demand_pages.return_value = 0
    full.take_step_alloc_blocks.return_value = 1
    full._memory_limit_page_bundle_bytes.return_value = 64
    full.page_allocator.get_num_reserved_pages.return_value = 0
    full.exact_recovery_quote.return_value = None
    index = Mock(permanent_block_ids={3})
    index.page_allocator.get_num_reserved_pages.return_value = 0
    index._memory_limit_page_bundle_bytes.return_value = 64  # one layer of physical pages
    raw = torch.empty(448, dtype=torch.uint8)
    api = SimpleNamespace(create_kv_tensors=Mock(return_value=[raw]), get_kv_cache_manager=Mock(return_value=index))
    monkeypatch.setattr(sglang, "interfaces", api, raising=False)
    monkeypatch.setattr(qsa, "PAGE_SIZE", 64)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    pool = SimpleNamespace(qsa_compress_ratio=4, qsa_index_kv_heads=1, qsa_index_head_dim=4,
                           full_kv_pool=SimpleNamespace(kvcached_allocator=full))
    backing = qsa.QSAIndexBacking(pool, (2, 104), torch.bfloat16, "cpu", 4, 26)
    full._block_backing = backing
    index.alloc_exact.side_effect = [None, [1, 4], [2, 5], [6]]
    monkeypatch.setattr(patches, "_sglang_demand_manager", lambda _: full)
    monkeypatch.setattr(patches, "_sglang_dsv4_demand_allocator", lambda _: None)
    monkeypatch.setattr(patches._SGLANG_DEMAND, "open", True, raising=False)
    monkeypatch.setattr(patches._SGLANG_DEMAND, "allocation_miss", None, raising=False)
    monkeypatch.setattr(patches._SGLANG_DEMAND, "prefill_miss", admission_blocks or None, raising=False)
    monkeypatch.setattr(patches._SGLANG_DEMAND, "prefill_input_blocks", 1, raising=False)
    monkeypatch.setattr(patches._SGLANG_DEMAND, "need_overlap", 1, raising=False)
    with patches._sglang_prefill_requests([req]):
        assert not backing.acquire([8, 16])
    with patches._sglang_prefill_requests([req if matching_batch else object()]):
        patches._sglang_capacity_miss(None, 2, "pages", full)

    # Decode reused one of the failed IDs. Only ID 16 still needs index tiles.
    assert backing.acquire([8])
    full.page_allocator.get_num_reserved_pages.return_value = 1
    index.exact_recovery_quote.return_value = (128, [], 0)
    index.page_allocator.get_avail_physical_bytes.return_value = -64
    if all_reused:
        # Both prior IDs are live; replacing one full page at negative
        # headroom still needs a grant, even after returning idle tile 6.
        assert backing.acquire([16])
        assert backing.acquire([24])
        backing.release([24])
        index.free.assert_called_with([6])
        assert 6 not in backing.leases.refs and 6 not in backing.leases.permanent_pages
        full.demand_pages.return_value = 1
        full.page_allocator.get_num_reserved_pages.return_value = 0
        index.page_allocator.get_num_reserved_pages.return_value = 1
        index.exact_recovery_quote.return_value = (0, [6], 0)
        index.page_allocator.get_avail_physical_bytes.return_value = -32

    publish = Mock()
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", SimpleNamespace(set_kv_demand=publish))
    if admission_blocks:
        # A second request hit NO_TOKEN, so its forecast includes the selected
        # inputs above. It needs a full bundle as well as their exact tiles.
        full.demand_pages.side_effect = lambda n, **_: 2 if n >= admission_blocks else 0
    patches._sglang_post_demand(SimpleNamespace(), admission_blocks)
    full.demand_pages.assert_called_with(max(3, admission_blocks), include_reserves=False)
    if matching_batch:
        index.exact_recovery_quote.assert_called_with([] if all_reused else [2, 5])
        publish.assert_called_once_with(expected, 4)
    else:
        index.exact_recovery_quote.assert_not_called()
        publish.assert_not_called()
    assert backing.failed_prefill == ((), ())
    # An idle poll does not price the old batch or evict on its behalf.
    full.demand_pages.return_value = 0
    index.exact_recovery_quote.reset_mock()
    backing.post_demand(0)
    index.exact_recovery_quote.assert_not_called()
    if expected:
        publish.assert_called_with(0, 4)

@pytest.mark.parametrize("local_miss", [True, False])
def test_prepare_miss_keeps_borrowed_prefix_and_continuation(local_miss):
    from kvcached.integration.sglang.scheduler.prefill_transaction import (
        PrefillAllocationMiss,
        PrefillAllocationTransaction,
    )

    def request(row, slot):
        kv = SimpleNamespace(req_pool_idx=row, holds_kv=row is not None,
                             mamba_pool_idx=None if slot is None else torch.tensor(slot),
                             holds_mamba=slot is not None, mamba_ping_pong_track_buffer=None,
                             kv_allocated_len=4 if row else 0, kv_committed_len=4 if row else 0)
        return SimpleNamespace(kv=kv)

    old, fresh = request(2, 6), request(None, None)
    old.kv.mamba_ping_pong_track_buffer = torch.tensor([3, 4])
    old.kv.mamba_last_track_seqlen = 4
    old.kv.mamba_last_track_idx, old.kv.mamba_next_track_idx = 0, 1
    manager = Mock()
    pool = Mock()
    pool._aux_cache = None
    index = object.__new__(qsa.QSAIndexBacking)
    index.flat = torch.empty(0)
    pair = SimpleNamespace(_kvcached_qsa_index=index)
    allocator = SimpleNamespace(get_kvcache=lambda: pair)

    def alloc_extend():
        patches._sglang_journal_blocks(manager, [11])
        if local_miss:
            raise patches.KVCachePoolExhausted("index short")
        return [4, 11]  # A borrowed prefix tail followed by a new page.

    allocator.alloc_extend = alloc_extend
    batch = SimpleNamespace(reqs=[old, fresh], token_to_kv_pool_allocator=allocator,
                            req_to_token_pool=pool)
    transaction = PrefillAllocationTransaction.create(batch)
    assert transaction is not None

    def prepare():
        with transaction:
            fresh.kv.req_pool_idx, fresh.kv.holds_kv = 3, True
            fresh.kv.mamba_pool_idx, fresh.kv.holds_mamba = torch.tensor(7), True
            allocator.alloc_extend()
            old.kv.kv_committed_len = old.kv.mamba_last_track_seqlen = 8
            old.kv.mamba_last_track_idx, old.kv.mamba_next_track_idx = 1, 0

    if local_miss:
        with pytest.raises(PrefillAllocationMiss):
            prepare()
    else:
        prepare()
    transaction.rollback()  # All stages roll back a failed prepare before forward.

    manager.free.assert_called_once_with([11])
    pool.free.assert_called_once_with(fresh)
    pool.mamba_allocator.free.assert_called_once()
    assert pool.mamba_allocator.free.call_args.args[0].tolist() == [7]
    assert (old.kv.req_pool_idx, old.kv.mamba_pool_idx.item(), old.kv.kv_committed_len) == (2, 6, 4)
    assert fresh.kv.req_pool_idx is None and fresh.kv.mamba_pool_idx is None
    assert (old.kv.mamba_last_track_seqlen, old.kv.mamba_last_track_idx, old.kv.mamba_next_track_idx) == (4, 0, 1)
    assert old.kv.mamba_ping_pong_track_buffer.tolist() == [3, 4]

def test_new_runtime_uses_local_tp_and_pp_rank(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed", SimpleNamespace())
    ps = SimpleNamespace(tp_rank=1, tp_size=2, pp_rank=1)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=lambda: ps))
    assert patches._resolve_sglang_parallel_context() == (1, 2, 1)
