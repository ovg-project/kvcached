# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Elastic backing for SGLang's dense, layer-major QSA compressed keys."""

import functools
import itertools
import math
import weakref
from bisect import bisect_right
from typing import Any, Iterable

import torch
from torch.overrides import TorchFunctionMode

from kvcached.integration.patch_base import enable_kvcached
from kvcached.integration.sglang.dsv4_backing import SWABacking, plan_reserve_recovery
from kvcached.utils import PAGE_SIZE, KVCachedConfigError, get_page_size_for_block

_group_ids = itertools.count(30_000)


class _QSAStorage:
    """Dense, layer-major index and optional K/V scale planes in one VMM arena."""

    def __init__(self, shape, dtype, device, pages, *, scale_shape=None):
        from kvcached.integration.sglang import interfaces as kvi

        layers, width = shape
        index_bytes, remainder = divmod(width * dtype.itemsize, pages)
        if remainder or not index_bytes:
            raise KVCachedConfigError("QSA compressed rows must cover whole SGLang pages")
        self.pages = pages
        sizes = [index_bytes]
        if scale_shape:
            scale_bytes, remainder = divmod(math.prod(scale_shape), pages)
            if remainder or not scale_bytes:
                raise KVCachedConfigError("FP4 scale planes must cover every full KV page")
            sizes.extend((scale_bytes, scale_bytes))

        self.tile_bytes = math.gcd(*sizes)
        self.physical = get_page_size_for_block(self.tile_bytes, PAGE_SIZE)
        if self.tile_bytes > self.physical:
            raise KVCachedConfigError("A QSA tile exceeds the configured VMM page size")
        self.single_tile_planes = all(size == self.tile_bytes for size in sizes)
        self.planes = []
        end = 0
        for size in sizes:
            tiles = size // self.tile_bytes
            for _ in range(layers):
                self.planes.append((end, tiles))
                end += pages * tiles
        self.max_pages_per_run = self._max_pages_per_run()
        self.tiles_per_page = end // pages
        total = end * self.tile_bytes
        self.count = -(-total // self.physical)
        self.group = next(_group_ids)
        raw, = kvi.create_kv_tensors(self.count * self.physical, 1, str(device), 1,
                                     num_kv_buffers=1, group_id=self.group,
                                     unified_pool=True, page_size=self.physical)
        raw = raw.view(torch.uint8)
        self.raw_pages = raw[:self.count * self.physical].view(self.count, self.physical)
        index_end = layers * pages * index_bytes
        self.flat = raw[:index_end].view(dtype).view(shape)
        if scale_shape:
            scale_count = layers * math.prod(scale_shape)
            self.k_scales = list(raw[index_end:index_end + scale_count].view(layers, *scale_shape).unbind())
            self.v_scales = list(raw[index_end + scale_count:total].view(layers, *scale_shape).unbind())

    def tiles(self, ids):
        if self.single_tile_planes:
            return {start + i for start, _ in self.planes for i in ids}
        return {tile for start, count in self.planes for i in ids
                for tile in range(start + i * count, start + (i + 1) * count)}

    def _max_pages_per_run(self) -> int:
        total = 0
        for start, tiles in self.planes:
            row_bytes = tiles * self.tile_bytes
            # Row starts advance by row_bytes modulo the physical page size.
            # The last reachable offset gives the largest span in this plane.
            # Their sum bounds a full ID even when the maxima occur on different IDs.
            stride = math.gcd(row_bytes, self.physical)
            first = start * self.tile_bytes % stride
            last = first + self.physical - stride
            total += (last + row_bytes - 1) // self.physical + 1
        return total

    def shrink_geometry(self, leases):
        # Each plane starts with permanently mapped padding, so a reclaimable
        # physical page overlaps exactly one plane. Count distinct full KV IDs
        # on it, even if either boundary splits a row into partial tile groups.
        if self.single_tile_planes:
            return leases.refs, self.max_pages_per_run
        owners = {}
        for page, count in leases.refs.items():
            first = page * self.physical // self.tile_bytes
            start, width = self.planes[bisect_right(self.planes, (first, math.inf)) - 1]
            last = min(((page + 1) * self.physical - 1) // self.tile_bytes,
                       start + self.pages * width - 1)
            # Complete the partial boundary groups only when their ID is live.
            # Interior live IDs already contribute exactly width references.
            if first in leases.live:
                count += (first - start) % width
            if last in leases.live:
                count += width - 1 - (last - start) % width
            owners[page] = count // width
        return owners, self.max_pages_per_run

    def padding_pages(self):
        return {physical for tile in self.tiles((0,))
                for physical in range(tile * self.tile_bytes // self.physical,
                                      ((tile + 1) * self.tile_bytes - 1) // self.physical + 1)}


class QSAIndexBacking:
    def __init__(self, pool, shape, dtype, device, page_size, num_pages):
        from kvcached.integration.sglang import interfaces as kvi

        self.layers = shape[0]
        self.pages_per_layer = num_pages
        self.full_manager = weakref.proxy(pool.full_kv_pool.kvcached_allocator)
        self.failed_prefill: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
        self.failed_decode: tuple[int, ...] = ()
        self._decode_attempt: tuple[int, ...] | None = None
        self._pp_decode_pages: list[int] = []
        self.forward_stream = None
        self.posted_bytes = 0
        native_bytes = (page_size // pool.qsa_compress_ratio * pool.qsa_index_kv_heads
                        * pool.qsa_index_head_dim * dtype.itemsize)
        if shape[1] * dtype.itemsize != num_pages * native_bytes:
            raise KVCachedConfigError("QSA compressed rows must cover whole SGLang pages")
        storage = getattr(pool.full_kv_pool, "_qsa_storage", None)
        if storage is None:
            storage = _QSAStorage(shape, dtype, device, num_pages)
        elif tuple(storage.flat.shape) != tuple(shape) or storage.flat.dtype != dtype or storage.pages != num_pages:
            raise KVCachedConfigError("QSA index and FP4 scale planes disagree on the native layout")
        self.storage = storage
        self.flat = storage.flat
        self.raw_pages = storage.raw_pages
        pins = storage.padding_pages()
        manager = kvi.get_kv_cache_manager(storage.count, 1, storage.physical, 1, num_kv_buffers=1,
                                           group_id=storage.group, pool_name="qsa_compressed_k",
                                           max_block_id=storage.count, permanent_block_ids=tuple(sorted(pins - {0})),
                                           enable_page_prealloc=False)
        manager.wait_ready()
        self.leases = SWABacking(manager, native_pages=num_pages * storage.tiles_per_page,
                                 native_page_bytes=storage.tile_bytes, physical_page_bytes=storage.physical,
                                 permanent_pages=frozenset(pins), padding_slots=storage.tiles_per_page)
        self._zero(pins)

    def _zero(self, pages: set[int]) -> None:
        if pages:
            # Reading or filling the entire virtual tensor would touch unmapped pages.
            indices = torch.tensor(sorted(pages), device=self.raw_pages.device)
            stream = torch.cuda.current_stream(self.raw_pages.device)
            if self.forward_stream is None:
                self.raw_pages.index_fill_(0, indices, 0)
                stream.synchronize()
            else:
                self.forward_stream.wait_stream(stream)
                with torch.cuda.stream(self.forward_stream):
                    self.raw_pages.index_fill_(0, indices, 0)
                indices.record_stream(self.forward_stream)

    def _pages(self, ids: Iterable[int]) -> set[int]:
        ids = set(ids)
        if any(i <= 0 or i >= self.pages_per_layer for i in ids):
            raise KVCachedConfigError("Full KV page ID exceeds the QSA index")
        return self.storage.tiles(ids)

    def acquire(self, ids: Iterable[int], *, placement: list[int] | None = None) -> bool:
        from kvcached.integration.sglang.patches import _SGLANG_BATCH_ALLOCATION, _SGLANG_DEMAND

        ids = tuple(ids)
        pages = self._pages(ids)
        reqs = getattr(_SGLANG_BATCH_ALLOCATION, "requests", ())
        missing = self.leases.missing_physical_pages(pages) if pages else set()
        if missing:
            self.leases.manager.invalidate_physical_capacity()
        if pages and not self.leases.acquire(pages):
            if not self._recover(missing, []) or not self.leases.acquire(pages):
                if getattr(_SGLANG_DEMAND, "open", False):
                    attempt = tuple(placement) if placement is not None else ids
                    if reqs:
                        self.failed_prefill = (tuple(map(id, reqs)), attempt)
                    elif self._decode_attempt is not None:
                        self._decode_attempt = attempt
                return False
        if reqs:
            self.failed_prefill = ((), ())
        elif self._decode_attempt is not None:
            self._decode_attempt = ()
        self._zero(missing)
        return True

    def idle_bytes(self) -> int:
        return self.leases.manager.page_allocator.get_num_reserved_pages() * self.leases.physical_page_bytes

    def reserve_decode(self, count: int, *, packed: bool) -> bool:
        # Only remember a final rejected reservation. A retry inside alloc()
        # can recover, and the scheduler can try smaller batches after a miss.
        self._decode_attempt = ()
        try:
            ok = self.full_manager.try_to_reserve(count, packed=packed)
            if not ok and not self.failed_decode:
                self.failed_decode = self._decode_attempt or ()
            return ok
        finally:
            self._decode_attempt = None

    def reserve_pipeline_decode(self, count: int) -> bool:
        """Hold concrete full pages and their index tiles until all stages vote."""
        missing = count - len(self._pp_decode_pages)
        if missing > 0:
            pages = self.full_manager.alloc_packed(missing)
            if pages is None:
                return False
            self._pp_decode_pages.extend(pages)
        return True

    def take_pipeline_decode(self, count: int) -> list[int]:
        if count > len(self._pp_decode_pages):
            raise KVCachedConfigError("QSA decode exceeded its coordinated page reservation")
        pages = self._pp_decode_pages[:count]
        del self._pp_decode_pages[:count]
        return pages

    def release_pipeline_decode(self) -> None:
        if self._pp_decode_pages:
            self.fence_unpublished_writes()
            self.full_manager.free(self._pp_decode_pages)
            self._pp_decode_pages.clear()

    def fence_unpublished_writes(self) -> None:
        if self.flat.device.type == "cuda":
            stream = torch.cuda.current_stream(self.flat.device)
            stream.synchronize()
            if self.forward_stream is not None and self.forward_stream != stream:
                self.forward_stream.synchronize()

    def _plan(self, missing: set[int], full_ids: list[int] | None, count: int = 0):
        full = self.full_manager
        index = self.leases.manager
        full_quote = full.exact_recovery_quote(full_ids or [])
        if full_ids is None and full_quote is not None:
            # Ordinary full allocation consumes arbitrary full reserves first.
            wanted = full.demand_pages(count, include_reserves=False)
            idle = full_quote[1]
            full_quote = (max(0, wanted - len(idle)) * full._memory_limit_page_bundle_bytes(), idle[wanted:], 0)
        return plan_reserve_recovery(((full, full_quote), (index, index.exact_recovery_quote(sorted(missing)))),
                                     index.page_allocator.get_avail_physical_bytes())

    def _recover(self, missing: set[int], full_ids: list[int] | None, count: int = 0) -> bool:
        if not (self.idle_bytes() or self.full_manager.page_allocator.get_num_reserved_pages()):
            return False
        plan = self._plan(missing, full_ids, count)
        if not plan:
            return False
        for manager, idle in plan:
            manager.trim_selected_reserves(idle)
        self.full_manager.invalidate_physical_capacity()
        self.leases.manager.invalidate_physical_capacity()
        return True

    def recover_full(self, count: int, ids: list[int] | None) -> bool:
        missing = self.leases.missing_physical_pages(self._pages(ids)) if ids else set()
        return self._recover(missing, ids, count)

    def can_acquire(self, ids: Iterable[int]) -> bool:
        full_ids = list(ids)
        missing = self.leases.missing_physical_pages(self._pages(full_ids))
        return self._plan(missing, full_ids) is not None

    def release(self, ids: Iterable[int]) -> None:
        self.leases.release(self._pages(ids))

    def clear(self) -> None:
        self.leases.release(set(self.leases.live))
        self.leases.manager.trim()
        self.failed_prefill = ((), ())
        self.failed_decode = ()

    def available_size(self) -> int:
        idle = self.full_manager.page_allocator.get_num_reserved_pages()
        reclaimable = idle * self.full_manager._memory_limit_page_bundle_bytes()
        return min(self.pages_per_layer - 1 - len(self.leases.live) // self.storage.tiles_per_page,
                   self.leases.available_pages(reclaimable) // self.storage.tiles_per_page)

    def _placement_quote(self, ids: tuple[int, ...], full_idle: int, index_idle: int, fresh_full: bool):
        full = self.full_manager
        index = self.leases.manager
        missing = self.leases.missing_physical_pages(self._pages(ids))
        full_quote = full.exact_recovery_quote(list(ids))
        index_quote = index.exact_recovery_quote(sorted(missing))
        full_cost = None
        maps = 0
        if full_quote is not None:
            maps = full_quote[0]
            full_cost = maps - min(full_idle, len(full_quote[1])) * full._memory_limit_page_bundle_bytes()
        index_cost = (len(missing) - index_idle) * self.leases.physical_page_bytes
        if index_quote is not None:
            maps += index_quote[0]
            index_cost = index_quote[0] - len(index_quote[1]) * self.leases.physical_page_bytes
        else:
            maps += len(missing) * self.leases.physical_page_bytes
        deficit = max(0, -index.page_allocator.get_avail_physical_bytes()) if maps or fresh_full else 0
        return full_cost, index_cost, deficit

    def _demand_bytes(self, need: int, ids: tuple[int, ...] = ()) -> int:
        full = self.full_manager
        fresh = max(0, need - len(full.reserved_blocks))
        tiles = self.leases.physical_demand(fresh * self.storage.tiles_per_page)
        full_pages = full.demand_pages(need, include_reserves=False)
        idle = max(0, full.page_allocator.get_num_reserved_pages() - getattr(full, "_priority_reserve_debt", 0))
        index_idle = self.leases.manager.page_allocator.get_num_reserved_pages()
        full_cost = (full_pages - idle) * full._memory_limit_page_bundle_bytes()
        index_cost = (tiles - index_idle) * self.leases.physical_page_bytes
        deficit = 0
        if ids:
            exact_full, exact_index, deficit = self._placement_quote(ids, idle, index_idle, full_pages > idle)
            # Decode can take a rolled-back full ID without mapping all its
            # index tiles. Price those tiles even if full placement has changed.
            if exact_full is not None:
                full_cost = max(full_cost, exact_full)
            index_cost = max(index_cost, exact_index)
        return max(0, full_cost + index_cost + deficit)

    def post_demand(self, need: int, *, allocated: int = 0, failed=None, prefill_need: int = 0) -> None:
        from kvcached.vmm_ops import set_kv_demand

        full = self.full_manager
        total = self._demand_bytes(need)
        if failed is not None:
            owners, placement = self.failed_prefill
            ids = placement if owners == tuple(map(id, failed.requests)) else ()
            # The adder's forecast includes the inputs it selected, even if
            # those inputs subsequently failed to acquire their index tiles.
            blocks = max(prefill_need, allocated + failed.requested)
            total = max(total, self._demand_bytes(blocks, ids))
        if self.failed_decode:
            # Decode is a fallback after a rolled-back prefill. Either can be
            # retried next, so publish the larger of their physical shortfalls.
            total = max(total, self._demand_bytes(allocated + len(self.failed_decode), self.failed_decode))
        self.failed_prefill = ((), ())
        self.failed_decode = ()
        if total != self.posted_bytes:
            set_kv_demand(total, full.group_id)
            self.posted_bytes = total


class _CompressedAllocation(TorchFunctionMode):
    """0.5.20 allocates the flat index inline, just after the request RoPE ring."""

    def __init__(self, pool, options):
        self.pool = pool
        self.options = options
        self.backing: Any = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        pool = self.pool
        # Newer pools choose the compressed dtype separately from the BF16 pending ring.
        if (func is torch.zeros and self.backing is None and args
                and kwargs.get("dtype") == getattr(pool, "qsa_compressed_dtype", pool.index_state_dtype)
                and getattr(getattr(pool, "qsa_rope_position_buffer", None), "ndim", 0) == 2):
            layers = len(self.options["full_attention_layer_ids"])
            shape = (layers, pool.qsa_compressed_capacity * pool.qsa_index_kv_heads * pool.qsa_index_head_dim)
            if tuple(args[0]) == shape and layers:
                full = pool.full_kv_pool
                if not hasattr(full, "kvcached_allocator") or full.enable_custom_mem_pool:
                    raise KVCachedConfigError("QSA needs elastic full KV with ordinary CUDA VMM")
                page_size = self.options["page_size"]
                self.backing = QSAIndexBacking(pool, shape, kwargs["dtype"],
                                               full.k_buffer[0].device, page_size,
                                               self.options["size"] // page_size + 1)
                return self.backing.flat
        return func(*args, **kwargs)


def _fp4_qsa_pool(base, options):
    class FP4QSAFullKVPool(base):  # type: ignore[misc, valid-type]
        def _create_quantized_buffers(self):
            width = self.head_dim
            if width < 16 or width & (width - 1) or getattr(self, "v_head_dim", width) != width:
                raise KVCachedConfigError("FP4 QSA requires equal power-of-two K/V head widths of at least 16")
            block_size = self.quant_method.SCALE_BLOCK_SIZE
            if block_size != 16:
                raise KVCachedConfigError("FP4 QSA requires one E4M3 scale per 16 values")
            self.store_dtype = torch.uint8
            self._packed_kv_width = self.head_dim // 2
            self._requires_dense_kv = True
            self._create_buffers_elastic()
            rows = self.size + self.page_size
            width = rows // options["qsa_compress_ratio"] * options["qsa_index_kv_heads"] * options["qsa_index_head_dim"]
            storage = _QSAStorage((self.layer_num, width), options.get("qsa_indexer_dtype", torch.bfloat16),
                                  self.device, rows // self.page_size,
                                  scale_shape=(rows, self.head_num, self.head_dim // block_size))
            self._qsa_storage = storage
            self.k_scale_buffer, self.v_scale_buffer = storage.k_scales, storage.v_scales
            self.native_k_scale_buffer = self.native_v_scale_buffer = None
            self.dq_k_buffer = self.dq_v_buffer = None
            self._check_quantized_buffer_access_requirements()

        def get_kv_size_bytes_phy(self):
            # Each plane has exactly the configured number of addressable rows.
            return self.get_kv_size_bytes()

    return FP4QSAFullKVPool


def qsa_initializer(cls):
    original = cls.__init__

    from sglang.srt.mem_cache.memory_pool import ElasticMHATokenToKVPool

    class QSAFullKVPool(ElasticMHATokenToKVPool):
        k_buffer: list[torch.Tensor]
        v_buffer: list[torch.Tensor]
        _kvcached_qsa_full_pool = True

    def unsupported_transfer(*args, **kwargs):
        raise KVCachedConfigError(
            "Elastic QSA supports colocated serving. Host copies, KV relocation and "
            "disaggregated transfer require coordinated compressed-index and pending-ring state.")

    @functools.wraps(original)
    def initialize(pool, **options):
        from kvcached.integration.sglang import interfaces as kvi
        from kvcached.integration.sglang.rank_groups import pipeline_stages

        if not enable_kvcached() or not str(options["device"]).startswith("cuda"):
            return original(pool, **options)
        if pipeline_stages() > 1:
            from kvcached.integration.sglang.scheduler.config import (
                rank_coordination_fallback_reason,
            )
            from kvcached.integration.sglang.scheduler.rank_coordination import installed

            if not installed():
                raise KVCachedConfigError("Elastic QSA requires pipeline parallel size 1 without coordinated admission")
            try:
                from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
            except ImportError as exc:
                raise KVCachedConfigError("QSA pipeline decode requires native static KV storage") from exc
            if not callable(getattr(StaticKVStorage, "take_decode", None)):
                raise KVCachedConfigError("QSA pipeline decode requires native static KV storage")
            reason = rank_coordination_fallback_reason()
            if reason:
                raise KVCachedConfigError(f"Unsupported QSA pipeline configuration: {reason}")
            from sglang.srt.runtime_context import get_exec, get_memory

            mamba = getattr(get_exec(), "mamba", None)
            if getattr(mamba, "enable_mamba_extra_buffer_lazy", False):
                raise KVCachedConfigError("Pipeline QSA requires eager Mamba tracking; use --mamba-radix-cache-strategy extra_buffer")
            memory = get_memory()
            if (getattr(memory, "enable_flexkv", False) or getattr(memory, "enable_lmcache", False)
                    or getattr(memory, "radix_cache_backend", None)):
                raise KVCachedConfigError("Pipeline QSA requires the built-in device radix cache")
        # The 0.5.20 configurator enables KV copy for every speculative
        # algorithm. Its draft pool shares target page IDs, not target backing.
        if options.get("enable_kv_cache_copy"):
            raise KVCachedConfigError("Elastic QSA does not support speculative decoding with shared draft page IDs")
        fp4 = getattr(options.get("quant_method"), "name", None) == "fp4_e4m3_block16"
        if not options["full_attention_layer_ids"]:
            if fp4:
                if options.get("full_kv_pool_class") not in (None, ElasticMHATokenToKVPool):
                    raise KVCachedConfigError("QSA index backing requires the elastic MHA full-KV pool")
                options["full_kv_pool_class"] = QSAFullKVPool
            original(pool, **options)
            if fp4 and not hasattr(pool, "qsa_ring_size"):
                pool.get_v_head_dim = pool.full_kv_pool.get_v_head_dim
            kvi.register_runtime_owned_reservation(str(pool.qsa_rope_position_buffer.device),
                                                   "qsa.pending_ring", pool.qsa_rope_position_buffer.nbytes,
                                                   owner=pool)
            return
        if options["page_size"] <= 0 or options["size"] % options["page_size"]:
            raise KVCachedConfigError("QSA capacity must contain whole full-KV pages")
        if options.get("full_kv_pool_class") not in (None, ElasticMHATokenToKVPool):
            raise KVCachedConfigError("QSA index backing requires the elastic MHA full-KV pool")
        options["full_kv_pool_class"] = _fp4_qsa_pool(QSAFullKVPool, options) if fp4 else QSAFullKVPool
        with _CompressedAllocation(pool, options) as allocation:
            original(pool, **options)
        backing = allocation.backing
        if backing is None or pool.qsa_compressed_flat is not backing.flat:
            raise KVCachedConfigError("SGLang did not bind the expected QSA compressed index")
        pool.full_kv_pool.kvcached_allocator.bind_block_backing(backing)
        pool._kvcached_qsa_index = backing
        if fp4 and not hasattr(pool, "qsa_ring_size"):
            # The preview reads the whole V plane to size Triton scratch.
            # 1.0.1 delegates the width query directly to the full pool.
            pool.get_v_head_dim = pool.full_kv_pool.get_v_head_dim
        # HybridLinearKVPool copies only full KV and Mamba. RDMA buffer
        # registration also assumes the entire advertised VA is mapped.
        for name in ("get_cpu_copy", "load_cpu_copy", "move_kv_cache", "get_qsa_compressed_state_buf_infos"):
            setattr(pool, name, unsupported_transfer)
        ring_bytes = sum(x.nbytes for x in pool.qsa_key_state_buffer_pool) + pool.qsa_rope_position_buffer.nbytes
        kvi.register_runtime_owned_reservation(str(backing.flat.device), "qsa.pending_ring",
                                               ring_bytes, owner=pool)

    return initialize
