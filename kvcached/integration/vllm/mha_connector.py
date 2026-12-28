# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Experimental single-group connector. Requires vLLM backing hooks and mha_bootstrap."""

import time
from contextlib import AbstractContextManager
from importlib.metadata import version

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)

from kvcached.integration.vllm import interfaces as kvi
from kvcached.integration.vllm.mha_offload import supports_backing_version
from kvcached.integration.vllm.model_runner_v2 import (
    CONTIGUOUS_LAYOUT,
    _allocate_packed_buffer,
    cache_geometry,
    create_cache_manager,
    native_block_plan,
)
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger(__name__)

# The prototype has no safe release hook to make progress on its own.
_BACKING_STALL_SECONDS = 10.0


class PhysicalBacking:
    """Back vLLM's chosen IDs without owning the free queue or prefix cache."""

    def __init__(self, manager):
        self.manager = manager
        self.mapped: set[int] = set()
        self.quarantined = False
        self.stalls: dict[int, tuple[float, float]] = {}

    def reserve(self, ids: tuple[int, ...]):
        # Admission is synchronous. A cached block at refcount zero still owns
        # its backing. Keep it until vLLM can report safe release after readers.
        if self.quarantined:
            raise RuntimeError("Cannot reuse backing after a native allocation failure")
        missing = [i for i in ids if i not in self.mapped]
        ticket = _Reservation(self, missing)
        if missing:
            result = self.manager.alloc_exact(missing)
            if result is None:
                # Competing engines can take headroom after the startup check.
                # Give transient misses a retry window without blocking the scheduler.
                now = time.monotonic()
                # vLLM may select the same ID after cancellation. A full
                # window without a retry must not count as sustained pressure.
                since, last = self.stalls.get(missing[0], (now, now))
                if now - last >= _BACKING_STALL_SECONDS:
                    since = now
                self.stalls[missing[0]] = (since, now)
                if now - since >= _BACKING_STALL_SECONDS:
                    raise TimeoutError("MHA backing exhausted without progress. Reduce the native KV pool size.")
                return None  # alloc_exact already rolled back the whole batch.
            if result != missing:
                self.quarantined = True
                raise RuntimeError("Physical provider returned a different block set")
        return ticket


class _Reservation:
    def __init__(self, backing: PhysicalBacking, added: list[int]):
        self.backing = backing
        self.added = added
        self.aborted = False

    def commit(self) -> None:
        if self.aborted:
            raise RuntimeError("Cannot commit an aborted reservation")
        self.backing.mapped.update(self.added)
        if self.added:
            self.backing.stalls.clear()

    def abort(self, *, may_be_live: bool) -> None:
        if self.aborted:
            return
        self.aborted = True
        if may_be_live:
            # Native adoption may have published some of these IDs. No safe
            # release or generation notification exists in the RFC yet.
            self.backing.quarantined = True
        elif self.added:
            self.backing.mapped.difference_update(self.added)
            self.backing.manager.free(self.added)


class BufferScope(AbstractContextManager):
    def __init__(self):
        self.allocated = False

    def kv_buffer_allocator(self, config, device, sizes, vllm_config):
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        kvi.init_kvcached(
            is_worker=True, device=str(device), async_sched=vllm_config.scheduler_config.async_scheduling
        )

        def allocate(size):
            buffer = _allocate_packed_buffer(config, device, layout, sizes, size)
            self.allocated = True
            return buffer

        return allocate

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and not self.allocated:
            raise RuntimeError("vLLM did not request backing from its allocation scope")
        return False


class MHAConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        p = vllm_config.parallel_config
        groups = kv_cache_config.kv_cache_groups
        if not supports_backing_version(version("vllm")):
            raise ValueError("This prototype requires patched vLLM 0.34.0, 0.35.0 or 0.36.0")
        # native_block_plan requires at least one full-attention group. With a
        # single group this excludes MLA, sliding windows and recurrent state.
        if (
            p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1
            or getattr(p, "data_parallel_size", 1) != 1
            or getattr(p, "prefill_context_parallel_size", 1) != 1
            or getattr(p, "decode_context_parallel_size", 1) != 1
            or getattr(p, "nnodes", 1) != 1
            or getattr(p, "nnodes_within_dp", 1) != 1
            or not CONTIGUOUS_LAYOUT
            or len(groups) != 1
            or not native_block_plan(groups)
        ):
            raise ValueError("Expected one packed full-attention group on a single GPU")

    def get_mem_pool_context(self):
        return BufferScope()

    @property
    def requires_kv_delivery(self):
        # This child provides memory only. The offloading child owns transfers.
        return False

    @property
    def supports_transfer_polling(self):
        return True

    def bind_kv_cache_manager(self, kv_cache_manager):
        if not hasattr(kv_cache_manager, "reserve_backing"):
            raise RuntimeError("Missing vLLM reserve_backing hook")
        if kv_cache_manager.reserve_backing is not None:
            raise RuntimeError("vLLM already has a backing provider")
        pool = kv_cache_manager.block_pool
        config = self._kv_cache_config
        # The 0.36 scheduler has no tensor descriptors. Only the unified
        # planner can certify that this worker backs the same native IDs.
        if not config.kv_cache_tensors and (
            getattr(config, "_kvcached_native_workers", 0) != 1
            or getattr(config, "_kvcached_geometry", None) is None
            or config.num_blocks != pool.num_gpu_blocks
        ):
            raise ValueError("Expected a matching single-worker KV plan")
        geometry = cache_geometry(config)
        blocks_per_page, remainder = divmod(geometry.physical_page_size, geometry.page_bytes)
        if remainder:
            raise ValueError("Packed KV block bytes must divide the physical page size")
        # The page allocator rounds down. Cover the final native ID without
        # exposing padding IDs to vLLM's free queue.
        count = pool.num_gpu_blocks
        manager = create_cache_manager(count + (-count % blocks_per_page), geometry)
        # Padding is never in a preview of new IDs. Back it before scheduling.
        manager.wait_ready()
        if manager.null_block != [pool.null_block.block_id]:
            raise RuntimeError("Native padding ID differs from the mapped null block")
        # Until native release notifications exist, every ID can stay mapped.
        # Check headroom for all remaining IDs before publishing the provider.
        manager.invalidate_physical_capacity()
        if manager.available_size() < count - 1:
            raise RuntimeError("The MHA connector needs capacity for the full native block pool")
        # The native free queue continues to hand out every ID. Until it
        # reports safe release, a smaller cap must never reach the ledger.
        manager.fixed_capacity = True
        super().bind_kv_cache_manager(kv_cache_manager)
        self._backing = PhysicalBacking(manager)
        kv_cache_manager.reserve_backing = self._backing.reserve
        # Keep the existing EngineCore control and GPU release fence.
        pool.kv_cache_manager = manager
        self._next_sample = 0.0

    def has_backing(self, native, manager):
        # Some builds have a worker allocator but never bind the scheduler.
        backing = getattr(self, "_backing", None)
        return (
            manager is not None and backing is not None
            and self._kv_cache_manager is native and backing.manager is manager
            and getattr(native, "reserve_backing", None) == backing.reserve
        )

    def get_kv_connector_stats(self):
        # Only the scheduler owns the logical block table and its backing.
        # Workers must not report another copy of the same pool.
        if self._kv_cache_manager is None:
            return None
        now = time.monotonic()
        if now < self._next_sample:
            return None
        self._next_sample = now + 1.0
        try:
            from kvcached.integration.vllm.mha_metrics import sample_pool

            return sample_pool(self._kv_cache_manager.block_pool)
        except Exception:
            logger.warning("Could not collect MHA pool metrics", exc_info=True)
            return None

    @classmethod
    def build_kv_connector_stats(cls, data=None):
        from kvcached.integration.vllm.mha_metrics import MHAStats

        return MHAStats(data=dict(data or {}))

    @classmethod
    def build_prom_metrics(cls, vllm_config, metric_types, labelnames, per_engine_labelvalues):
        from kvcached.integration.vllm.mha_metrics import MHAPromMetrics

        return MHAPromMetrics(vllm_config, metric_types, labelnames, per_engine_labelvalues)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            raise ValueError("The local backing connector does not load external tokens")

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, *args, **kwargs):
        pass

    def wait_for_save(self):
        pass
