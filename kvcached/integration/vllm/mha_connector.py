# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Experimental single-group connector. Requires vLLM backing hooks and mha_bootstrap."""

from contextlib import AbstractContextManager
from importlib.metadata import version

from packaging.version import Version
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)

from kvcached.integration.vllm import interfaces as kvi
from kvcached.integration.vllm.model_runner_v2 import (
    CONTIGUOUS_LAYOUT,
    _allocate_packed_buffer,
    cache_geometry,
    create_cache_manager,
    is_full_attention_group,
)


class PhysicalBacking:
    """Back vLLM's chosen IDs without owning the free queue or prefix cache."""

    def __init__(self, manager):
        self.manager = manager
        self.mapped: set[int] = set()
        self.quarantined = False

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
        if Version(version("vllm")).public not in ("0.34.0", "0.35.0"):
            raise ValueError("This integration requires vLLM 0.34.0 or 0.35.0")
        if (
            p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1
            or not CONTIGUOUS_LAYOUT
            or len(groups) != 1
            or not is_full_attention_group(groups[0])
        ):
            raise ValueError("Expected one TP1/PP1 packed full-attention group")

    def get_mem_pool_context(self):
        return BufferScope()

    def bind_kv_cache_manager(self, kv_cache_manager):
        if not hasattr(kv_cache_manager, "reserve_backing"):
            raise RuntimeError("Missing vLLM reserve_backing hook")
        if kv_cache_manager.reserve_backing is not None:
            raise RuntimeError("vLLM already has a backing provider")
        pool = kv_cache_manager.block_pool
        geometry = cache_geometry(self._kv_cache_config)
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
        super().bind_kv_cache_manager(kv_cache_manager)
        kv_cache_manager.reserve_backing = PhysicalBacking(manager).reserve
        # Keep the existing EngineCore control and GPU release fence.
        pool.kv_cache_manager = manager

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
