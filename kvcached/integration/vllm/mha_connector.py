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
    """Keep mapped block numbers, never choose them or manage their refcounts."""

    def __init__(self, manager):
        self.manager = manager
        self.mapped: set[int] = set()

    def claim(self, ids):
        if ids == [0]:
            self.manager.wait_ready()
            if self.manager.null_block != ids:
                raise RuntimeError("Native padding ID differs from the mapped null block")
            return True
        missing = [i for i in ids if i not in self.mapped]
        if not missing:
            return True
        result = self.manager.alloc_exact(missing)
        if result is None:
            return False
        if result != missing:
            raise RuntimeError("Physical provider returned a different block set")
        self.mapped.update(missing)
        return True

    def release(self, ids):
        if ids:
            self.manager.free(ids)
            self.mapped.difference_update(ids)

    def reset(self):
        self.release(list(self.mapped))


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
        if (
            Version(version("vllm")).public not in ("0.34.0", "0.35.0")
            or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1
            or not CONTIGUOUS_LAYOUT
            or len(groups) != 1
            or not is_full_attention_group(groups[0])
        ):
            raise ValueError("Expected one TP1/PP1 packed full-attention group")

    def get_mem_pool_context(self):
        return BufferScope()

    def bind_gpu_block_pool(self, gpu_block_pool):
        if not hasattr(gpu_block_pool, "bind_backing"):
            raise RuntimeError("Missing vLLM block backing hook")
        geometry = cache_geometry(self._kv_cache_config)
        blocks_per_page, remainder = divmod(geometry.physical_page_size, geometry.page_bytes)
        if remainder:
            raise ValueError("Packed KV block bytes must divide the physical page size")
        # The page allocator rounds down. Cover the final native ID without
        # exposing padding IDs to vLLM's free queue.
        count = gpu_block_pool.num_gpu_blocks
        manager = create_cache_manager(count + (-count % blocks_per_page), geometry)
        gpu_block_pool.bind_backing(PhysicalBacking(manager))
        # Keep the existing EngineCore control and GPU release fence.
        gpu_block_pool.kv_cache_manager = manager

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
