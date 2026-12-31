# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Select MLA backing inside the native SGLang resident DSA builder."""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from itertools import count

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.version_utils import VersionAwarePatch


def resident_dsa_model_name(model_config) -> str | None:
    model_type = getattr(getattr(model_config, "hf_config", None), "model_type", None)
    if model_type == "glm_moe_dsa":
        return "GLM DSA"
    if model_type == "deepseek_v32":
        return "DeepSeek-V3.2"
    return None


class ResidentDSAPoolPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.mem_cache.kv_cache_configurator"
    patch_name = "resident_dsa_mla"

    def apply(self, module):
        return self.initialize_version_info() and self.patch_resident_dsa(module)

    def patch_resident_dsa(self, module):
        configurator = getattr(module, "KVCacheConfigurator", None)
        native_pool = getattr(module, "DSATokenToKVPool", None)
        build = getattr(configurator, "_build_dsa_kv_pool", None)
        native_buffers = getattr(native_pool, "_create_buffers", None)
        native_index = getattr(native_pool, "_create_index_key_cache", None)
        if (configurator is None or native_pool is None
                or not callable(build) or not callable(native_buffers) or not callable(native_index)
                or not all(callable(getattr(module, f"get_{name}", None))
                           for name in ("parallel", "schedule", "exec", "memory", "disagg"))):
            self.logger.info("Leaving resident DSA native: SGLang pool hooks are unavailable")
            return False
        if self._is_already_patched(build, "resident_dsa_mla"):
            return True
        active: ContextVar[ExitStack | None] = ContextVar("kvcached_resident_dsa_builder", default=None)
        groups = count(30_000)

        def use_native_dsa(owner):
            if not resident_dsa_model_name(getattr(owner, "model_config", None)):
                return False
            import torch

            from kvcached.integration.sglang import interfaces
            from kvcached.integration.sglang.native.dsa import native_dsa_enabled
            from kvcached.integration.sglang.scheduler.config import (
                rank_coordination_fallback_reason,
            )
            from kvcached.integration.sglang.scheduler.rank_coordination import installed

            parallel = module.get_parallel()
            memory = module.get_memory()
            execution = module.get_exec()
            return (not str(owner.device).startswith("cuda") or bool(torch.version.hip)
                    or owner.is_draft_worker or not owner.spec_algorithm.is_none()
                    or module.get_schedule().enable_mixed_chunk
                    or execution.features.enable_memory_saver
                    or not interfaces.per_layer_layout_available()
                    or memory.enable_hisparse
                    or memory.enable_hierarchical_cache
                    or memory.enable_unified_cache_external_linker
                    or getattr(memory, "enable_unified_memory", False)
                    or getattr(owner, "kv_shard_rank", None) is not None
                    or getattr(getattr(execution, "kernel", None), "enable_fp4_indexer", False)
                    or module.get_disagg().disaggregation_mode != "null"
                    or parallel.pp_size != 1 or parallel.attn_cp_size != 1
                    or parallel.attn_dcp_size != 1 or parallel.attn_dp_size != 1
                    or (parallel.tp_size > 1 and not native_dsa_enabled()
                        and (not installed() or rank_coordination_fallback_reason() is not None)))

        @wraps(build)
        def build_pool(owner, **kwargs):
            if not enable_kvcached() or not resident_dsa_model_name(getattr(owner, "model_config", None)):
                return build(owner, **kwargs)
            if use_native_dsa(owner):
                pool = build(owner, **kwargs)
                if type(pool) is native_pool:
                    pool._kvcached_dsa_native_allocator = True
                return pool
            with ExitStack() as cleanup:
                token = active.set(cleanup)
                try:
                    pool = build(owner, **kwargs)
                    backing = getattr(pool, "_kvcached_dsa_mla_backing", None)
                    manager = getattr(backing, "manager", None) or getattr(pool, "kvcached_allocator", None)
                    if manager is not None:
                        manager.page_allocator.start_prealloc_thread()
                    cleanup.pop_all()
                    return pool
                finally:
                    active.reset(token)

        @wraps(native_index)
        def create_index(pool):
            cleanup = active.get()
            if (cleanup is None or type(pool) is not native_pool
                    or pool.index_kpool != 1 or pool.index_buf_size != pool.size):
                return native_index(pool)
            if getattr(pool, "kvcached_allocator", None) is not None:
                from kvcached.integration.sglang.native.dsa import create_dsa_index_companion

                cache, companion = create_dsa_index_companion(pool, next(groups))
                if companion is not None:
                    cleanup.callback(companion.manager.shutdown)
                return cache
            from kvcached.integration.sglang.dsa_backing import create_dsa_index_cache

            cache, backing = create_dsa_index_cache(pool, next(groups))
            pool._kvcached_dsa_index_backing = backing
            if backing is not None:
                cleanup.callback(backing.manager.shutdown)
            return cache

        @wraps(native_buffers)
        def create(pool):
            cleanup = active.get()
            if cleanup is None or type(pool) is not native_pool:
                return native_buffers(pool)
            from kvcached.integration.sglang import interfaces
            from kvcached.integration.sglang.native.dsa import (
                create_dsa_mla_manager,
                native_dsa_enabled,
                reject_tp_topk_broadcast,
            )
            parallel = module.get_parallel()
            if native_dsa_enabled():
                reject_tp_topk_broadcast(parallel.tp_size)
            interfaces.init_kvcached(tp_rank=parallel.tp_rank, world_size=parallel.tp_size,
                                     pp_rank=parallel.pp_rank,
                                     device=pool.device, async_sched=True, contiguous_layout=False)
            if native_dsa_enabled():
                # SGLang's paged allocator takes page IDs from this manager.
                pool.kv_buffer, pool.kvcached_allocator = create_dsa_mla_manager(pool, next(groups))
                cleanup.callback(pool.kvcached_allocator.shutdown)
                return
            from kvcached.integration.sglang.dsa_backing import create_dsa_mla_backing

            pool.kv_buffer, pool._kvcached_dsa_mla_backing = create_dsa_mla_backing(
                size=pool.size, page_size=pool.page_size, cache_dim=pool.kv_cache_dim,
                store_dtype=pool.store_dtype, layers=pool.layer_num, device=pool.device,
                group_id=next(groups), defer_initial_preallocation=True,
            )
            cleanup.callback(pool._kvcached_dsa_mla_backing.manager.shutdown)

        self._mark_as_patched(build_pool, "resident_dsa_mla")
        configurator._kvcached_use_native_dsa = use_native_dsa
        native_pool._create_buffers = create
        native_pool._create_index_key_cache = create_index
        configurator._build_dsa_kv_pool = build_pool
        return True
