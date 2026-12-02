# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Select MLA backing inside the native SGLang 0.5.20 resident DSA builder."""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from itertools import count

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import KVCachedConfigError


class ResidentDSAPoolPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.mem_cache.kv_cache_configurator"
    patch_name = "resident_dsa_mla"

    def apply(self, module):
        return self.initialize_version_info() and self.patch_resident_dsa(module)

    @version_range("==0.5.20")
    def patch_resident_dsa(self, module):
        configurator = module.KVCacheConfigurator
        native_pool = module.DSATokenToKVPool
        build = configurator._build_dsa_kv_pool
        if self._is_already_patched(build, "resident_dsa_mla"):
            return True
        active: ContextVar[ExitStack | None] = ContextVar("kvcached_resident_dsa_builder", default=None)
        groups = count(30_000)
        native_buffers = native_pool._create_buffers
        native_index = native_pool._create_index_key_cache

        def is_glm_dsa(owner):
            config = getattr(owner, "model_config", None)
            return getattr(getattr(config, "hf_config", None), "model_type", None) == "glm_moe_dsa"

        def use_native_dsa(owner):
            if not is_glm_dsa(owner):
                return False
            import torch

            from kvcached.integration.sglang import interfaces
            parallel = module.get_parallel()
            return (not str(owner.device).startswith("cuda") or bool(torch.version.hip)
                    or owner.is_draft_worker or not owner.spec_algorithm.is_none()
                    or module.get_schedule().enable_mixed_chunk
                    or module.get_exec().features.enable_memory_saver
                    or not interfaces.per_layer_layout_available()
                    or module.get_memory().enable_hisparse
                    or module.get_memory().enable_hierarchical_cache
                    or module.get_memory().enable_unified_cache_external_linker
                    or module.get_disagg().disaggregation_mode != "null"
                    or parallel.pp_size != 1 or parallel.attn_cp_size != 1
                    or parallel.attn_dcp_size != 1 or parallel.attn_dp_size != 1)

        @wraps(build)
        def build_pool(owner, **kwargs):
            if not enable_kvcached() or not is_glm_dsa(owner):
                return build(owner, **kwargs)
            if use_native_dsa(owner):
                pool = build(owner, **kwargs)
                if type(pool) is native_pool:
                    pool._kvcached_dsa_native_allocator = True
                return pool
            if module.get_parallel().tp_size > 1:
                from kvcached.integration.sglang.scheduler.config import (
                    enabled,
                    validate_runtime_config,
                )

                if not enabled():
                    raise KVCachedConfigError("Multi-rank resident DSA requires "
                                              "KVCACHED_RANK_COORDINATION_ENABLE=1")
                validate_runtime_config()
            with ExitStack() as cleanup:
                token = active.set(cleanup)
                try:
                    pool = build(owner, **kwargs)
                    backing = getattr(pool, "_kvcached_dsa_mla_backing", None)
                    if backing is not None:
                        backing.manager.page_allocator.start_prealloc_thread()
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
            from kvcached.integration.sglang.dsa_backing import create_dsa_mla_backing
            parallel = module.get_parallel()
            interfaces.init_kvcached(tp_rank=parallel.tp_rank, world_size=parallel.tp_size,
                                     pp_rank=parallel.pp_rank,
                                     device=pool.device, async_sched=True, contiguous_layout=False)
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
