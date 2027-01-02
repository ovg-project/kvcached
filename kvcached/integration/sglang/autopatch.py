# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import os
import types

from wrapt.importer import when_imported

from kvcached.integration.patch_base import (
    PatchManager,
    enable_kvcached,
    is_integration_version_supported,
    log_patch_results,
)
from kvcached.integration.sglang.dsa_pool import ResidentDSAPoolPatch
from kvcached.integration.sglang.dsv4_pool_stats import (
    DeepSeekV4FullPoolCheckPatch,
    DeepSeekV4PoolStatsPatch,
)
from kvcached.integration.sglang.hicache import (
    HICACHE_RANGE,
    HIRADIX_RANGE,
    LEGACY_HOST_COPY_RANGE,
    HiCacheKVHostPoolPatch,
    HiCacheLegacyMLARefusalPatch,
    HiCacheMambaHostPoolPatch,
    HiCacheMLAHostPoolPatch,
    HiCacheMLARefusalPatch,
    HiCacheSizeSplitPatch,
    HiRadixCacheRetentionPatch,
    UnifiedHiCacheRetentionPatch,
)
from kvcached.integration.sglang.hicache_retention import DistributedHiCacheRetentionPatch
from kvcached.integration.sglang.patches import (
    SGLANG_ALL_RANGE,
    DeepSeekV4KVPoolPatch,
    DeepSeekV4RequestAdmissionPatch,
    DeepSeekV4RequestStatePatch,
    DeepSeekV4RunnerOwnershipPatch,
    DeepSeekV4RuntimeReservationPatch,
    DeepSeekV4SWAAllocatorPatch,
    ElasticAllocatorPatch,
    ElasticHybridLinearKVPoolPatch,
    ElasticMambaPoolPatch,
    ElasticMemoryPoolPatch,
    ElasticMLAMemoryPoolPatch,
    ElasticSWAAllocatorPatch,
    MambaRadixCacheLimitPatch,
    PrefillAdderDemandPatch,
    PureSWARadixCacheLimitPatch,
    QSAIndexPatch,
    RadixCacheLimitPatch,
    ScheduleBatchCapacityMissPatch,
    ScheduleBatchDecodeContextPatch,
    SchedulerCapacityMissPatch,
    SchedulerIdleLimitPatch,
    SchedulerMemoryLeakPatch,
    SchedulerMemoryStatePatch,
    SchedulerSharedBudgetPatch,
    SGLangLegacyVirtualKVCapacityPatch,
    SGLangVirtualKVCapacityPatch,
    SWARadixCacheLimitPatch,
    UnifiedRadixCacheLimitPatch,
)
from kvcached.integration.sglang.scheduler.config import supports_qsa
from kvcached.integration.sglang.shutdown import SGLangShutdownPatch
from kvcached.integration.version_utils import VersionManager, VersionRange
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()


def _env_enabled() -> bool:
    return os.getenv("KVCACHED_AUTOPATCH", "false").lower() in ("true", "1")


@when_imported("sglang")
def _patch_sglang(_sglang: types.ModuleType) -> None:
    if not _env_enabled():
        logger.debug("Disabled by KVCACHED_AUTOPATCH")
        return

    if not is_integration_version_supported("sglang", SGLANG_ALL_RANGE):
        return

    # Install before other patches import scheduler modules that capture the resolver.
    if enable_kvcached():
        from kvcached.integration.sglang.instance_id import patch_http_server
        from kvcached.integration.sglang.metrics import patch_scheduler_metrics

        when_imported("sglang.srt.entrypoints.http_server")(patch_http_server)
        when_imported("sglang.srt.observability.metrics_collector")(patch_scheduler_metrics)

    # Create patch manager and register version-specific SGLang patches
    patch_manager = PatchManager("sglang")
    qsa = [(QSAIndexPatch(), SGLANG_ALL_RANGE)] if supports_qsa() else []

    patch_manager.register_patches_with_versions(
        [
            (ElasticAllocatorPatch(), SGLANG_ALL_RANGE),
            # SWATokenToKVPoolAllocator captures allocator classes from its
            # implementation modules, not from the package aliases above.
            (ElasticSWAAllocatorPatch(), ">=0.5.13"),
            (ElasticMemoryPoolPatch(), SGLANG_ALL_RANGE),
            (ElasticMLAMemoryPoolPatch(), SGLANG_ALL_RANGE),
            (ElasticMambaPoolPatch(), SGLANG_ALL_RANGE),
            (ElasticHybridLinearKVPoolPatch(), SGLANG_ALL_RANGE),
            *qsa,
            (DeepSeekV4RuntimeReservationPatch(), SGLANG_ALL_RANGE),
            (DeepSeekV4KVPoolPatch(), ">=0.5.20"),
            (DeepSeekV4SWAAllocatorPatch(), ">=0.5.13"),
            (DeepSeekV4RunnerOwnershipPatch(), ">=0.5.13"),
            (DeepSeekV4RequestStatePatch(), ">=0.5.20"),
            # Importing the capacity owner captures memory-pool classes in
            # module globals, so apply these only after every pool alias.
            (SGLangLegacyVirtualKVCapacityPatch(), ">=0.5.13,<0.5.16"),
            (SGLangVirtualKVCapacityPatch(), ">=0.5.16"),
            (ResidentDSAPoolPatch(), ">=0.5.20"),
            (SchedulerMemoryLeakPatch(), SGLANG_ALL_RANGE),
            (SchedulerMemoryStatePatch(), SGLANG_ALL_RANGE),
            # A kvcached pool can miss after admission. These turn the
            # miss into a retried prefill instead of a scheduler exit
            # (#547); they read the 0.5.20 batch and request shapes.
            (ScheduleBatchCapacityMissPatch(), ">=0.5.20"),
            (ScheduleBatchDecodeContextPatch(), ">=0.5.19,<=0.5.20"),
            (SchedulerCapacityMissPatch(), ">=0.5.20"),
            # Under TP every rank's pool reports its own GPU's headroom;
            # this makes the ranks of a waiting queue admit and evict from
            # one agreed budget per scheduling round.
            (SchedulerSharedBudgetPatch(), ">=0.5.13"),
            # Records the waiting request a round cannot admit as KV demand.
            (PrefillAdderDemandPatch(), ">=0.5.13"),
            (SGLangShutdownPatch(), SGLANG_ALL_RANGE),
            # Before SchedulerIdleLimitPatch, so its Scheduler.__init__ wrapper
            # is the inner one: the victim protocol is installed by the time
            # shrink support is decided (hicache_retention.shrink_trim_cache).
            (DistributedHiCacheRetentionPatch(), ">=0.5.13"),
            (SchedulerIdleLimitPatch(), SGLANG_ALL_RANGE),
            (DeepSeekV4RequestAdmissionPatch(), ">=0.5.20"),
            (DeepSeekV4PoolStatsPatch(), ">=0.5.20"),
            (DeepSeekV4FullPoolCheckPatch(), ">=0.5.20"),
            (RadixCacheLimitPatch(), SGLANG_ALL_RANGE),
            (PureSWARadixCacheLimitPatch(), ">=0.5.15,<0.5.21.dev0"),
            # Prefix caches that are not RadixCache subclasses.
            (UnifiedRadixCacheLimitPatch(), ">=0.5.13"),
            (SWARadixCacheLimitPatch(), ">=0.5.13,<0.5.21.dev0"),
            (MambaRadixCacheLimitPatch(), ">=0.5.13,<0.5.21.dev0"),
            # Async copies can keep device KV locked past a retention update.
            (HiRadixCacheRetentionPatch(), HIRADIX_RANGE),
            (UnifiedHiCacheRetentionPatch(), HICACHE_RANGE),
            # HiCache host copies that assume dense device layers.
            (HiCacheKVHostPoolPatch(), LEGACY_HOST_COPY_RANGE),
            (HiCacheMLAHostPoolPatch(), LEGACY_HOST_COPY_RANGE),
            # MLA host pools moved to pool_host.mla in 0.5.16.
            (HiCacheLegacyMLARefusalPatch(), ">=0.5.13,<0.5.16"),
            (HiCacheMLARefusalPatch(), ">=0.5.16,<0.5.18"),
            (HiCacheMambaHostPoolPatch(), LEGACY_HOST_COPY_RANGE),
            (HiCacheSizeSplitPatch(), HICACHE_RANGE),
        ]
    )

    # Apply all patches
    results = patch_manager.apply_all_patches()

    # A frontend client can import SGLang without the serving dependencies.
    version = VersionManager.get_instance().detect_version("sglang")
    if enable_kvcached() and version and VersionRange(">=0.5.20").contains(version):
        from kvcached.integration.sglang.scheduler.rank_coordination import patch_rank_coordination

        when_imported("sglang.srt.managers.scheduler")(patch_rank_coordination)

    # Log results
    log_patch_results("sglang", results)
