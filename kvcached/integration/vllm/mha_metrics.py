# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned MHA pool samples for the vLLM connector stats channel."""

import time
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
)

from kvcached.observability import build_kv_cache_pool_snapshot

_GAUGES = {
    "logical_blocks": "Native GPU block IDs including the null block, excluding backing padding.",
    "free_blocks": "Native reusable IDs, including evictable prefixes.",
    "mapped_bytes": "Physical bytes in use by the backing pool, excluding reserved pages.",
    "reserved_mapped_bytes": "Physical bytes mapped for reserved pages.",
    "inuse_pages": "Physical pages in use by the backing pool.",
    "reserved_pages": "Physical pages held in reserve.",
    "sample_timestamp_seconds": "Unix time of the last successful scheduler sample.",
}


class MHAStats(KVConnectorStats):
    """All fields describe one point in time. Never sum successive snapshots."""

    def aggregate(self, other):
        if other.data:
            self.data = dict(other.data)
        return self

    def reset(self):
        self.data.clear()

    def is_empty(self):
        return not self.data

    def reduce(self):
        return dict(self.data)


def sample_pool(pool: Any) -> MHAStats:
    state = build_kv_cache_pool_snapshot(pool.kv_cache_manager, integration="vllm")
    return MHAStats(data={
        "logical_blocks": pool.num_gpu_blocks,
        "free_blocks": pool.get_num_free_blocks(),
        "mapped_bytes": state.mapped_bytes,
        "reserved_mapped_bytes": state.reserved_mapped_bytes,
        "inuse_pages": state.inuse_pages,
        "reserved_pages": state.reserved_pages,
        "sample_timestamp_seconds": time.time(),
    })


def publish_idle_stats(engine_core: Any) -> None:
    """Publish the result of an idle control update without draining offload stats."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
        MultiKVConnectorStats,
    )
    from vllm.v1.engine import EngineCoreOutputs

    scheduler = engine_core.scheduler
    enabled = getattr(scheduler, "collect_stats", getattr(scheduler, "log_stats", False))
    if not enabled or scheduler.has_requests() or engine_core.batch_queue:
        return
    # An idle engine may never step again. Bypass the periodic sample interval
    # and report only backing changes, leaving native copy counters untouched.
    sample: KVConnectorStats = sample_pool(scheduler.kv_cache_manager.block_pool)
    if isinstance(scheduler.connector, MultiConnector):
        sample = MultiKVConnectorStats(data={"MHAConnector": sample})
    stats = scheduler.make_stats(kv_connector_stats=sample)
    if stats is not None:
        engine_core.output_queue.put_nowait((0, EngineCoreOutputs(scheduler_stats=stats)))


class MHAPromMetrics(KVConnectorPromMetrics):
    def __init__(self, vllm_config, metric_types, labelnames, per_engine_labelvalues):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self.gauges = {
            key: self._gauge_cls(name=f"kvcached_{key}", documentation=help_text,
                                 labelnames=labelnames, multiprocess_mode="mostrecent")
            for key, help_text in _GAUGES.items()
        }

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        labels = self.per_engine_labelvalues[engine_idx]
        for key, gauge in self.gauges.items():
            value = transfer_stats_data.get(key)
            gauge.labels(*labels).set(float("nan") if value is None else value)
