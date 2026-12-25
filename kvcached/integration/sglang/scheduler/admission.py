# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Resolve SGLang's prefill hooks without importing the scheduler at plugin load."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

_LEGACY = "sglang.srt.managers.schedule_policy"
_ADMISSION = "sglang.srt.managers.scheduler_components.prefill_admission"


def admission_module_name() -> str:
    # 1.0.1 split admission from ranking. The old SchedulePolicy name now
    # denotes an enum, not the owner of calc_priority.
    if _ADMISSION in sys.modules:
        return _ADMISSION
    if _LEGACY in sys.modules:
        return _LEGACY
    from kvcached.integration.version_utils import VersionManager, VersionRange

    version = VersionManager.get_instance().detect_version("sglang")
    return _ADMISSION if version and VersionRange(">=1.0.1").contains(version) else _LEGACY


def admission_module() -> ModuleType:
    return importlib.import_module(admission_module_name())


def order_waiting(scheduler: Any, running_batch: Any) -> Any:
    planner = getattr(scheduler, "schedule_planner", None)
    if planner is None:
        return scheduler.policy.calc_priority(
            scheduler.waiting_queue, running_batch, processed_tokens=scheduler.processed_tokens_counter
        )
    bootstrap = scheduler.disagg_prefill_bootstrap_queue
    return planner.calc_priority(
        scheduler.waiting_queue,
        running_batch.reqs,
        processed_tokens=scheduler.processed_tokens_counter,
        bootstrap_queue=bootstrap.queue if bootstrap is not None else [],
    )


def running_limit(scheduler: Any) -> int:
    cap = getattr(scheduler, "get_max_running_requests", None)
    return int(cap() if cap is not None else scheduler.max_running_requests)
