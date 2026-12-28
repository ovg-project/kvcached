# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Keep DSV4 slot occupancy separate from physical allocation headroom."""

import functools
from dataclasses import replace

from kvcached.integration.patch_base import BasePatch
from kvcached.integration.version_utils import VersionAwarePatch


class DeepSeekV4PoolStatsPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.scheduler_components.pool_stats_observer"
    target_class = "SchedulerPoolStatsObserver"
    patch_name = "dsv4_pool_stats"

    def apply(self, observer_mod) -> bool:
        if not self.initialize_version_info():
            return False
        observer_cls = self._get_target_class(observer_mod)
        # 1.0.0 reports the full pool and a tuple of named windows.
        windowed = callable(getattr(observer_cls, "_get_window_token_info", None))
        method = "_get_window_token_info" if windowed else "_get_swa_token_info"
        original = getattr(observer_cls, method, None)
        if not callable(original):
            return False
        if self._is_already_patched(original):
            return True

        @functools.wraps(original)
        def get_swa_token_info(observer, *args, **kwargs):
            stats = original(observer, *args, **kwargs)
            allocator = observer.token_to_kv_pool_allocator
            logical = getattr(allocator, "logical_attn_allocator", allocator)
            if getattr(logical, "_kvcached_dsv4_backing", None) is None:
                return stats
            hisparse = getattr(allocator, "hisparse_attn_allocator", None)
            for prefix in ("full", "swa"):
                logical_available = getattr(logical, f"_conserve_{prefix}_available_size", None)
                component, field = stats, f"{prefix}_"
                if windowed and prefix == "swa":
                    component, field = stats.target_window_stats(), ""
                    if component is None:
                        continue
                if windowed:
                    capacity = getattr(component, f"{field}capacity")
                else:
                    capacity = getattr(observer, f"{prefix}_tokens_per_layer")
                if not callable(logical_available) or capacity <= 0:
                    continue
                available = int(logical_available())
                if prefix == "full" and hisparse is not None:
                    # Native HiSparse device slots each cover compress_ratio FULL tokens.
                    available = min(available, hisparse.available_size() * allocator.compress_ratio)
                if windowed and observer_mod.is_cp_sharded_padded():
                    available = observer_mod.from_cp_sharded(available)
                used = capacity - available - getattr(component, f"{field}evictable_size")
                # Preserve the native HiSparse clamp; other conservation
                # failures must remain visible to the native checker.
                if observer.enable_hisparse:
                    used = max(0, used)
                setattr(component, f"{field}available_size", available)
                setattr(component, f"{field}num_used", used)
                setattr(component, f"{field}token_usage", used / capacity)
            return stats

        self._mark_as_patched(get_swa_token_info)
        setattr(observer_cls, method, get_swa_token_info)
        return True


class DeepSeekV4FullPoolCheckPatch(VersionAwarePatch, BasePatch):
    library = "sglang"
    target_module = "sglang.srt.managers.scheduler_components.invariant_checker"
    target_class = "SchedulerInvariantChecker"
    patch_name = "dsv4_full_pool_check"

    def apply(self, checker_mod) -> bool:
        if not self.initialize_version_info():
            return False
        checker_cls = self._get_target_class(checker_mod)
        original = getattr(checker_cls, "_check_full_pool", None)
        if not callable(original):
            return False
        if self._is_already_patched(original):
            return True

        @functools.wraps(original)
        def check_full_pool(checker, ps, *args, **kwargs):
            allocator = checker.token_to_kv_pool_allocator
            logical = getattr(allocator, "logical_attn_allocator", None)
            if (getattr(allocator, "hisparse_attn_allocator", None) is not None
                    and getattr(logical, "_kvcached_dsv4_backing", None) is not None
                    and getattr(ps, "full_capacity", getattr(checker, "full_tokens_per_layer", None))):
                # The native invariant accounts for every logical slot. A device
                # limit affects admission and load reports, not slot ownership.
                logical_available = getattr(logical, "_conserve_full_available_size", None)
                if callable(logical_available):
                    ps = replace(ps, full_available_size=logical_available())
            return original(checker, ps, *args, **kwargs)

        self._mark_as_patched(check_full_pool)
        checker_cls._check_full_pool = check_full_pool
        return True
