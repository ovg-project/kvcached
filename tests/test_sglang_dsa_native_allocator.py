# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Resident DSA on SGLang 1.x: MLA manager plus index-K companion."""

import sys
from collections import Counter
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest
from test_sglang_rank_config import runtime  # noqa: F401  (fixture)

from kvcached.integration.sglang.dsv4_backing import SWABacking
from kvcached.integration.sglang.native import dsa as native_dsa
from kvcached.utils import KVCachedConfigError


@pytest.mark.parametrize("version,expected", [("1.0.0", True), ("1.0.1", True), ("0.5.20", False), (None, False)])
def test_native_dsa_follows_the_native_allocator_versions(monkeypatch, version, expected):
    from kvcached.integration.version_utils import VersionManager

    monkeypatch.setattr(VersionManager.get_instance(), "detect_version", lambda _: version)
    assert native_dsa.native_dsa_enabled() is expected


class Physical:
    """Exact physical page allocation for SWABacking."""

    def __init__(self, room):
        self.room, self.mapped = room, set()

    def wait_ready(self):
        pass

    def invalidate_physical_capacity(self):
        pass

    def alloc_exact(self, pages):
        if len(self.mapped) + len(pages) > self.room:
            return None
        self.mapped.update(pages)
        return pages

    def free(self, pages):
        self.mapped.difference_update(pages)


class Recording(native_dsa.DSAIndexCompanion):
    """Records zeroed pages instead of touching a device."""

    zeroed: list

    def _zero(self, pages):
        self.zeroed.append(pages)

    def _recover(self, missing, full_ids, count=0):
        return False  # no idle reserves to trim


def companion(room, *, native_pages=64, page_bytes=8448, physical=2 << 20):
    leases = SWABacking(Physical(room), native_pages=native_pages, native_page_bytes=page_bytes,
                        physical_page_bytes=physical)
    item = Recording(Mock(), leases, [])
    item.zeroed = []
    return item


def test_index_pages_are_the_mla_page_ids():
    item = companion(room=0, physical=8448)
    assert item._pages([3, 1]) == {1, 3}
    for bad in (0, 64):
        with pytest.raises(KVCachedConfigError):
            item._pages([bad])


def test_index_acquire_backs_and_zeroes_only_new_physical_pages():
    item = companion(room=4, physical=8448 * 2)
    assert item.acquire([1, 2], placement=[1, 2])
    assert item.leases.live == {1, 2} and item.zeroed == [{1}]
    assert item.acquire([3], placement=[3])
    assert item.zeroed[-1] == set()  # page 3 shares physical page 1 with page 2


def test_index_miss_holds_none_of_the_ids():
    item = companion(room=1, physical=8448)
    assert not item.acquire([1, 2], placement=[1, 2])
    assert not item.leases.live and not item.leases.manager.mapped


def test_index_release_unmaps_pages_without_live_ids():
    item = companion(room=4, physical=8448 * 2)
    assert item.acquire([2, 3, 4], placement=[2, 3, 4])
    item.release([2, 3])
    assert item.leases.live == {4} and item.leases.manager.mapped == {2}


def test_shrink_geometry_counts_live_ids_per_physical_page():
    item = companion(room=4, physical=8448 * 2)
    assert item.acquire([2, 3, 4], placement=[2, 3, 4])
    owners, widest, units = item.shrink_geometry()
    assert owners == dict(Counter({1: 2, 2: 1}))
    assert widest >= 1 and units == 2


@pytest.mark.parametrize("layers", [1, 4])
def test_index_bytes_count_a_page_in_every_owning_layer(layers):
    from kvcached.integration.sglang.native.companion import LeaseCompanion

    mib, page = 1 << 20, 8448
    physical = 2 * mib
    allocator = NS(get_num_reserved_pages=lambda: 0, get_avail_physical_bytes=lambda: 0)
    index = Mock(page_allocator=allocator)
    index._memory_limit_page_bundle_bytes.return_value = physical * layers
    index.available_size.return_value = 0
    full = NS(reserved_blocks=[], page_allocator=allocator, _priority_reserve_debt=0,
              demand_pages=lambda need, include_reserves=False: 0,
              _memory_limit_page_bundle_bytes=lambda: 0)
    item = object.__new__(LeaseCompanion)
    item.leases = SWABacking(index, native_pages=1024, native_page_bytes=page, physical_page_bytes=physical)
    item.full_manager = full
    item.pages_per_layer = 1024
    # Past page zero's slack, one more ID maps a page in every owning layer.
    assert item._demand_bytes(physical // page + 1) == physical * layers
    # Reclaimable full memory worth one such page backs one page of IDs.
    full.page_allocator = NS(get_num_reserved_pages=lambda: 1, get_avail_physical_bytes=lambda: 0)
    full._memory_limit_page_bundle_bytes = lambda: physical * layers
    assert item.available_size() == 2 * (physical // page) - 1


def build_module(runtime, monkeypatch, *, hooks):  # noqa: F811
    from kvcached.integration import sglang
    from kvcached.integration.sglang import dsa_pool
    from kvcached.integration.sglang.scheduler import config, rank_coordination

    monkeypatch.setattr(dsa_pool, "enable_kvcached", lambda: True)
    monkeypatch.setattr(rank_coordination, "installed", lambda: hooks)
    monkeypatch.setattr(config, "rank_coordination_fallback_reason", lambda: "no hooks")
    monkeypatch.setattr(native_dsa, "native_dsa_enabled", lambda: True)
    monkeypatch.setattr(sglang, "interfaces", NS(per_layer_layout_available=lambda: True,
                                                 init_kvcached=Mock()), raising=False)

    class Pool:
        index: Any = None
        size = index_buf_size = 8192
        page_size, kv_cache_dim, layer_num, index_kpool = 64, 576, 1, 1
        device = "cuda"

        def _create_buffers(self):
            self.kv_buffer = "native MLA"

        def _create_index_key_cache(self):
            return "native index"

    class Configurator:
        device = "cuda"
        is_draft_worker = False
        spec_algorithm = NS(is_none=lambda: True)
        model_config = NS(hf_config=NS(model_type="glm_moe_dsa"))

        def _build_dsa_kv_pool(self, **kwargs):
            pool = Pool()
            pool._create_buffers()
            pool.index = pool._create_index_key_cache()
            return pool

    parallel = runtime["parallel"]
    parallel.tp_size, parallel.tp_rank, parallel.pp_rank = 2, 0, 0
    parallel.attn_dp_size = parallel.attn_dcp_size = 1
    runtime["memory"].enable_unified_cache_external_linker = False
    runtime["exec"].features = NS(enable_memory_saver=False)
    module = NS(KVCacheConfigurator=Configurator, DSATokenToKVPool=Pool,
                **{f"get_{key}": lambda value=value: value for key, value in runtime.items()})
    patch = dsa_pool.ResidentDSAPoolPatch()
    monkeypatch.setattr(patch.version_manager, "detect_version", lambda _: "1.0.0")
    assert patch.apply(module)
    return module


def test_tp_builder_binds_index_to_the_mla_manager(runtime, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip=None)))
    order = []
    manager = Mock()
    manager.page_allocator.start_prealloc_thread.side_effect = lambda: order.append("prealloc")

    def mla(pool, group):
        order.append("mla")
        return "managed MLA", manager

    def index(pool, group):
        assert pool.kvcached_allocator is manager
        order.append("index")
        return "managed index", NS(manager=Mock())

    monkeypatch.setattr(native_dsa, "create_dsa_mla_manager", mla)
    monkeypatch.setattr(native_dsa, "create_dsa_index_companion", index)
    monkeypatch.setitem(sys.modules, "sglang.srt.environ",
                        NS(envs=NS(SGLANG_DSA_TOPK_BROADCAST=NS(get=lambda: False))))
    # TP without rank-coordination hooks: ranks agree on capacity misses instead.
    module = build_module(runtime, monkeypatch, hooks=False)
    config = module.KVCacheConfigurator()
    assert not config._kvcached_use_native_dsa()
    pool = config._build_dsa_kv_pool()
    assert (pool.kv_buffer, pool.index) == ("managed MLA", "managed index")
    assert pool.kvcached_allocator is manager
    assert not hasattr(pool, "_kvcached_dsa_mla_backing")
    assert order == ["mla", "index", "prealloc"]


def test_tp_builder_rejects_topk_broadcast(runtime, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip=None)))
    monkeypatch.setitem(sys.modules, "sglang.srt.environ",
                        NS(envs=NS(SGLANG_DSA_TOPK_BROADCAST=NS(get=lambda: True))))
    mla = Mock()
    monkeypatch.setattr(native_dsa, "create_dsa_mla_manager", mla)
    module = build_module(runtime, monkeypatch, hooks=False)
    with pytest.raises(KVCachedConfigError, match="SGLANG_DSA_TOPK_BROADCAST"):
        module.KVCacheConfigurator()._build_dsa_kv_pool()
    mla.assert_not_called()


def test_native_allocator_skips_rank_coordination(monkeypatch):
    from kvcached.integration.sglang.scheduler import pipeline

    monkeypatch.setitem(sys.modules, "sglang.srt.configs.model_config", NS(is_deepseek_v4=lambda _: False))
    scheduler = NS(model_config=NS(hf_config=NS(model_type="glm_moe_dsa")),
                   token_to_kv_pool_allocator=NS(kvcached_allocator=Mock()))
    monkeypatch.setattr(pipeline, "scheduler_parallel", lambda _: NS(tp_size=2, pp_size=1))
    assert pipeline.select_rank_coordination(scheduler) is False
