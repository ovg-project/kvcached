# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native hash semantics in vLLM 0.26 through 0.36, and 0.30–0.36 event support.

Run this file separately in that image: older tests install process-wide vLLM
stubs, which cannot validate inherited metadata methods.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from importlib.metadata import PackageNotFoundError, version as distribution_version

import pytest


class PhysicalPool:
    def __init__(self, size):
        self.free_ids = list(range(1, size))
        self.allocated = set()
        self.reported_free = None
        self.block_mem_size = 16 * 32
        self.page_size = 4 * self.block_mem_size
        self.page_allocator = object()

    def get_page_occupancy(self, pages):
        return {page: sum(bid // 4 == page for bid in self.allocated | {0})
                for page in pages}

    def alloc(self, count):
        if count > len(self.free_ids):
            return None
        ids, self.free_ids = self.free_ids[:count], self.free_ids[count:]
        self.allocated.update(ids)
        return ids

    def free(self, ids):
        for block_id in ids:
            assert block_id in self.allocated
            self.allocated.remove(block_id)
            self.free_ids.append(block_id)

    def available_size(self):
        return len(self.free_ids) if self.reported_free is None else self.reported_free


@pytest.fixture
def native_pool_factory(monkeypatch):
    try:
        installed_version = distribution_version("vllm")
    except PackageNotFoundError:
        pytest.skip("Native metadata checks require vLLM 0.26 through 0.36")
    supported_versions = ("0.26.", "0.27.", "0.28.", "0.29.", "0.30.", "0.31.", "0.32.", "0.33.", "0.34.", "0.35.", "0.36.")
    if not installed_version.startswith(supported_versions):
        pytest.skip("Native metadata checks target vLLM 0.26 through 0.36")
    vllm = importlib.import_module("vllm")
    version = getattr(vllm, "__version__", "")
    if not isinstance(version, str) or not version.startswith(supported_versions):
        pytest.skip("Native metadata checks require real vLLM, not test stubs")
    native = importlib.import_module("vllm.v1.core.block_pool")
    if not isinstance(getattr(native, "__file__", None), str):
        pytest.skip("Run this file separately: other tests installed a vLLM stub")

    from kvcached.integration.vllm.native_block_pool import NativeBlockPoolMixin
    from kvcached.integration.vllm.patches import ElasticBlockPoolPatch

    interface = types.ModuleType("kvcached.integration.vllm.interfaces")
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    package = importlib.import_module("kvcached.integration.vllm")
    monkeypatch.setattr(package, "interfaces", interface, raising=False)

    def make(size=8, cache_cap=-1, enable_caching=True, events=False, num_hash_lookahead_tokens=0,
             geometry=None, native_lifetimes=False):
        if events and not installed_version.startswith(("0.30.", "0.31.", "0.32.", "0.33.", "0.34.", "0.35.", "0.36.")):
            pytest.skip("Elastic KV event checks target vLLM 0.30–0.36")
        physical = PhysicalPool(size)
        setattr(interface, "get_kv_cache_manager", lambda *args, **kwargs: physical)
        setattr(interface, "_create_cache_manager", lambda *args: physical)
        target = types.ModuleType("_native_metadata_elastic_pool")
        setattr(target, "BlockPool", native.BlockPool)
        setattr(target, "KVCacheBlock", native.KVCacheBlock)
        assert ElasticBlockPoolPatch().apply(target)
        cls = target.ElasticBlockPool
        assert issubclass(cls, NativeBlockPoolMixin)
        if native_lifetimes:
            from kvcached.integration.vllm.native_block_pool import native_lifetime_pool
            from kvcached.integration.vllm.patches import VLLM_NATIVE_LIFETIME_RANGE, VersionRange

            if not VersionRange(VLLM_NATIVE_LIFETIME_RANGE).contains(installed_version):
                pytest.skip("Native block ownership requires vLLM 0.34+")
            cls = native_lifetime_pool(cls, native.BlockPool)
        pool = cls(
            num_gpu_blocks=size,
            block_size=16,
            cell_size=32,
            num_layers=1,
            enable_caching=enable_caching,
            enable_kv_cache_events=events,
            max_cached_blocks=cache_cap,
            hash_block_size=4,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            mrv2_geometry=geometry,
        )
        assert pool.cache_partial_block.__func__ is native.BlockPool.cache_partial_block
        assert pool.move_block_hashes.__func__ is native.BlockPool.move_block_hashes
        assert pool._insert_block_hash.__func__ is native.BlockPool._insert_block_hash
        assert pool._remove_cached_block_hashes.__func__ is native.BlockPool._remove_cached_block_hashes
        return pool, physical

    return make


def request():
    return types.SimpleNamespace(block_hashes=[b"a", b"b", b"c", b"d"])


def test_qsa_watermark_and_utilization_exclude_unallocatable_ids(native_pool_factory, monkeypatch):
    from vllm.v1.core import kv_cache_manager
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from kvcached.integration.version_utils import VersionRange
    from kvcached.integration.vllm.model_runner_v2 import CacheGeometry
    from kvcached.integration.vllm.patches import VLLM_MRV2_RANGE, KVCacheManagerAllocateSlotsPatch

    if not VersionRange(VLLM_MRV2_RANGE).contains(distribution_version("vllm")):
        pytest.skip("requires the QSA Model Runner V2 adapter")

    geometry = CacheGeometry(1024, 1_081_344, 2, 4 * 1024**2, has_qsa_ring=True)
    pool, physical = native_pool_factory(size=128, geometry=geometry)
    assert len(pool.kv_block_pool) == 128
    physical.reported_free = 127
    assert pool.get_usage() == 0
    physical.reported_free = 126
    assert pool.get_usage() == pytest.approx(1 / 127)

    class Manager(kv_cache_manager.KVCacheManager):
        pass

    module = types.ModuleType("test_qsa_native_manager")
    setattr(module, "KVCacheManager", Manager)
    assert KVCacheManagerAllocateSlotsPatch().apply(module)
    coordinator = types.SimpleNamespace(block_pool=pool, single_type_managers=[])
    monkeypatch.setattr(kv_cache_manager, "get_kv_cache_coordinator", lambda **kw: coordinator)
    config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[])
    manager = Manager(config, max_model_len=4096, scheduler_block_size=1024, hash_block_size=1024, watermark=0.5)
    assert manager.watermark_blocks == 63  # floor(0.5 * 127 allocatable blocks)


def test_qsa_ring_keeps_one_private_block_until_request_free(native_pool_factory):
    pool, physical = native_pool_factory(size=3)
    kv = importlib.import_module("vllm.v1.kv_cache_interface")
    if not hasattr(kv, "CircularBufferSpec") and not hasattr(kv, "KVCacheGroup"):
        pytest.skip("vLLM does not provide the QSA ring manager")
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

    if hasattr(kv, "KVCacheGroup"):
        spec = kv.AttentionSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
        ring = kv.KVCacheGroup.from_layers({"ring": CircularBufferManager.layer_config(spec)})
    else:
        ring = kv.CircularBufferSpec(block_size=4, num_kv_heads=1, head_size=128,
                                     head_size_v=0, dtype=torch.bfloat16)
    manager = CircularBufferManager(
        ring, pool, enable_caching=True, kv_cache_group_id=0, scheduler_block_size=16,
    )
    first, = manager.allocate_new_blocks("first", 16, 16)
    assert manager.allocate_new_blocks("first", 128, 128) == []
    second, = manager.allocate_new_blocks("second", 128, 128)
    assert first.block_id != second.block_id
    assert physical.allocated == {first.block_id, second.block_id}
    # vLLM 0.30 added a required keyword to the cache publication hook.
    if "replay_boundaries" in inspect.signature(manager.cache_blocks).parameters:
        manager.cache_blocks(request(), 128, replay_boundaries=[])
    else:
        manager.cache_blocks(request(), 128)
    manager.free("first")
    assert physical.allocated == {second.block_id}
    replacement, = manager.allocate_new_blocks("replacement", 16, 16)
    assert replacement.block_id == first.block_id
    assert replacement.block_hash is None


def cache_full(pool, block):
    pool.cache_full_blocks(request(), [block], 0, 1, 16, 0)


def cache_partial(pool, block, num_tokens):
    return pool.cache_partial_block(request(), block, num_tokens, 0, 16)


def test_superseded_checkpoints_keep_fifo_eviction_order(native_pool_factory):
    pool, _ = native_pool_factory(size=7)
    ordinary, first, second, immediate, held, reused = pool.get_new_blocks(6)
    for block in (ordinary, first, second, immediate, held, reused):
        cache_full(pool, block)
    pool.free_blocks([ordinary, first, second, reused])
    pool.deprioritize_blocks([first, held, reused])
    pool.deprioritize_blocks([second])
    pool.touch([reused])
    pool.free_blocks([reused])
    pool.free_blocks([immediate], evict_first=True)
    assert [pool.get_new_blocks(1)[0] for _ in range(5)] == [
        immediate, first, second, ordinary, reused,
    ]
    assert held.ref_cnt == 1


def test_deprioritizing_foreign_or_released_id_preserves_local_owner(native_pool_factory):
    pool, _ = native_pool_factory(size=4)
    other, _ = native_pool_factory(size=4)
    ordinary, latest, uncached = pool.get_new_blocks(3)
    _, foreign = other.get_new_blocks(2)
    assert foreign.block_id == latest.block_id
    cache_full(other, foreign)
    other.free_blocks([foreign])
    for block in (ordinary, latest):
        cache_full(pool, block)
    pool.free_blocks([ordinary, latest, uncached])
    pool.deprioritize_blocks([foreign, uncached, pool.null_block])
    assert pool.get_new_blocks(1) == [uncached]
    assert pool.get_new_blocks(1) == [ordinary]


def test_deferred_free_returns_blocks_to_their_owner(native_pool_factory):
    first, first_physical = native_pool_factory(enable_caching=False)
    if not hasattr(first, "_weak_self"):
        pytest.skip("Deferred release across pools was added in vLLM 0.34")
    second, second_physical = native_pool_factory(enable_caching=False)
    local, = first.get_new_blocks(1)
    foreign, = second.get_new_blocks(1)
    assert local.block_id == foreign.block_id
    first.free_blocks([foreign, local], evict_first=True)
    assert local.ref_cnt == foreign.ref_cnt == 0
    assert not first_physical.allocated and not second_physical.allocated


def test_native_alias_eviction_preserves_duplicate_and_reuses_clean_slot(native_pool_factory):
    pool, physical = native_pool_factory(size=3)
    first, second = pool.get_new_blocks(2)
    cache_full(pool, first)
    cache_full(pool, second)
    cache_partial(pool, first, 8)
    assert first.block_hash_num_tokens == 16
    assert pool.get_cached_block(b"b", [0]) == [first]

    pool.free_blocks([first, second])
    pool.evict_blocks({first.block_id})
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) == [second]
    assert first.block_id not in pool.cached_block_hashes_by_block
    assert physical.allocated == {second.block_id}

    reused, = pool.get_new_blocks(1)
    assert reused is first and reused.block_hash is None
    assert pool.get_cached_block(b"d", [0]) == [second]


def test_native_eviction_invalidates_lookup_but_keeps_a_live_block(native_pool_factory):
    pool, physical = native_pool_factory(size=3)
    first, last = pool.get_new_blocks(2)
    cache_full(pool, first)
    cache_partial(pool, first, 8)
    cache_full(pool, last)
    pool.free_blocks([last])
    pool.evict_blocks({-1, len(pool.blocks), first.block_id})

    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) == [last]
    assert first.block_hash is None and first.ref_cnt == 1
    assert physical.allocated == {first.block_id, last.block_id}
    pool.free_blocks([first])
    assert physical.allocated == {last.block_id}
    assert pool.reset_prefix_cache() and not physical.allocated


def test_native_partial_promotion_drops_old_aliases_and_sets_boundary(native_pool_factory):
    pool, _ = native_pool_factory()
    block, = pool.get_new_blocks(1)
    cache_partial(pool, block, 8)
    cache_partial(pool, block, 4)
    assert pool.get_cached_block(b"a", [0]) == [block]
    assert pool.get_cached_block(b"b", [0]) == [block]

    cache_full(pool, block)
    assert block.block_hash_num_tokens == 16
    assert pool.get_cached_block(b"a", [0]) is None
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) == [block]
    assert block.block_id not in pool.cached_block_hashes_by_block


def test_native_cow_move_keeps_copy_endpoints_alive_then_reset_frees_cache(native_pool_factory):
    pool, physical = native_pool_factory()
    source, destination = pool.get_new_blocks(2)
    cache_full(pool, source)
    cache_partial(pool, source, 8)
    # Match the producer COW path: source keeps its request and worker-copy
    # references, destination's allocation reference belongs to the pending copy.
    source.ref_cnt += 1
    pool.move_block_hashes(source, destination)
    assert source.block_hash is None
    assert destination.block_hash_num_tokens == 16
    assert pool.get_cached_block(b"b", [0]) == [destination]
    assert pool.get_cached_block(b"d", [0]) == [destination]

    pool.free_blocks([source])  # request cancellation before worker copy
    assert physical.allocated == {source.block_id, destination.block_id}
    assert pool.reset_prefix_cache() is False
    pool.free_blocks([source, destination])  # copy finished
    assert physical.allocated == {destination.block_id}

    # A colocated peer can exhaust physical availability even when all local
    # requests are finished; that must not make an idle cache impossible to reset.
    physical.reported_free = 0
    assert pool.reset_prefix_cache() is True
    assert not physical.allocated
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) is None
    assert not pool.cached_block_hashes_by_block
    assert destination.block_hash is None


def test_native_cache_cap_evicts_all_aliases_through_existing_lru(native_pool_factory):
    pool, physical = native_pool_factory(cache_cap=0)
    block, = pool.get_new_blocks(1)
    cache_full(pool, block)
    cache_partial(pool, block, 8)
    pool.free_blocks([block])
    assert not physical.allocated
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) is None
    assert block.block_hash is None


@pytest.fixture
def event_pool_factory(native_pool_factory):
    def make(**kwargs):
        pool, _ = native_pool_factory(events=True, **kwargs)
        return pool
    return make


def event_request(session="session-a"):
    return types.SimpleNamespace(
        block_hashes=[b"a", b"b", b"c", b"d"], all_token_ids=list(range(16)),
        session_id=session, lora_request=None, mm_features=[], cache_salt=None,
        prompt_embeds=None,
    )


def test_native_event_store_reuse_and_wire_format(event_pool_factory):
    import msgspec
    from vllm.distributed.kv_events import BlockStored, KVEventBatch
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    pool = event_pool_factory()
    block, = pool.get_new_blocks(1)
    pool.cache_full_blocks(event_request(), [block], 0, 1, 16, 0)
    event, = pool.take_events()
    assert isinstance(event, BlockStored)
    assert event.block_hashes == [maybe_convert_block_hash(b"d")]
    assert event.parent_block_hash is None and event.token_ids == list(range(16))
    assert event.group_idx == 0 and event.session_id == "session-a"
    batch = KVEventBatch(ts=1.0, events=[event])
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(batch), type=KVEventBatch) == batch
    assert pool.take_events() == []
    pool.free_blocks([block])
    pool.touch([block])
    pool.emit_cached_block_events(event_request("session-b"), 1, 16, 0)
    reused, = pool.take_events()
    assert reused.session_id == "session-b" and reused.block_hashes == event.block_hashes
    assert block.ref_cnt == 1
    pool.free_blocks([block])


def test_events_include_tokens_covered_by_lookahead_hash(event_pool_factory):
    from vllm.distributed.kv_events import BlockStored

    if "lookahead_token_ids" not in BlockStored.__struct_fields__:
        pytest.skip("This vLLM does not publish hash lookahead in cache events")
    pool = event_pool_factory(num_hash_lookahead_tokens=2)
    req = event_request()
    req.all_token_ids.extend([16, 17])
    block, = pool.get_new_blocks(1)
    pool.cache_full_blocks(req, [block], 0, 1, 16, 0)
    stored, = pool.take_events()
    pool.emit_cached_block_events(req, 1, 16, 0)
    reused, = pool.take_events()
    assert stored.lookahead_token_ids == reused.lookahead_token_ids == [[16, 17]]
    pool.cache_partial_block(req, block, 8, 0, 16)
    partial, = pool.take_events()
    assert partial.lookahead_token_ids == [[8, 9]]


def test_native_event_cap_eviction_removes_primary_and_alias(event_pool_factory):
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    pool = event_pool_factory(cache_cap=0)
    block, = pool.get_new_blocks(1)
    pool.cache_full_blocks(event_request(), [block], 0, 1, 16, 0)
    pool.cache_partial_block(event_request(), block, 8, 0, 16)
    pool.take_events()
    pool.free_blocks([block])
    events = pool.take_events()
    assert len(events) == 2 and all(isinstance(e, BlockRemoved) for e in events)
    assert {h for e in events for h in e.block_hashes} == {
        maybe_convert_block_hash(b"b"), maybe_convert_block_hash(b"d")}
    assert all(e.medium == "GPU" and e.group_idx == 0 for e in events)
    assert pool.get_cached_block(b"b", [0]) is None
    assert pool.get_cached_block(b"d", [0]) is None
    assert block.block_hash is None


@pytest.mark.parametrize("alias_tokens", [None, 8])
def test_native_event_duplicate_owner_survives_cache_cap(event_pool_factory, alias_tokens):
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    pool = event_pool_factory(cache_cap=0)
    short, long = pool.get_new_blocks(2)
    for block in (short, long):
        pool.cache_full_blocks(event_request(), [block], 0, 1, 16, 0)
        if alias_tokens is not None:
            pool.cache_partial_block(event_request(), block, alias_tokens, 0, 16)
    pool.take_events()

    pool.free_blocks([short])
    assert short.block_hash is None and long.ref_cnt == 1
    assert pool.kv_cache_manager.allocated == {long.block_id}
    assert pool.get_cached_block(b"d", [0]) == [long]
    if alias_tokens is not None:
        assert pool.get_cached_block(b"b", [0]) == [long]
    assert pool.take_events() == []

    pool.free_blocks([long])
    events = pool.take_events()
    assert all(isinstance(event, BlockRemoved) for event in events)
    expected = {maybe_convert_block_hash(b"d")}
    if alias_tokens is not None:
        expected.add(maybe_convert_block_hash(b"b"))
    assert {h for event in events for h in event.block_hashes} == expected
    assert len(events) == len(expected)
    assert pool.get_cached_block(b"d", [0]) is None
    assert not pool.kv_cache_manager.allocated


def test_native_event_alias_survives_other_primary_eviction(event_pool_factory):
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    pool = event_pool_factory(cache_cap=0)
    first, survivor = pool.get_new_blocks(2)
    pool.cache_full_blocks(event_request(), [first], 0, 1, 16, 0)
    pool.cache_partial_block(event_request(), first, 8, 0, 16)
    pool.cache_partial_block(event_request(), survivor, 12, 0, 16)
    pool.cache_partial_block(event_request(), survivor, 8, 0, 16)
    pool.take_events()

    pool.free_blocks([first])
    events = pool.take_events()
    assert len(events) == 1 and isinstance(events[0], BlockRemoved)
    assert events[0].block_hashes == [maybe_convert_block_hash(b"d")]
    assert pool.get_cached_block(b"b", [0]) == [survivor]
    assert pool.get_cached_block(b"c", [0]) == [survivor]

    pool.free_blocks([survivor])
    assert {h for event in pool.take_events() for h in event.block_hashes} == {
        maybe_convert_block_hash(b"b"), maybe_convert_block_hash(b"c")}


def test_native_event_removal_is_scoped_to_group(event_pool_factory):
    pool = event_pool_factory(cache_cap=0)
    first, survivor = pool.get_new_blocks(2)
    pool.cache_full_blocks(event_request(), [first], 0, 1, 16, 0)
    pool.cache_full_blocks(event_request(), [survivor], 0, 1, 16, 1)
    pool.take_events()
    pool.free_blocks([first])
    event, = pool.take_events()
    assert event.group_idx == 0
    assert pool.get_cached_block(b"d", [1]) == [survivor]
    pool.free_blocks([survivor])
    event, = pool.take_events()
    assert event.group_idx == 1


def test_native_event_partial_promotion_keeps_duplicate_owner(event_pool_factory):
    from vllm.distributed.kv_events import BlockRemoved

    pool = event_pool_factory()
    first, survivor = pool.get_new_blocks(2)
    for block in (first, survivor):
        pool.cache_partial_block(event_request(), block, 8, 0, 16)
    pool.take_events()
    pool.cache_partial_block(event_request(), first, 12, 0, 16)
    assert pool.get_cached_block(b"b", [0]) == [survivor]
    assert not any(isinstance(event, BlockRemoved) for event in pool.take_events())
    pool.free_blocks([first, survivor])


def test_native_event_reset_waits_for_shared_references(event_pool_factory):
    from vllm.distributed.kv_events import AllBlocksCleared

    pool = event_pool_factory()
    block, = pool.get_new_blocks(1)
    pool.cache_full_blocks(event_request(), [block], 0, 1, 16, 0)
    pool.take_events()
    pool.touch([block])
    pool.free_blocks([block])
    assert block.ref_cnt == 1 and pool.reset_prefix_cache() is False
    assert pool.take_events() == []
    pool.free_blocks([block])
    assert pool.reset_prefix_cache() is True
    assert isinstance(pool.take_events()[-1], AllBlocksCleared)
    assert pool.get_cached_block(b"d", [0]) is None


def test_native_event_reset_without_prefix_caching(event_pool_factory):
    from vllm.distributed.kv_events import AllBlocksCleared

    pool = event_pool_factory(enable_caching=False)
    blocks = pool.get_new_blocks(2)
    pool.free_blocks(blocks)
    assert pool.take_events() == []
    assert pool.reset_prefix_cache() is True
    assert pool.take_events() == [AllBlocksCleared()]
    assert pool.take_events() == []


@pytest.mark.parametrize("failures", [1, 20])
def test_native_event_capacity_recovery_preserves_shared_prefix(
    native_pool_factory, monkeypatch, failures,
):
    from vllm.distributed.kv_events import BlockStored

    from kvcached.utils import KVCachePoolExhausted

    pool, physical = native_pool_factory(events=True)
    source, = pool.get_new_blocks(1)
    pool.cache_full_blocks(event_request(), [source], 0, 1, 16, 0)
    pool.touch([source])
    pool.take_events()
    allocate = physical.alloc
    calls = []

    def capacity_miss(count):
        calls.append(count)
        return None if len(calls) <= failures else allocate(count)

    monkeypatch.setattr(physical, "alloc", capacity_miss)
    if failures == 1:
        destination, = pool.get_new_blocks(1)
        assert calls == [1, 1]
    else:
        for _ in range(10):
            with pytest.raises(KVCachePoolExhausted):
                pool.get_new_blocks(1)
            assert physical.allocated == {source.block_id}
            assert source.ref_cnt == 2
            assert pool.get_cached_block(b"d", [0]) == [source]
            assert pool.take_events() == []
        assert calls == [1] * 20
        monkeypatch.setattr(physical, "alloc", allocate)
        destination, = pool.get_new_blocks(1)

    assert pool.take_events() == []
    pool.cache_full_blocks(event_request(), [destination], 0, 1, 16, 1)
    event, = pool.take_events()
    assert isinstance(event, BlockStored) and event.group_idx == 1
    assert source.ref_cnt == 2 and pool.get_cached_block(b"d", [0]) == [source]
    pool.free_blocks([source, source, destination])
    assert pool.reset_prefix_cache() is True
    assert not physical.allocated


def test_native_event_allocation_errors_propagate(native_pool_factory, monkeypatch):
    pool, physical = native_pool_factory(events=True)

    def invariant_failure(count):
        raise ValueError("physical allocator invariant failure")

    monkeypatch.setattr(physical, "alloc", invariant_failure)
    with pytest.raises(ValueError, match="invariant failure"):
        pool.get_new_blocks(1)
    assert not physical.allocated and pool.take_events() == []


def test_native_event_allocation_failure_keeps_real_evictions(native_pool_factory, monkeypatch):
    from vllm.distributed.kv_events import BlockRemoved

    from kvcached.utils import KVCachePoolExhausted

    pool, physical = native_pool_factory(size=5, events=True)
    cached = pool.get_new_blocks(3)
    live, = pool.get_new_blocks(1)
    pool.cache_full_blocks(event_request(), cached[:1], 0, 1, 16, 0)
    for group, block in enumerate(cached[1:], start=1):
        pool.cache_full_blocks(event_request(), [block], 0, 1, 16, group)
    pool.free_blocks(cached)
    pool.take_events()
    physical.reported_free = 0
    monkeypatch.setattr(physical, "alloc", lambda count: None)

    with pytest.raises(KVCachePoolExhausted):
        pool.get_new_blocks(3)
    events = pool.take_events()
    assert len(events) == 3 and all(isinstance(event, BlockRemoved) for event in events)
    assert {event.group_idx for event in events} == {0, 1, 2}
    assert physical.allocated == {live.block_id} and live.ref_cnt == 1
    assert all(pool.get_cached_block(b"d", [group]) is None for group in range(3))
    pool.free_blocks([live])


@pytest.mark.parametrize("caching", [True, False])
def test_mha_native_lifetimes(native_pool_factory, caching):
    first, memory = native_pool_factory(size=4, enable_caching=caching, native_lifetimes=True)
    from vllm.v1.core.block_pool import BlockPool

    second, other = native_pool_factory(size=4, enable_caching=caching, native_lifetimes=True)
    assert type(first).free_blocks is BlockPool.free_blocks
    assert type(first).touch is BlockPool.touch
    live, cached, partial = first.get_new_blocks(3)
    foreign, = second.get_new_blocks(1)
    assert foreign.block_id == live.block_id
    if caching:
        cache_full(first, cached)
    first.touch([live, first.null_block])
    first.free_blocks(iter([live, first.null_block, foreign, cached, partial]))
    assert not other.allocated and live.ref_cnt == 1
    assert memory.allocated == ({live.block_id, cached.block_id} if caching else {live.block_id})
    if caching:
        assert first.get_cached_block(b"d", [0]) == [cached]
        first.touch([cached])
        assert cached.ref_cnt == 1 and not first._evictable_blocks
        first.free_blocks([cached], evict_first=True)
        assert list(first._early_evictions) == [cached.block_id]
        reused = first.get_new_blocks(2)
        assert cached in reused and first.get_cached_block(b"d", [0]) is None
        first.free_blocks(reused)
    first.free_blocks([live])
    assert first.reset_prefix_cache() and not memory.allocated


def test_mha_capacity_miss_preserves_held_prefix(native_pool_factory, monkeypatch):
    from kvcached.utils import KVCachePoolExhausted

    pool, physical = native_pool_factory(size=3, native_lifetimes=True)
    held, = pool.get_new_blocks(1)
    cache_full(pool, held)
    with pytest.raises(KVCachePoolExhausted):
        pool.get_new_blocks(2)

    allocate = physical.alloc
    monkeypatch.setattr(physical, "alloc", lambda count: None)
    with pytest.raises(KVCachePoolExhausted):
        pool.get_new_blocks(1)
    assert held.ref_cnt == 1 and pool.get_cached_block(b"d", [0]) == [held]
    assert physical.allocated == {held.block_id}

    def broken_allocator(count):
        raise ValueError("allocator invariant")

    monkeypatch.setattr(physical, "alloc", broken_allocator)
    with pytest.raises(ValueError, match="allocator invariant") as error:
        pool.get_new_blocks(1)
    assert type(error.value) is ValueError

    monkeypatch.setattr(physical, "alloc", allocate)
    new, = pool.get_new_blocks(1)
    assert new is not held and new.ref_cnt == 1
    pool.free_blocks([held, new])
    assert pool.reset_prefix_cache() and not physical.allocated


def hybrid_managers(pool, policy):
    import torch
    from vllm.v1 import kv_cache_interface as kv
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )

    from kvcached.integration.vllm.model_runner_v2 import native_block_plan

    attention = dict(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    state = dict(block_size=16, shapes=((2, 4),), dtypes=(torch.float16,))
    other = SlidingWindowManager if policy == "window" else MambaManager
    if hasattr(kv, "KVCacheGroup"):
        spec = kv.AttentionSpec(**attention)
        layer = (other.layer_config(spec, sliding_window=17) if policy == "window" else
                 other.layer_config(kv.MambaSpec(**state), enable_prefix_caching=True))
        groups = [kv.KVCacheGroup.from_layers({"aux": layer}),
                  kv.KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(spec)})]
        inputs = groups
    else:
        aux = (kv.SlidingWindowSpec(**attention, sliding_window=17) if policy == "window" else
               kv.MambaSpec(**state, mamba_cache_mode="align"))
        inputs = [aux, kv.FullAttentionSpec(**attention)]
        groups = [kv.KVCacheGroupSpec([name], spec) for name, spec in zip(("aux", "full"), inputs)]
    assert native_block_plan(groups) == ((other, 16), (FullAttentionManager, 16))
    return [cls(spec, block_pool=pool, enable_caching=True, kv_cache_group_id=i, scheduler_block_size=16)
            for i, (cls, spec) in enumerate(zip((other, FullAttentionManager), inputs))]


def test_native_window_retires_only_its_own_blocks(native_pool_factory):
    pool, memory = native_pool_factory(size=7, native_lifetimes=True)
    window, full = hybrid_managers(pool, "window")
    dense = full.allocate_new_blocks("r", 48, 48)
    sliding = list(window.allocate_new_blocks("r", 48, 48))
    window.remove_skipped_blocks("r", 48)
    assert window.req_to_blocks["r"] == [pool.null_block, pool.null_block, sliding[2]]
    assert memory.allocated == {b.block_id for b in [*dense, sliding[2]]}
    reused = full.allocate_new_blocks("r", 80, 80)
    assert {b.block_id for b in reused} == {b.block_id for b in sliding[:2]}
    window.free("r")
    full.free("r")
    assert not memory.allocated


def test_native_mamba_copy_rolls_back_when_attention_runs_out(native_pool_factory):
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

    from kvcached.integration.vllm.allocation_attempt import AllocationAttempt
    from kvcached.utils import KVCachePoolExhausted

    pool, memory = native_pool_factory(size=4, native_lifetimes=True)
    state, full = hybrid_managers(pool, "state")
    source, = state.allocate_new_blocks("r", 8, 8)
    pool.cache_partial_block(request(), source, 8, 0, 16)
    state._partial_hit_reqs["r"] = (0, source)
    blocker, = pool.get_new_blocks(1)
    coordinator = types.SimpleNamespace(single_type_managers=[state, full], get_num_blocks_to_allocate=lambda: 2,
                                       allocate_new_computed_blocks=lambda: None)
    coordinator.allocate_new_blocks = types.MethodType(KVCacheCoordinator.allocate_new_blocks, coordinator)
    attempt = AllocationAttempt(coordinator)
    attempt.begin("r")
    coordinator.get_num_blocks_to_allocate()
    with pytest.raises(KVCachePoolExhausted):
        coordinator.allocate_new_blocks("r", 12, 12)
    attempt.rollback()
    attempt.end()
    assert pool.get_cached_block(b"b", [0]) == [source]
    assert state.take_pending_cow_copies() == [] and source.ref_cnt == 1
    assert memory.allocated == {source.block_id, blocker.block_id}

    pool.free_blocks([blocker])
    coordinator.allocate_new_blocks("r", 12, 12)
    (src, dst), = state.take_pending_cow_copies()
    state.free("r")
    full.free("r")
    assert memory.allocated == {src.block_id, dst.block_id}
    assert not pool.reset_prefix_cache()
    pool.free_blocks([src, dst])
    assert pool.get_cached_block(b"b", [0]) == [dst]
    assert pool.reset_prefix_cache() and not memory.allocated


def test_same_step_cache_visibility(native_pool_factory):
    pool, _ = native_pool_factory()
    if not hasattr(pool, "is_block_unmaterialized"):
        pytest.skip("per-block materialization tracking requires 0.36")
    fresh, committed = pool.get_new_blocks(2)
    cache_full(pool, fresh)
    pool.cache_full_blocks(request(), [committed], 0, 1, 16, 1, materialized=True)
    assert pool.is_block_unmaterialized(fresh)
    assert not pool.is_block_unmaterialized(committed)
    pool.new_step_starts()
    assert not pool.is_block_unmaterialized(fresh)
