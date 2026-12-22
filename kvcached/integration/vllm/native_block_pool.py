# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native vLLM hash metadata and block lifetimes for the elastic physical pool."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from weakref import proxy, ref


class _BackingQueue:
    """Translate vLLM's free queue operations into elastic backing changes."""

    def __init__(self, pool: Any) -> None:
        self._pool = proxy(pool)

    def popleft_n(self, count: int) -> list[Any]:
        pool = self._pool
        return [pool.blocks[bid] for bid in pool._allocate_block_ids(count)]

    def remove(self, block: Any) -> None:
        self._pool._remove_evictable(block.block_id)

    def prepend_n(self, blocks: list[Any]) -> None:
        if blocks:
            self._pool._release_blocks(blocks, evict_first=True)

    def append_n(self, blocks: list[Any]) -> None:
        if blocks:
            self._pool._release_blocks(blocks, evict_first=False)


def native_lifetime_pool(elastic: Any, native: Any) -> type:
    """Use vLLM's block transitions with the page-aware queue on 0.34+."""

    from kvcached.utils import KVCachePoolExhausted

    class ElasticNativeBlockPool(elastic):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.free_block_queue = _BackingQueue(self)

        touch = native.touch
        free_blocks = native.free_blocks

        def get_new_blocks(self, num_blocks: int) -> list[Any]:
            try:
                return native.get_new_blocks(self, num_blocks)
            except ValueError as exc:
                # vLLM checks the queue length before popping. A concurrent
                # quota decrease must take the same retry path as a map miss.
                if exc.args != (f"Cannot get {num_blocks} free blocks from the pool",):
                    raise
                raise KVCachePoolExhausted(str(exc)) from exc

    return ElasticNativeBlockPool


class NativeBlockPoolMixin:
    """Combine native hash indexing with elastic ownership and copy lifetimes."""

    # Members supplied by the dynamically composed ElasticBlockPool.
    kv_block_pool: list[Any]
    _free_block_ids: Callable[[list[int]], None]
    enable_prefix_cache: bool
    enable_kv_cache_events: bool
    kv_event_queue: list[Any]
    _block_id_to_key: dict[int, Any]
    _evictable_blocks: OrderedDict[int, Any]
    _early_evictions: OrderedDict[int, None]
    _cached_blocks: dict[Any, dict[int, Any]]
    _evict_blocks_from_pool: Callable[[int], int]
    _remove_evictable: Callable[[int], Any]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool

        self._native_block_pool = BlockPool
        # 0.36 tracks same-step prefix hits until the next forward.
        self._unmaterialized_block_ids: set[int] = set()
        self.blocks = self.kv_block_pool
        self.enable_caching = self.enable_prefix_cache
        if hasattr(BlockHashToBlockMap, "clear"):  # vLLM 0.34 stores block IDs
            self._weak_self = ref(self)
            for block in self.blocks:
                block.pool = self._weak_self
            self.cached_block_hash_to_block = BlockHashToBlockMap(self.blocks)
        else:
            self.cached_block_hash_to_block = BlockHashToBlockMap()
        self.cached_block_hashes_by_block: dict[int, set[Any]] = {}
        self.metrics_collector = None
        # vLLM 0.30 native methods read these; kvcached never pins blocks.
        self._reuse_watchers: dict[int, Any] = {}
        if self.enable_kv_cache_events:
            from vllm.distributed.kv_events import MEDIUM_GPU

            self.medium = MEDIUM_GPU

    def get_cached_block(self, block_hash: Any, kv_cache_group_ids: list[int]) -> Any:
        if not self.enable_prefix_cache:
            return None
        return self._native_block_pool.get_cached_block(self, block_hash, kv_cache_group_ids)

    def cache_full_blocks(
        self,
        request: Any,
        blocks: list[Any],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
        **kwargs: Any,
    ) -> None:
        if self.enable_prefix_cache:
            self._native_block_pool.cache_full_blocks(
                self, request, blocks, num_cached_blocks, num_full_blocks,
                block_size, kv_cache_group_id, block_mask, **kwargs,
            )

    def _insert_block_hash(
        self, block_hash_with_group_id: Any, block: Any, num_tokens: int | None
    ) -> None:
        self._native_block_pool._insert_block_hash(
            self, block_hash_with_group_id, block, num_tokens
        )
        # The existing eviction/retention code only needs one ownership marker.
        # Native primary + alias indexes own the complete set of lookup keys.
        self._block_id_to_key[block.block_id] = block.block_hash

    def _remove_cached_block_hashes(self, block: Any) -> list[Any]:
        removed = self._native_block_pool._remove_cached_block_hashes(self, block)
        self._block_id_to_key.pop(block.block_id, None)
        return removed

    def _emit_block_removed_events(self, block_hashes: list[Any]) -> None:
        if not self.enable_kv_cache_events:
            return
        # Removing one physical owner does not end a hash/group's residency.
        # The native index includes both primary keys and partial-block aliases.
        unowned = [key for key in block_hashes
                   if self.cached_block_hash_to_block.get_one_block(key) is None]
        self._native_block_pool._emit_block_removed_events(self, unowned)

    def _remove_cached_block(self, key: Any, block_id: int) -> Any:
        # Elastic eviction calls this after removing its primary ownership marker.
        # Evict every native alias before the physical slot can be reused.
        block = self.blocks[block_id]
        removed = self._remove_cached_block_hashes(block)
        if self.enable_kv_cache_events:
            self._emit_block_removed_events(removed)
        return block if removed else None

    def take_events(self) -> list[Any]:
        return self._native_block_pool.take_events(self)

    def unpin_blocks(self, *args: Any, **kwargs: Any) -> None:
        # Only HiSparse (rejected at startup) unpins blocks in vLLM 0.30.
        raise NotImplementedError("kvcached does not support unpinned KV blocks")

    def touch(self, blocks: Sequence[Any]) -> None:
        for block in blocks:
            if block.is_null:
                continue
            block.ref_cnt += 1
            if self.enable_prefix_cache:
                self._remove_evictable(block.block_id)

    def deprioritize_blocks(self, blocks: Iterable[Any]) -> None:
        """Give free, superseded checkpoints FIFO priority over ordinary cached blocks."""
        for block in blocks:
            bid = block.block_id
            if block.ref_cnt == 0 and self._evictable_blocks.get(bid) is block:
                self._early_evictions[bid] = None
                self._early_evictions.move_to_end(bid)

    def _owned_blocks(self, blocks: Iterable[Any], evict_first: bool) -> Iterable[Any]:
        foreign: dict[Any, list[Any]] = {}
        for block in blocks:
            if block.is_null:
                continue
            if block.pool is None or block.pool is self._weak_self:
                yield block
            else:
                owner = block.pool()
                if owner is not None:
                    foreign.setdefault(owner, []).append(block)
        for owner, deferred in foreign.items():
            owner.free_blocks(deferred, evict_first=evict_first)

    def free_blocks(self, ordered_blocks: Iterable[Any], prepend: bool = False, *,
                    evict_first: bool = False) -> None:
        if hasattr(self, "_weak_self"):
            evict_first = evict_first or prepend  # second positional argument in vLLM 0.34
            ordered_blocks = self._owned_blocks(ordered_blocks, evict_first)
        if self.enable_prefix_cache:
            # Retains the existing LRU/page-aware policy, including cache caps.
            return super().free_blocks(ordered_blocks, prepend=prepend, evict_first=evict_first)  # type: ignore[misc]

        # A retained copy endpoint must stay mapped until its last reference,
        # even when prefix caching is disabled. The older path frees immediately.
        block_ids = []
        for block in ordered_blocks:
            if block.is_null:
                continue
            assert block.ref_cnt > 0, "Cannot release an unreferenced KV block"
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                block.reset_hash()
                block_ids.append(block.block_id)
        if block_ids:
            self._free_block_ids(block_ids)

    def reset_prefix_cache(self) -> bool:
        if self.enable_prefix_cache:
            # Physical availability is not a count of logical free slots: use live
            # references, including pending worker copies, to decide whether reset is safe.
            if any(block.ref_cnt > 0 for block in self.blocks if not block.is_null):
                return False
            self._evict_blocks_from_pool(len(self._evictable_blocks))
            if hasattr(self.cached_block_hash_to_block, "clear"):
                self.cached_block_hash_to_block.clear()
            else:
                self.cached_block_hash_to_block = type(self.cached_block_hash_to_block)()
            self._unmaterialized_block_ids.clear()
            self.cached_block_hashes_by_block.clear()
            self._block_id_to_key.clear()
            self._cached_blocks.clear()
            for block in self.blocks:
                block.reset_hash()
        if self.enable_kv_cache_events:
            from vllm.distributed.kv_events import AllBlocksCleared

            self.kv_event_queue.append(AllBlocksCleared())
        return True
