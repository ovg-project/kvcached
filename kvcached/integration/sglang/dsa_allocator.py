# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Physical backing for the native paged allocation boundaries in SGLang 0.5.20."""

from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar

import torch
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.utils import get_num_new_pages

from kvcached.integration.sglang.dsv4_backing import _largest_fitting_prefix


class _PreparedPages(AbstractContextManager):
    def __init__(self, allocator):
        self.allocator = allocator
        self.pages = set()

    def __enter__(self):
        self.allocator._require_healthy()
        if self.allocator._prepared is not None:
            raise RuntimeError("A native DSA prefill is already being prepared")
        self.allocator._prepared = self
        return self

    def __exit__(self, *exc):
        self.allocator._prepared = None

    def rollback(self):
        if self.pages:
            ids = torch.tensor(sorted(self.pages), dtype=torch.int64, device=self.allocator.device)
            # These IDs never reached the scheduler. Return immediately even
            # when a native free group is collecting earlier requests.
            self.allocator._release_page_ids(ids)
            self.pages.clear()
        # A peer that hit its quota consumed no logical IDs. A successful
        # peer returned them through native free, which can stage or prepend
        # them. Canonicalize placement on every rejected rank before retry.
        self.allocator._kvcached_release_decode_reservation()
        if self.allocator.staged_pages:
            self.allocator.merge_and_sort_free()
        else:
            self.allocator.free_pages = self.allocator.free_pages.sort().values


class DSAPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Keep native page placement, prefix ownership, and deferred free groups."""

    _kvcached_native_dsa = True

    def __init__(self, *args, backing, **kwargs):
        self.backing = backing
        self._failed = False
        self._prepared = None
        self._decode_pages = set()
        self._missed_prefix = ()
        self._token_budget = ContextVar("dsa_token_budget", default=None)
        super().__init__(*args, **kwargs)

    @property
    def _kvcached_dsa_mla_backing(self):
        return self.backing

    def _require_healthy(self):
        if self._failed:
            raise RuntimeError("DSA page ownership is uncertain after an allocation error")

    def _local_capacity(self):
        self._require_healthy()
        self.backing.manager.apply_resize_target()
        native = super().available_size()
        capacity = min(native, (self.backing.available_pages() + len(self._decode_pages)) * self.page_size)
        if not self._missed_prefix or not capacity:
            return capacity
        # Idle bytes in a partly backed page do not fund a different native
        # ID. Only inspect placement after a real miss, until it can grow.
        limit = min(len(self._missed_prefix), capacity // self.page_size)
        prefix = tuple(self.get_all_free_pages()[:limit].tolist())
        if prefix == self._missed_prefix[:limit] and len(prefix) == limit:
            if not self.backing.can_acquire(set(prefix)):
                return self.page_size * _largest_fitting_prefix(
                    limit - 1, lambda n: self.backing.can_acquire(set(prefix[:n])))
            if limit < len(self._missed_prefix):
                return capacity
        self._missed_prefix = ()
        return capacity

    def available_size(self):
        budget = self._token_budget.get()
        if budget is None:
            return self._local_capacity()
        return max(0, min(budget, super().available_size()))

    def _kvcached_budget_counts(self):
        return (self._local_capacity(),)

    def _kvcached_invalidate_token_capacity(self):
        self.backing.manager.invalidate_physical_capacity()

    @contextmanager
    def _kvcached_budget_context(self, counts):
        token = self._token_budget.set(counts[0])
        try:
            yield
        finally:
            self._token_budget.reset(token)

    def _kvcached_update_budget(self, counts):
        if self._token_budget.get() is not None:
            self._token_budget.set(counts[0])

    def _move_budget(self, pages):
        budget = self._token_budget.get()
        if budget is not None:
            self._token_budget.set(budget + pages * self.page_size)

    def _capacity_miss(self, count):
        from kvcached.integration.sglang.patches import _sglang_capacity_miss

        return _sglang_capacity_miss(self, count, "native DSA pages", self)

    def _kvcached_backing_demand(self, native_pages):
        physical = self.backing.physical_demand(native_pages)
        if self._missed_prefix and native_pages:
            prefix = self._missed_prefix[:native_pages]
            if tuple(self.get_all_free_pages()[:len(prefix)].tolist()) == prefix:
                physical = max(physical, len(self.backing.missing_physical_pages(set(prefix))))
        return [(self.backing.manager, physical)]

    def _allocate(self, count, sort_threshold, allocate, *args, decode=False):
        self._require_healthy()
        if not decode:
            self._kvcached_release_decode_reservation()
        if count == 0:
            result = allocate(*args)
            self._kvcached_release_decode_reservation()
            return result
        # Mirror the native sort trigger before peeking. The subsequent
        # native call consumes the same prefix; only this scheduler owns it.
        if sort_threshold > len(self.free_pages):
            self.merge_and_sort_free()
        if count > len(self.free_pages):
            return self._capacity_miss(count)
        prefix = tuple(self.free_pages[:count].tolist())
        pages = set(prefix)
        if len(pages) != count or not (pages - self._decode_pages).isdisjoint(self.backing.live):
            raise RuntimeError("DSA native free list contains an already owned page")
        if self._decode_pages and not pages <= self._decode_pages:
            raise RuntimeError("Native decode placement differs from its DSA reservation")
        try:
            acquired = self.backing.acquire(pages)
        except Exception:
            self._failed = True
            raise
        if not acquired:
            self._missed_prefix = prefix
            return self._capacity_miss(count)
        try:
            result = allocate(*args)
            if result is None:
                self.backing.release(pages)
            else:
                self._move_budget(-count)
                self._decode_pages.difference_update(pages)
                if self._prepared is not None:
                    self._prepared.pages.update(pages)
            self._kvcached_release_decode_reservation()
            return result
        except Exception:
            # After a driver or native allocator failure the caller cannot
            # assume either side completed. Keep leases until engine teardown.
            self._failed = True
            raise

    def alloc(self, need_size):
        count = need_size // self.page_size
        return self._allocate(count, count, super().alloc, need_size)

    def alloc_extend(self, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu,
                     last_loc, extend_num_tokens, num_new_pages=None):
        count = get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size,
                                  prefix_lens=prefix_lens_cpu)
        if num_new_pages is not None and num_new_pages != count:
            raise ValueError("Native page count differs from the DSA extend lengths")
        threshold = extend_num_tokens // self.page_size + len(prefix_lens) + 1
        return self._allocate(count, threshold, super().alloc_extend, prefix_lens,
                              prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc,
                              extend_num_tokens, count)

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
        count = get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size, decode=True)
        return self._allocate(count, len(seq_lens), super().alloc_decode,
                              seq_lens, seq_lens_cpu, last_loc, decode=True)

    def check_decode_capacity(self, *, num_tokens, tree_cache, **kwargs):
        from kvcached.integration.sglang.scheduler.rank_coordination import active

        previous = None
        while True:
            if self._reserve_decode(num_tokens, tree_cache, kwargs):
                return True
            remaining = self._kvcached_decode_eviction_tokens
            if active() is not None or not remaining or (previous is not None and remaining >= previous):
                return False
            # Re-enter native eviction with the exact placement shortfall.
            # Stop if it cannot free any more unlocked prefixes.
            previous = remaining

    def _reserve_decode(self, num_tokens, tree_cache, kwargs):
        from kvcached.integration.sglang.patches import _sglang_priority_decode_miss

        self._kvcached_decode_eviction_tokens = 0
        self._kvcached_decode_budget_miss = False
        self._require_healthy()
        self._kvcached_release_decode_reservation()
        if _sglang_priority_decode_miss(self.backing.manager, kwargs.get("requests")):
            return False
        if not super().check_decode_capacity(num_tokens=num_tokens, tree_cache=tree_cache, **kwargs):
            self._kvcached_decode_budget_miss = True
            if tree_cache is not None:
                self._kvcached_decode_eviction_tokens = tree_cache.evictable_size()
            return False
        count = (num_tokens + self.page_size - 1) // self.page_size
        if not count:
            return True
        self.merge_and_sort_free()
        prefix = tuple(self.free_pages[:count].tolist())
        pages = set(prefix)
        if len(pages) != count:
            return False
        try:
            if not self.backing.acquire(pages):
                self._missed_prefix = prefix
                if tree_cache is not None:
                    self._kvcached_decode_eviction_tokens = tree_cache.evictable_size()
                return False
        except Exception:
            self._failed = True
            raise
        self._decode_pages = pages
        return True

    def _kvcached_release_decode_reservation(self):
        if self._decode_pages:
            self.backing.release(self._decode_pages)
            self._decode_pages.clear()

    def merge_and_sort_free(self):
        if not self._decode_pages:
            super().merge_and_sort_free()

    def _release_page_ids(self, *page_ids):
        self._require_healthy()
        pages = {p for batch in page_ids for p in batch.tolist()}
        if not pages <= self.backing.live:
            raise RuntimeError("Cannot retire an unowned DSA page")
        try:
            # Native free groups have drained here. Retire outstanding GPU
            # readers before a physical mapping can be removed or recycled.
            torch.cuda.synchronize(self.device)
            if self._decode_pages and not self.need_sort:
                # Native prepends unsorted frees. Retain their backing so a
                # later decode can take any of the newly prepended pages.
                self._decode_pages.update(pages)
            else:
                self.backing.release(pages)
            super()._release_page_ids(*page_ids)
            self._move_budget(len(pages))
            if self._prepared is not None:
                self._prepared.pages.difference_update(pages)
        except Exception:
            self._failed = True
            raise

    def clear(self):
        self._require_healthy()
        if self._prepared is not None:
            raise RuntimeError("Cannot reset a DSA allocator during prefill preparation")
        self._kvcached_release_decode_reservation()
        self._missed_prefix = ()
        if self.backing.live:
            torch.cuda.synchronize(self.device)
            self.backing.release(set(self.backing.live))
        super().clear()

    def resize(self, config):
        if config.max_total_num_tokens > (self.backing.native_pages - 1) * self.page_size:
            raise ValueError("DSA token capacity exceeds the reserved address range")
        super().resize(config)

    def _kvcached_prepare_transaction(self):
        return _PreparedPages(self)
