# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Physical backing for the native SGLang paged allocation boundaries."""

from bisect import bisect_right
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

import torch
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

try:  # SGLang 1.0 moved the page-count helper.
    from sglang.srt.mem_cache.utils import get_num_new_pages
except ImportError:
    from sglang.srt.utils import get_num_new_pages

from kvcached.integration.sglang.dsv4_backing import (
    _largest_fitting_prefix,
    reclaim_for_exact_retry,
    shared_prefix_capacity,
)
from kvcached.kv_cache_manager import _AVAIL_PHYSICAL_PAGES_TTL_S


@dataclass
class _PrefixQuote:
    key: tuple
    expires: float
    exact_tokens: int
    available_tokens: int
    rejected_prefill: tuple | None = None
    no_gain_at: tuple | None = None
    demand_pages: int = 0
    demand: tuple[int, ...] = ()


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
            self.allocator._forget_reordered_miss()


class DSAPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Keep native page placement, prefix ownership, and deferred free groups."""

    _kvcached_native_dsa = True
    free_pages: torch.Tensor
    staged_pages: list[torch.Tensor]
    num_staged_pages: int

    def __init__(self, *args, backing, index_backing=None, **kwargs):
        self.backing = backing
        self._kvcached_dsa_index_backing = index_backing
        self._backings = (backing, index_backing) if index_backing is not None else (backing,)
        self._failed = False
        self._prepared = None
        self._decode_pages = set()
        self._missed_prefix: tuple[int, ...] = ()
        self._decode_demand = 0
        self._prefix_quote: _PrefixQuote | None = None
        self._price_next_claim = False
        self._free_order_changed = False
        self._token_budget = ContextVar("dsa_token_budget", default=None)
        super().__init__(*args, **kwargs)

    @property
    def _kvcached_dsa_mla_backing(self):
        return self.backing

    def _require_healthy(self):
        if self._failed:
            raise RuntimeError("DSA page ownership is uncertain after an allocation error")

    def _acquire(self, pages):
        self._prefix_quote = None
        if self._kvcached_dsa_index_backing is None:
            return self.backing.acquire(pages)
        if self._price_next_claim or self._missed_prefix:
            self._price_next_claim = False
            reclaim_for_exact_retry(self._backings, pages)
        if self._try_pair(pages):
            return True
        # Aggregate slack may belong to different IDs. A real claim can
        # therefore need a sibling trim even without a previous forecast.
        if not reclaim_for_exact_retry(self._backings, pages):
            return False
        return self._try_pair(pages)

    def _try_pair(self, pages):
        added = pages - self.backing.live
        if not self.backing.acquire(pages):
            return False
        index = self._kvcached_dsa_index_backing
        if not index.acquire(pages):
            self.backing.release(added)
            return False
        return True

    def _release(self, pages):
        self._prefix_quote = None
        try:
            for backing in reversed(self._backings):
                backing.release(pages)
        except Exception:
            self._failed = True
            raise

    def _local_capacity(self, demand=0):
        self._require_healthy()
        for backing in self._backings:
            backing.manager.apply_resize_target()
        native = super().available_size()
        physical = tuple(backing.available_pages() for backing in self._backings)
        capacity = min(native, (min(physical) + len(self._decode_pages)) * self.page_size)
        if len(self._backings) > 1:
            limit = native
            if demand:
                limit = min(limit, ((demand + self.page_size - 1) // self.page_size) * self.page_size)
            if not self._missed_prefix and capacity >= limit:
                self._prefix_quote = None
                return capacity
            reserves = tuple(item.manager.page_allocator.get_num_reserved_pages() for item in self._backings)
            if not self._missed_prefix and not any(reserves):
                self._prefix_quote = None
                return capacity
            # Rank admission uses the same snapshot for prefill and decode.
            # Reuse an exact sibling quote while local placement and the
            # sampled budget are unchanged. Peer-only changes age out with
            # the manager's physical-capacity estimate.
            key = (limit, capacity, physical, reserves)
            quote = self._prefix_quote
            if quote is not None and key == quote.key and monotonic() < quote.expires:
                return quote.available_tokens
            census = self.get_all_free_pages()
            largest, recovered = shared_prefix_capacity(
                self._backings, census, limit, capacity, len(self._missed_prefix), self.page_size)
            if recovered:
                self._missed_prefix = ()
            tokens = largest * self.page_size
            # Keep native admission optimistic until placement actually fails.
            # A coordinated miss sorts all ranks' free lists on rollback;
            # suppressing the first attempt here could park a fundable prefix.
            available = tokens if self._missed_prefix else max(capacity, tokens)
            self._price_next_claim = any(reserves)
            self._prefix_quote = _PrefixQuote(key, monotonic() + _AVAIL_PHYSICAL_PAGES_TTL_S, tokens, available)
            return available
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
            return self._local_capacity(self._decode_demand)
        return max(0, min(budget, super().available_size()))

    def _kvcached_budget_counts(self):
        return (self._local_capacity(),)

    def _kvcached_prefill_order(self, admission):
        if len(self._backings) == 1 or self._decode_pages:
            return None
        quote = self._prefix_quote
        if (self._free_order_changed and quote is not None and quote.available_tokens < super().available_size()
                and (monotonic() >= quote.expires
                     or (quote.rejected_prefill != admission and quote.no_gain_at != admission[-1]))):
            return "changed"
        return "ready"

    def _kvcached_stage_prefill_order(self, admission):
        if self._decode_pages:
            raise RuntimeError("Cannot reorder DSA pages with an active decode reservation")
        # Native free can append to the staging list while preparing a batch.
        native = self.free_pages, list(self.staged_pages), self.num_staged_pages
        placement = self._free_order_changed, self._missed_prefix, self._price_next_claim
        previous = self._prefix_quote

        def restore(no_gain=False, after_native=False):
            extra = None
            if after_native:
                # Failed native prefill rolled back its own new claims. Radix
                # eviction is real, so retain any IDs that it returned.
                current = self.get_all_free_pages()
                old = torch.cat((native[0], *native[1]))
                free = torch.zeros(self.num_pages + 1, dtype=torch.bool, device=self.device)
                free[current] = True
                if not free[old].all().item():
                    raise RuntimeError("A rejected DSA prefill retained an originally free page")
                free[old] = False
                extra = current[free[current]].sort().values
            self.free_pages, self.staged_pages, self.num_staged_pages = native
            self._free_order_changed, self._missed_prefix, self._price_next_claim = placement
            self._prefix_quote = previous
            if previous is not None:
                previous.rejected_prefill = admission
                previous.no_gain_at = admission[-1] if no_gain else None
            if extra is not None and extra.numel():
                if self.need_sort:
                    self.staged_pages = [*self.staged_pages, extra]
                    self.num_staged_pages += extra.numel()
                else:
                    self.free_pages = torch.cat((self.free_pages, extra))
                self._free_order_changed = True
                self._prefix_quote = None
            return self._prefix_quote

        try:
            if self.staged_pages:
                self.merge_and_sort_free()
            elif self._free_order_changed:
                self.free_pages = self.free_pages.sort().values
                self._forget_reordered_miss()
            self._price_next_claim = True
        except Exception:
            restore()
            raise
        return restore

    def _kvcached_prefill_funding(self, candidate, tree_cache):
        if candidate is None:
            return 0, None
        rows = candidate["rows"]
        ends = []
        pages = 0
        for row in rows:
            start = row["context"]
            end = start + row["tokens"]
            pages += (end + self.page_size - 1) // self.page_size - (start + self.page_size - 1) // self.page_size
            ends.append(pages)
        if not pages:
            return len(rows), None
        # SGLang 0.5.20 calls evict_from_tree_cache before alloc_extend, with
        # one extra page per row. Only its actual post-eviction claim can tell
        # whether shared physical mappings became reusable.
        limit = pages * self.page_size
        funded, _ = shared_prefix_capacity(self._backings, self.free_pages, limit, limit, 0, self.page_size)
        count = bisect_right(ends, funded)
        if count == len(rows) or tree_cache is None:
            return count, None
        supports_sharing = getattr(tree_cache, "supports_prefix_sharing", None)
        shares_prefixes = supports_sharing() if callable(supports_sharing) else not tree_cache.is_chunk_cache()
        if shares_prefixes and tree_cache.evictable_size() > 0:
            # A peer can require a larger batch to trigger native eviction.
            # Send both limits without truncating the common logical preview.
            eviction_target = 0
            available = self.available_size()
            for i, row in enumerate(rows, 1):
                eviction_target += row["tokens"] + self.page_size
                if eviction_target > available:
                    return count, i
        return count, None

    def _kvcached_keep_prefill_rejection(self, previous, admission, counts):
        quote = self._prefix_quote
        if (previous is not None and quote is not None and counts == admission[-1]
                and previous.key == quote.key and previous.exact_tokens == quote.exact_tokens
                and monotonic() < previous.expires):
            quote.rejected_prefill = admission
            quote.expires = min(quote.expires, previous.expires)

    def _kvcached_invalidate_token_capacity(self):
        self._prefix_quote = None
        for backing in self._backings:
            backing.manager.invalidate_physical_capacity()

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
        missed: set[int] = set()
        quote = self._prefix_quote
        if quote is not None and quote.demand and quote.demand_pages == native_pages and monotonic() < quote.expires:
            return [(item.manager, pages) for item, pages in zip(self._backings, quote.demand)]
        if self._missed_prefix and native_pages:
            prefix = self._missed_prefix[:native_pages]
            if tuple(self.get_all_free_pages()[:len(prefix)].tolist()) == prefix:
                missed = set(prefix)
        elif quote is not None and native_pages * self.page_size > quote.exact_tokens:
            # Admission can park a request before native allocation. The next
            # IDs may require mappings even when other IDs have backed slack.
            missed = set(self.get_all_free_pages()[:native_pages].tolist())
        demand = tuple(max(item.physical_demand(native_pages), len(item.missing_physical_pages(missed)))
                       for item in self._backings)
        if quote is not None:
            quote.demand_pages, quote.demand = native_pages, demand
        return [(item.manager, pages) for item, pages in zip(self._backings, demand)]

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
            acquired = self._acquire(pages)
        except Exception:
            self._failed = True
            raise
        if not acquired:
            self._missed_prefix = prefix
            return self._capacity_miss(count)
        try:
            result = allocate(*args)
            if result is None:
                self._release(pages)
            else:
                self._missed_prefix = ()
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
        if any(_sglang_priority_decode_miss(item.manager, kwargs.get("requests")) for item in self._backings):
            return False
        if not num_tokens:
            return True
        # Native eviction and admission both call available_size(). Quote a
        # sibling trim if this specific batch exceeds the fast local estimate.
        self._decode_demand = num_tokens
        try:
            fits = super().check_decode_capacity(num_tokens=num_tokens, tree_cache=tree_cache, **kwargs)
        finally:
            self._decode_demand = 0
        if not fits:
            self._kvcached_decode_budget_miss = True
            if tree_cache is not None:
                self._kvcached_decode_eviction_tokens = tree_cache.evictable_size()
            return False
        count = (num_tokens + self.page_size - 1) // self.page_size
        self.merge_and_sort_free()
        prefix = tuple(self.free_pages[:count].tolist())
        pages = set(prefix)
        if len(pages) != count:
            return False
        try:
            if not self._acquire(pages):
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
            self._release(self._decode_pages)
            self._decode_pages.clear()

    def _forget_reordered_miss(self):
        self._free_order_changed = False
        self._prefix_quote = None
        if self._missed_prefix and tuple(self.free_pages[:len(self._missed_prefix)].tolist()) != self._missed_prefix:
            self._missed_prefix = ()

    def merge_and_sort_free(self):
        if not self._decode_pages and self.staged_pages:
            super().merge_and_sort_free()
            self._forget_reordered_miss()

    def _release_page_ids(self, *page_ids):
        self._require_healthy()
        pages = {p for batch in page_ids for p in batch.tolist()}
        if not pages <= self.backing.live:
            raise RuntimeError("Cannot retire an unowned DSA page")
        try:
            if self._decode_pages and not self.need_sort:
                # Native prepends unsorted frees. Retain their backing so a
                # later decode can take any of the newly prepended pages.
                self._decode_pages.update(pages)
            else:
                self._release(pages)
            super()._release_page_ids(*page_ids)
            if pages:
                self._free_order_changed = True
            if pages and not self.need_sort:
                self._missed_prefix = ()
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
        self._prefix_quote = None
        self._price_next_claim = False
        self._free_order_changed = False
        if self.backing.live:
            self._release(set(self.backing.live))
        super().clear()

    def resize(self, config):
        if config.max_total_num_tokens > (self.backing.native_pages - 1) * self.page_size:
            raise ValueError("DSA token capacity exceeds the reserved address range")
        super().resize(config)

    def _kvcached_prepare_transaction(self):
        return _PreparedPages(self)
