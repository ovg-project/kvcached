# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Physical backing for the native paged allocation boundaries in SGLang 0.5.20."""

from contextlib import AbstractContextManager

import torch
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.utils import get_num_new_pages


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

    def __init__(self, *args, backing, **kwargs):
        self.backing = backing
        self._failed = False
        self._prepared = None
        self._decode_pages = set()
        super().__init__(*args, **kwargs)

    def _require_healthy(self):
        if self._failed:
            raise RuntimeError("DSA page ownership is uncertain after an allocation error")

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
            return None
        pages = set(self.free_pages[:count].tolist())
        if len(pages) != count or not (pages - self._decode_pages).isdisjoint(self.backing.live):
            raise RuntimeError("DSA native free list contains an already owned page")
        if self._decode_pages and not pages <= self._decode_pages:
            raise RuntimeError("Native decode placement differs from its DSA reservation")
        try:
            if not self.backing.acquire(pages):
                return None
            result = allocate(*args)
            if result is None:
                self.backing.release(pages)
            else:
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

    def check_decode_capacity(self, *, num_tokens, **kwargs):
        self._require_healthy()
        self._kvcached_release_decode_reservation()
        if not super().check_decode_capacity(num_tokens=num_tokens, **kwargs):
            return False
        count = (num_tokens + self.page_size - 1) // self.page_size
        if not count:
            return True
        self.merge_and_sort_free()
        pages = set(self.free_pages[:count].tolist())
        if len(pages) != count or not self.backing.acquire(pages):
            return False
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
