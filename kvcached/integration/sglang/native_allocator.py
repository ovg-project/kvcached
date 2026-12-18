# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native SGLang page allocation over an elastic page supply.

SGLang keeps its paged allocator, kernels and free list; kvcached decides
which page IDs enter that list. Manager block IDs are SGLang page IDs. The
free list lives on the GPU: new IDs are copied to it without a host sync,
and only frees read IDs back.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional

from kvcached.integration.sglang.patches import (
    _SGLANG_BATCH_ALLOCATION,
    _sglang_budget_available,
    _sglang_budget_move,
    _sglang_capacity_miss,
    _sglang_group_capacity_miss,
    _sglang_journal_undo,
    _sglang_note_unfit,
    _sglang_priority_decode_miss,
)
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()


def native_backing_eligible(size: int, kvcache: Any, standalone_pool_cls: Optional[type],
                            pipeline_stages: int) -> bool:
    """Whether a paged allocator for ``kvcache`` can use native allocation.

    Covers a standalone elastic MHA pool, on one GPU or under TP. SWA
    sub-pools carry an allocation label, hybrid-linear and DSV4 allocators
    receive composite pools, and HiSparse widens the logical size past the
    pool's rows; all of them keep the elastic allocator. So does a pipeline:
    its decode gate stays native, without the group verdict this allocator
    relies on.
    """
    return (standalone_pool_cls is not None
            and type(kvcache) is standalone_pool_cls
            and getattr(kvcache, "allocation_label", None) is None
            and getattr(kvcache, "kvcached_allocator", None) is not None
            and getattr(kvcache, "size", None) == size
            and pipeline_stages == 1)


def _page_ids_tensor(ids: List[int], device: Any) -> Any:
    import torch

    host = torch.tensor(ids, dtype=torch.int64, pin_memory=True)
    return host.to(device, non_blocking=True)


class NativeBackedPagedAllocatorMixin:
    """Supply mapped pages to SGLang's paged allocator.

    Combine before SGLang's ``PagedTokenToKVPoolAllocator``. The native free
    list starts empty. An allocation that needs more pages than it holds
    first moves the missing IDs, mapped, from kvcached into it. Freed pages
    go back to kvcached instead of the native list, so idle pages stay
    visible to page-aware eviction and to reclamation.

    Under TP the ranks must keep the same count on their lists, since
    ``available_size`` includes it. Whenever the ranks agree that a step
    misses, every rank empties its list back into kvcached.
    """

    # Members supplied by SGLang's PagedTokenToKVPoolAllocator.
    page_size: int
    device: Any
    free_pages: Any

    # Resolved by the platform hook: the elastic allocator for pools this
    # slice does not cover, and the eligibility check for a constructor call.
    _fallback_cls: Callable[[], type]
    _eligible: Callable[[int, Any], bool]

    def __new__(cls, size: int, page_size: int, dtype: Any, device: Any,
                kvcache: Any, need_sort: bool) -> Any:
        # need_sort (PD) stages freed pages behind a reuse guard; this slice
        # neither stages nor guards, so PD keeps the elastic allocator.
        if need_sort or not cls._eligible(size, kvcache):
            # Python skips __init__ for an instance of another class.
            return cls._fallback_cls()(size, page_size, dtype, device, kvcache, need_sort)
        return super().__new__(cls)

    def __init__(self, size: int, page_size: int, dtype: Any, device: Any,
                 kvcache: Any, need_sort: bool) -> None:
        # The native constructor calls clear() before the manager is bound.
        self.kvcached_allocator: Any = None
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)  # type: ignore[call-arg]
        self.kvcached_allocator = kvcache.kvcached_allocator
        # The batch window this allocator last took pages in, with its list
        # at the window's start and the IDs it moved in since.
        self._window_journal: Any = None
        self._window_start: Any = None
        self._window_supplied: List[int] = []
        logger.info("Native SGLang page allocation over elastic supply: size=%d, page_size=%d",
                    size, page_size)

    def _native_free_pages(self) -> int:
        """Pages on the native free list."""
        return int(super().available_size()) // self.page_size  # type: ignore[misc]

    def available_size(self) -> int:
        supply = _sglang_budget_available(self.kvcached_allocator)
        return (self._native_free_pages() + supply) * self.page_size

    def _ensure_native_pages(self, count: int) -> bool:
        """Top the native free list up to ``count`` pages; False if kvcached is short."""
        short = count - self._native_free_pages()
        if short <= 0:
            return True
        # Take only the shortfall. The manager fills mapped pages first, so
        # asking for more would map pages nothing uses yet.
        manager = self.kvcached_allocator
        ids = manager.alloc(short)
        if ids is None:
            return False
        _sglang_budget_move(manager, -len(ids))
        if self._window_journal is not None:
            self._window_supplied.extend(ids)
        super()._release_page_ids(_page_ids_tensor(ids, self.device))  # type: ignore[misc]
        return True

    def _return_native_pages(self) -> None:
        """Move every page on the native free list back to kvcached.

        Reads the list on the host, so it runs only on a miss.
        """
        ids = self.free_pages.tolist()
        self.free_pages = self.free_pages.new_empty(0)
        if ids:
            self.kvcached_allocator.free(ids)
            _sglang_budget_move(self.kvcached_allocator, len(ids))

    def _open_window_rollback(self) -> None:
        """Let a batch rollback undo what this allocator takes in the window.

        A TP peer's miss rolls back a batch this rank allocated. The native
        kernels took pages from the list without telling kvcached, so the
        rollback returns the list as it was when the window opened, plus the
        pages moved in since, and leaves the list empty on every rank.
        """
        journal = getattr(_SGLANG_BATCH_ALLOCATION, "journal", None)
        if (not getattr(_SGLANG_BATCH_ALLOCATION, "active", False) or journal is None
                or journal is self._window_journal):
            return
        self._window_journal = journal
        self._window_start = self.free_pages
        self._window_supplied = []
        _sglang_journal_undo(self._rollback_window)

    def _rollback_window(self) -> None:
        start, supplied = self._window_start, self._window_supplied
        self._window_start, self._window_supplied = None, []
        self.free_pages = start
        self._return_native_pages()
        if supplied:
            self.kvcached_allocator.free(supplied)
            _sglang_budget_move(self.kvcached_allocator, len(supplied))

    def _ensure_or_miss(self, count: int) -> bool:
        """Like ``_ensure_native_pages``, reporting a shortfall as a capacity miss.

        The miss raises inside the batch allocation window; outside it the
        caller returns None, the native allocator contract.
        """
        if self._ensure_native_pages(count):
            return True
        _sglang_capacity_miss(self, count, "pages", self.kvcached_allocator)
        return False

    def alloc(self, need_size: int) -> Any:
        self._open_window_rollback()
        if not self._ensure_or_miss(need_size // self.page_size):
            return None
        return super().alloc(need_size)  # type: ignore[misc]

    def alloc_extend(self, prefix_lens: Any, prefix_lens_cpu: Any, seq_lens: Any,
                     seq_lens_cpu: Any, last_loc: Any, extend_num_tokens: int,
                     num_new_pages: Optional[int] = None) -> Any:
        from sglang.srt.mem_cache.utils import get_num_new_pages

        if num_new_pages is None:
            num_new_pages = int(get_num_new_pages(
                seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu))
        self._open_window_rollback()
        if not self._ensure_or_miss(num_new_pages):
            return None
        return super().alloc_extend(  # type: ignore[misc]
            prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc,
            extend_num_tokens, num_new_pages=num_new_pages)

    def alloc_decode(self, seq_lens: Any, seq_lens_cpu: Any, last_loc: Any) -> Any:
        from sglang.srt.mem_cache.utils import get_num_new_pages

        count = int(get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size, decode=True))
        if not self._ensure_or_miss(count):
            return None
        return super().alloc_decode(seq_lens, seq_lens_cpu, last_loc)  # type: ignore[misc]

    def check_decode_capacity(self, *, num_tokens: int, tree_cache: Any,
                              requests: Any = None, spec_algorithm: Any = None) -> bool:
        """Supply the pages the next decode will take.

        A decode miss is fatal once ``prepare_for_decode`` has run, so the
        shortage has to surface here, where the scheduler retracts.
        """
        if _sglang_priority_decode_miss(self.kvcached_allocator, requests):
            return self._agree_decode_fits(local_miss=True)
        # The native gate evicts and compares available_size(), which counts
        # what kvcached can still supply.
        fits = super().check_decode_capacity(  # type: ignore[misc]
            num_tokens=num_tokens, tree_cache=tree_cache,
            requests=requests, spec_algorithm=spec_algorithm)
        need = -(-num_tokens // self.page_size)
        local_miss = not fits or not self._ensure_native_pages(need)
        if local_miss:
            _sglang_note_unfit(need)
        return self._agree_decode_fits(local_miss)

    def _agree_decode_fits(self, local_miss: bool) -> bool:
        if not _sglang_group_capacity_miss(local_miss):
            return True
        # A rank that supplied its pages before a peer missed would otherwise
        # count them in its next available_size(), and the ranks would admit
        # different batches.
        self._return_native_pages()
        return False

    def _release_page_ids(self, *page_ids: Any) -> None:
        # Every native free path (free, free_page_ids, free_segment and
        # free_group_end) ends here. The tolist() is the one host sync.
        released = [page for ids in page_ids for page in ids.tolist()]
        if released:
            self.kvcached_allocator.free(released)
            _sglang_budget_move(self.kvcached_allocator, len(released))

    def clear(self) -> None:
        super().clear()  # type: ignore[misc]
        # Native clear() fills the list; start it empty and supply on demand.
        self.free_pages = self.free_pages.new_empty(0)
        if self.kvcached_allocator is not None:
            self.kvcached_allocator.clear()


def build_native_paged_allocator_cls(native_cls: type, fallback_cls: Callable[[], type],
                                     eligible: Callable[[int, Any], bool]) -> type:
    """Compose the mixin over SGLang's own paged allocator class."""
    return type(
        "KVCachedNativePagedTokenToKVPoolAllocator",
        (NativeBackedPagedAllocatorMixin, native_cls),
        {
            "__module__": __name__,
            "_fallback_cls": staticmethod(fallback_cls),
            "_eligible": staticmethod(eligible),
        },
    )
