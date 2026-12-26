# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native SGLang page allocation over an elastic page supply.

SGLang keeps its paged allocator, kernels and free list; kvcached decides
which page IDs enter that list. Manager block IDs are SGLang page IDs. The
free list lives on the GPU: new IDs are copied to it without a host sync,
and only frees read IDs back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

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

if TYPE_CHECKING:
    from kvcached.integration.sglang.scheduler.pipeline_capacity import PipelineCapacity

logger = get_kvcached_logger()


def native_backing_eligible(size: int, kvcache: Any, attention_pool_classes: Tuple[type, ...],
                            hybrid_linear_cls: Optional[type], pipeline: bool = False,
                            pipeline_blocker: Optional[str] = None) -> bool:
    """Whether a paged allocator for ``kvcache`` can use native allocation.

    Covers an elastic MHA or MLA pool, standalone or as the attention side
    of a hybrid linear-attention pool, on one GPU or under TP. A pipeline
    takes MHA and MLA pools when it can take the capacity global rank 0
    decides (``pipeline_blocker`` names why one cannot); that capacity
    counts KV pages only, not Mamba state slots, so a hybrid pool in a
    pipeline keeps the elastic allocator. A pool with zero attention layers
    has no kvcached allocator. SWA sub-pools carry an allocation label, DSA,
    DSV4 and QSA build their own pool classes, and HiSparse and DCP widen
    the logical size past the pool's rows; all of them keep the elastic
    allocator.
    """
    if pipeline_blocker is not None:
        return False
    attention_pool = kvcache
    if hybrid_linear_cls is not None and type(kvcache) is hybrid_linear_cls:
        if pipeline:
            return False
        attention_pool = getattr(kvcache, "full_kv_pool", None)
    return (type(attention_pool) in attention_pool_classes
            and getattr(attention_pool, "allocation_label", None) is None
            and getattr(attention_pool, "use_dsa", False) is False
            and getattr(kvcache, "kvcached_allocator", None) is not None
            and getattr(kvcache, "size", None) == size
            and getattr(attention_pool, "size", None) == size)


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

    A pipeline uses ``PipelineNativeAllocatorMixin`` below.
    """

    # Members supplied by SGLang's PagedTokenToKVPoolAllocator.
    page_size: int
    device: Any
    use_triton_kernels: bool
    debug_mode: bool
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
        # 1.0.1 defaults subclasses to the separate write path. We supply
        # pages before delegating both the slot and the table write to SGLang.
        if "supports_fused_decode_write" in vars(self):
            self.supports_fused_decode_write = self.use_triton_kernels and not self.debug_mode
        logger.info("Native SGLang page allocation over elastic supply: size=%d, page_size=%d",
                    size, page_size)

    def _native_free_pages(self) -> int:
        """Pages on the native free list."""
        return int(super().available_size()) // self.page_size  # type: ignore[misc]

    def available_size(self) -> int:
        supply = _sglang_budget_available(self.kvcached_allocator)
        return (self._native_free_pages() + supply) * self.page_size

    def _ensure_native_pages(self, count: int, supplied: Optional[List[int]] = None) -> bool:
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
        if supplied is not None:
            supplied.extend(ids)
        self._put_native_pages(ids)
        return True

    def _put_native_pages(self, ids: List[int]) -> None:
        """Put pages taken from kvcached on the native free list."""
        super()._release_page_ids(_page_ids_tensor(ids, self.device))  # type: ignore[misc]

    def _give_back(self, ids: List[int]) -> None:
        """Return pages SGLang no longer holds to kvcached and its budget."""
        if ids:
            self.kvcached_allocator.free(ids)
            _sglang_budget_move(self.kvcached_allocator, len(ids))

    def _return_native_pages(self) -> None:
        """Move every page on the native free list back to kvcached.

        Reads the list on the host, so it runs only on a miss.
        """
        ids = self.free_pages.tolist()
        self.free_pages = self.free_pages.new_empty(0)
        self._give_back(ids)

    def _open_window_rollback(self) -> Optional[List[int]]:
        """Snapshot the native free list once per allocator and prefill batch."""
        supplies = getattr(_SGLANG_BATCH_ALLOCATION, "native_supplies", None)
        if supplies is None:
            return None
        if self in supplies:
            return supplies[self]

        start = self.free_pages
        supplied: List[int] = []
        supplies[self] = supplied

        def rollback() -> None:
            # A peer may miss after native kernels consumed both pre-existing
            # and newly supplied pages. Return both sets exactly once.
            self.free_pages = start
            self._return_native_pages()
            self._give_back(supplied)

        _sglang_journal_undo(rollback)
        return supplied

    def _ensure_or_miss(self, count: int) -> bool:
        """Like ``_ensure_native_pages``, reporting a shortfall as a capacity miss.

        The miss raises inside the batch allocation window; outside it the
        caller returns None, the native allocator contract.
        """
        if self._ensure_native_pages(count, self._open_window_rollback()):
            return True
        _sglang_capacity_miss(self, count, "pages", self.kvcached_allocator)
        return False

    def alloc(self, need_size: int) -> Any:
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
        if not self._ensure_or_miss(num_new_pages):
            return None
        return super().alloc_extend(  # type: ignore[misc]
            prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu, last_loc,
            extend_num_tokens, num_new_pages=num_new_pages)

    def alloc_decode(self, seq_lens: Any, seq_lens_cpu: Any, last_loc: Any,
                     req_to_token_write: Any = None) -> Any:
        from sglang.srt.mem_cache.utils import get_num_new_pages

        count = int(get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size, decode=True))
        if not self._ensure_or_miss(count):
            return None
        if req_to_token_write is not None:
            return super().alloc_decode(  # type: ignore[misc]
                seq_lens, seq_lens_cpu, last_loc, req_to_token_write=req_to_token_write)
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
        self._give_back([page for ids in page_ids for page in ids.tolist()])

    def clear(self) -> None:
        super().clear()  # type: ignore[misc]
        # Native clear() fills the list; start it empty and supply on demand.
        self.free_pages = self.free_pages.new_empty(0)
        if self.kvcached_allocator is not None:
            self.kvcached_allocator.clear()


class PipelineNativeAllocatorMixin(NativeBackedPagedAllocatorMixin):
    """The native allocator of a pipeline stage.

    Global rank 0 decides the capacity ``K`` every rank reports
    (``scheduler/pipeline_capacity.py``). Until ``activate`` installs it,
    this allocator behaves like the TP one.
    After that it reports ``K - used`` and keeps freed pages on the native
    list, so ``K`` stays backed and SGLang's own decode gate decides alike
    on every rank, with no group verdict.
    """

    _kvcached_capacity: Optional["PipelineCapacity"] = None
    # Pages taken from kvcached: in use by SGLang or on the native list.
    held_pages: int = 0

    def used_pages(self) -> int:
        """Pages SGLang holds: the same on every rank at the same round."""
        return self.held_pages - self._native_free_pages()

    def available_size(self) -> int:
        capacity = self._kvcached_capacity
        if capacity is None:
            return super().available_size()
        return max(0, capacity.k - self.used_pages()) * self.page_size

    def add_native_pages(self, ids: List[int]) -> None:
        """Put pages a grow took from kvcached on the native free list."""
        if ids:
            self._put_native_pages(ids)

    def _put_native_pages(self, ids: List[int]) -> None:
        self.held_pages += len(ids)
        super()._put_native_pages(ids)

    def _give_back(self, ids: List[int]) -> None:
        self.held_pages -= len(ids)
        super()._give_back(ids)

    def trim_native_pages(self, keep: int) -> int:
        """Return free-list pages to kvcached until at most ``keep`` are held."""
        excess = min(self.held_pages - keep, self._native_free_pages())
        if excess <= 0:
            return 0
        ids = self.free_pages[-excess:].tolist()
        self.free_pages = self.free_pages[:-excess]
        self.held_pages -= excess
        self.kvcached_allocator.free(ids)
        return excess

    def check_decode_capacity(self, *, num_tokens: int, tree_cache: Any,
                              requests: Any = None, spec_algorithm: Any = None) -> bool:
        if self._kvcached_capacity is None:
            return super().check_decode_capacity(
                num_tokens=num_tokens, tree_cache=tree_cache,
                requests=requests, spec_algorithm=spec_algorithm)
        # SGLang's own gate: K - used is the same on every rank, and backed.
        return super(NativeBackedPagedAllocatorMixin, self).check_decode_capacity(  # type: ignore[misc,no-any-return]
            num_tokens=num_tokens, tree_cache=tree_cache,
            requests=requests, spec_algorithm=spec_algorithm)

    def _release_page_ids(self, *page_ids: Any) -> None:
        if self._kvcached_capacity is None:
            super()._release_page_ids(*page_ids)
            return
        # Freed pages stay on the native list, so K stays backed.
        super(NativeBackedPagedAllocatorMixin, self)._release_page_ids(*page_ids)  # type: ignore[misc]

    def clear(self) -> None:
        capacity = self._kvcached_capacity
        if capacity is None:
            super().clear()
            self.held_pages = 0
            return
        # A grow on the listener thread must not see the pool half cleared.
        with capacity.lock:
            super().clear()
            self.held_pages = 0
            capacity.after_clear()


def build_native_paged_allocator_cls(native_cls: type, fallback_cls: Callable[[], type],
                                     eligible: Callable[[int, Any], bool],
                                     mixin: type = NativeBackedPagedAllocatorMixin) -> type:
    """Compose ``mixin`` over SGLang's own paged allocator class."""
    return type(
        "KVCachedNativePagedTokenToKVPoolAllocator",
        (mixin, native_cls),
        {
            "__module__": __name__,
            "_fallback_cls": staticmethod(fallback_cls),
            "_eligible": staticmethod(eligible),
        },
    )
