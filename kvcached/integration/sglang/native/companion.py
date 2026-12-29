# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Companion storage bound to a kvcached manager's block IDs.

QSA's compressed index and DSA's index-K cache are addressed by the IDs of
the manager they are bound to (``KVCacheManager.bind_block_backing``).
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable
from typing import Any

from kvcached.integration.sglang.dsv4_backing import SWABacking, plan_reserve_recovery


class LeaseCompanion:
    """Storage addressed by a manager's block IDs, backed through ``SWABacking`` leases.

    Implements ``BlockBacking`` for the manager it is bound to and the
    scheduler-side ``CompanionHooks``. A block ID maps to ``tiles_per_page``
    lease pages (``_pages``); newly mapped physical pages are zeroed before
    the ID is published (``_zero``). On a miss the companion trims idle
    reserves of both managers and retries once, and it remembers the failed
    placement so the posted demand covers both stores.
    """

    full_manager: Any
    leases: SWABacking
    pages_per_layer: int

    def _init_companion(self, full_manager: Any) -> None:
        self.full_manager = weakref.proxy(full_manager)
        self.failed_prefill: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
        self.failed_decode: tuple[int, ...] = ()
        self._decode_attempt: tuple[int, ...] | None = None
        self.forward_stream: Any = None
        self.posted_bytes = 0

    @property
    def tiles_per_page(self) -> int:
        return 1

    @property
    def device(self) -> Any:
        raise NotImplementedError

    def _pages(self, ids: Iterable[int]) -> set[int]:
        raise NotImplementedError

    def _zero(self, pages: set[int]) -> None:
        raise NotImplementedError

    def shrink_geometry(self) -> tuple[dict[int, int], int, int]:
        """``CompanionHooks.shrink_geometry`` for one lease page per page ID."""
        if self.tiles_per_page != 1:
            raise NotImplementedError("a companion with several lease pages per ID reports its own geometry")
        leases = self.leases
        native, physical = leases.native_page_bytes, leases.physical_page_bytes
        # Lease pages are page IDs here, so the lease counts are the owners.
        # An ID straddles two physical pages unless they divide evenly.
        widest = 1 if physical % native == 0 else 2
        return dict(leases.refs), widest, -(-physical // native)

    @property
    def manager(self):
        return self.leases.manager

    def acquire(self, ids: Iterable[int], *, placement: list[int] | None = None) -> bool:
        from kvcached.integration.sglang.patches import _SGLANG_BATCH_ALLOCATION, _SGLANG_DEMAND

        ids = tuple(ids)
        pages = self._pages(ids)
        reqs = getattr(_SGLANG_BATCH_ALLOCATION, "requests", ())
        missing = self.leases.missing_physical_pages(pages) if pages else set()
        if missing:
            self.leases.manager.invalidate_physical_capacity()
        if pages and not self.leases.acquire(pages):
            if not self._recover(missing, []) or not self.leases.acquire(pages):
                if getattr(_SGLANG_DEMAND, "open", False):
                    attempt = tuple(placement) if placement is not None else ids
                    if reqs:
                        self.failed_prefill = (tuple(map(id, reqs)), attempt)
                    elif self._decode_attempt is not None:
                        self._decode_attempt = attempt
                return False
        if reqs:
            self.failed_prefill = ((), ())
        elif self._decode_attempt is not None:
            self._decode_attempt = ()
        self._zero(missing)
        return True

    def _page_bundle_bytes(self) -> int:
        # One index page ID maps a physical page in every layer of the index
        # manager: DSA allocates index-K per layer, QSA packs its layers.
        return self.leases.manager._memory_limit_page_bundle_bytes()

    def idle_bytes(self) -> int:
        return self.leases.manager.page_allocator.get_num_reserved_pages() * self._page_bundle_bytes()

    def reserve_decode(self, count: int, *, packed: bool) -> bool:
        return self.record_decode(lambda: self.full_manager.try_to_reserve(count, packed=packed))

    def record_decode(self, supply: Callable[[], bool]) -> bool:
        """Run a decode page supply; on a miss, keep its placement for ``post_demand``."""
        # Only remember a final rejected reservation. A retry inside alloc()
        # can recover, and the scheduler can try smaller batches after a miss.
        self._decode_attempt = ()
        try:
            ok = supply()
            if not ok and not self.failed_decode:
                self.failed_decode = self._decode_attempt or ()
            return ok
        finally:
            self._decode_attempt = None

    def fence_unpublished_writes(self) -> None:
        import torch

        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            stream.synchronize()
            if self.forward_stream is not None and self.forward_stream != stream:
                self.forward_stream.synchronize()

    def _plan(self, missing: set[int], full_ids: list[int] | None, count: int = 0):
        full = self.full_manager
        index = self.leases.manager
        full_quote = full.exact_recovery_quote(full_ids or [])
        if full_ids is None and full_quote is not None:
            # Ordinary full allocation consumes arbitrary full reserves first.
            wanted = full.demand_pages(count, include_reserves=False)
            idle = full_quote[1]
            full_quote = (max(0, wanted - len(idle)) * full._memory_limit_page_bundle_bytes(), idle[wanted:], 0)
        return plan_reserve_recovery(((full, full_quote), (index, index.exact_recovery_quote(sorted(missing)))),
                                     index.page_allocator.get_avail_physical_bytes())

    def _recover(self, missing: set[int], full_ids: list[int] | None, count: int = 0) -> bool:
        if not (self.idle_bytes() or self.full_manager.page_allocator.get_num_reserved_pages()):
            return False
        plan = self._plan(missing, full_ids, count)
        if not plan:
            return False
        for manager, idle in plan:
            manager.trim_selected_reserves(idle)
        self.full_manager.invalidate_physical_capacity()
        self.leases.manager.invalidate_physical_capacity()
        return True

    def recover_full(self, count: int, ids: list[int] | None) -> bool:
        missing = self.leases.missing_physical_pages(self._pages(ids)) if ids else set()
        return self._recover(missing, ids, count)

    def can_acquire(self, ids: Iterable[int]) -> bool:
        full_ids = list(ids)
        missing = self.leases.missing_physical_pages(self._pages(full_ids))
        return self._plan(missing, full_ids) is not None

    def release(self, ids: Iterable[int]) -> None:
        self.leases.release(self._pages(ids))

    def clear(self) -> None:
        self.leases.release(set(self.leases.live))
        self.leases.manager.trim()
        self.failed_prefill = ((), ())
        self.failed_decode = ()

    def available_size(self) -> int:
        idle = self.full_manager.page_allocator.get_num_reserved_pages()
        # The leases count one layer's bytes.
        reclaimable = (idle * self.full_manager._memory_limit_page_bundle_bytes()
                       * self.leases.physical_page_bytes // self._page_bundle_bytes())
        return min(self.pages_per_layer - 1 - len(self.leases.live) // self.tiles_per_page,
                   self.leases.available_pages(reclaimable) // self.tiles_per_page)

    def _placement_quote(self, ids: tuple[int, ...], full_idle: int, index_idle: int, fresh_full: bool):
        full = self.full_manager
        index = self.leases.manager
        missing = self.leases.missing_physical_pages(self._pages(ids))
        full_quote = full.exact_recovery_quote(list(ids))
        index_quote = index.exact_recovery_quote(sorted(missing))
        full_cost = None
        maps = 0
        if full_quote is not None:
            maps = full_quote[0]
            full_cost = maps - min(full_idle, len(full_quote[1])) * full._memory_limit_page_bundle_bytes()
        bundle = self._page_bundle_bytes()
        index_cost = (len(missing) - index_idle) * bundle
        if index_quote is not None:
            maps += index_quote[0]
            index_cost = index_quote[0] - len(index_quote[1]) * bundle
        else:
            maps += len(missing) * bundle
        deficit = max(0, -index.page_allocator.get_avail_physical_bytes()) if maps or fresh_full else 0
        return full_cost, index_cost, deficit

    def _demand_bytes(self, need: int, ids: tuple[int, ...] = ()) -> int:
        full = self.full_manager
        fresh = max(0, need - len(full.reserved_blocks))
        tiles = self.leases.physical_demand(fresh * self.tiles_per_page)
        full_pages = full.demand_pages(need, include_reserves=False)
        idle = max(0, full.page_allocator.get_num_reserved_pages() - getattr(full, "_priority_reserve_debt", 0))
        index_idle = self.leases.manager.page_allocator.get_num_reserved_pages()
        full_cost = (full_pages - idle) * full._memory_limit_page_bundle_bytes()
        index_cost = (tiles - index_idle) * self._page_bundle_bytes()
        deficit = 0
        if ids:
            exact_full, exact_index, deficit = self._placement_quote(ids, idle, index_idle, full_pages > idle)
            # Decode can take a rolled-back full ID without mapping all its
            # index tiles. Price those tiles even if full placement has changed.
            if exact_full is not None:
                full_cost = max(full_cost, exact_full)
            index_cost = max(index_cost, exact_index)
        return max(0, full_cost + index_cost + deficit)

    def post_demand(self, need: int, *, allocated: int = 0, failed=None, prefill_need: int = 0) -> None:
        from kvcached.vmm_ops import set_kv_demand

        full = self.full_manager
        total = self._demand_bytes(need)
        if failed is not None:
            owners, placement = self.failed_prefill
            ids = placement if owners == tuple(map(id, failed.requests)) else ()
            # The adder's forecast includes the inputs it selected, even if
            # those inputs subsequently failed to acquire their index tiles.
            blocks = max(prefill_need, allocated + failed.requested)
            total = max(total, self._demand_bytes(blocks, ids))
        if self.failed_decode:
            # Decode is a fallback after a rolled-back prefill. Either can be
            # retried next, so publish the larger of their physical shortfalls.
            total = max(total, self._demand_bytes(allocated + len(self.failed_decode), self.failed_decode))
        self.failed_prefill = ((), ())
        self.failed_decode = ()
        if total != self.posted_bytes:
            set_kv_demand(total, full.group_id)
            self.posted_bytes = total
