# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Incremental page ordering for the elastic prefix cache."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

from kvcached.cross_page import block_pages


class PageEvictionIndex:
    """Keep whole-page candidates ordered by cost, then most recent use.

    Only pages changed by block allocation, release or reuse need an occupancy
    query. The manager remains the authority on physical occupancy, including
    the null block and blocks retained for pending copies.
    """

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.pages: dict[int, OrderedDict[int, int]] = {}
        self.dirty: set[int] = set()
        self.candidates: dict[int, tuple[int, int, int, int]] = {}
        self.heap: list[tuple[int, int, int, int]] = []
        self.clock = 0
        watch_releases = getattr(manager, "_register_page_release_callback", None)
        if watch_releases is not None:
            watch_releases(self._pages_released)

    def pages_for(self, block_id: int) -> range:
        return block_pages(block_id, self.manager.block_mem_size, self.manager.page_size)

    def add(self, block_id: int) -> None:
        self.clock += 1
        for page in self.pages_for(block_id):
            self.pages.setdefault(page, OrderedDict())[block_id] = self.clock
            self.dirty.add(page)

    def remove(self, block_id: int) -> None:
        for page in self.pages_for(block_id):
            blocks = self.pages.get(page)
            if blocks is not None and block_id in blocks:
                del blocks[block_id]
                if not blocks:
                    del self.pages[page]
                self.dirty.add(page)

    def changed(self, block_ids: Iterable[int]) -> None:
        self.dirty.update(p for bid in block_ids for p in self.pages_for(bid))

    def _pages_released(self, page_ids: Iterable[int]) -> None:
        self.dirty.update(page for page in page_ids if page in self.pages)

    def clear(self) -> None:
        self.pages.clear()
        self.dirty.clear()
        self.candidates.clear()
        self.heap.clear()

    def whole_pages(self) -> int:
        """How many pages hold nothing but evictable blocks."""
        self._refresh()
        return len(self.candidates)

    def victims(self, budget: int, max_pages: int | None = None) -> list[int]:
        """Blocks of the cheapest whole pages, at most `budget` blocks and
        `max_pages` pages."""
        self._refresh()
        victims: dict[int, None] = {}
        selected: list[tuple[int, int, int, int]] = []
        selected_pages: set[int] = set()
        while self.heap and (max_pages is None or len(selected) < max_pages):
            entry = self.heap[0]
            cost, _, page, _ = entry
            if self.candidates.get(page) != entry:
                heapq.heappop(self.heap)
                continue
            blocks = self.pages[page]
            remaining = budget - len(victims)
            if cost > remaining:
                break
            heapq.heappop(self.heap)
            # Recheck selected pages before eviction: allocator reservations
            # can also change occupancy outside the block pool's methods.
            if self.manager.get_page_occupancy([page]).get(page, 0) > cost:
                self.candidates.pop(page)
                continue
            victims.update(dict.fromkeys(blocks))
            selected.append(entry)
            selected_pages.add(page)
        # Only neighbors sharing an already selected block can now cost less
        # than the heap minimum. Leave unrelated heap entries untouched.
        if victims and len(victims) < budget and self.manager.page_size % self.manager.block_mem_size:
            neighbors = {p for bid in victims for p in self.pages_for(bid)} - selected_pages
            while neighbors and (max_pages is None or len(selected_pages) < max_pages):
                eligible = []
                for page in neighbors:
                    candidate = self.candidates.get(page)
                    if candidate is None:
                        continue
                    extra = self.pages[page].keys() - victims.keys()
                    if extra and len(extra) <= budget - len(victims):
                        eligible.append((len(extra), candidate, page))
                if not eligible:
                    break
                _, entry, page = min(eligible)
                neighbors.remove(page)
                if self.manager.get_page_occupancy([page]).get(page, 0) > entry[0]:
                    continue
                selected_pages.add(page)
                victims.update(dict.fromkeys(self.pages[page]))
                neighbors.update(p for bid in self.pages[page] for p in self.pages_for(bid)
                                 if p not in selected_pages)
        for entry in selected:
            heapq.heappush(self.heap, entry)
        return list(victims)

    def _refresh(self) -> None:
        dirty, self.dirty = self.dirty, set()
        occupancy = self.manager.get_page_occupancy(
            [page for page in dirty if page in self.pages]) if dirty else {}
        for page in dirty:
            self.candidates.pop(page, None)
            blocks = self.pages.get(page)
            if blocks and len(blocks) >= occupancy.get(page, 0):
                self.clock += 1
                entry = (len(blocks), next(reversed(blocks.values())), page, self.clock)
                self.candidates[page] = entry
                heapq.heappush(self.heap, entry)

        # Lazy deletion keeps updates cheap. Bound stale entries even when
        # touches repeatedly change a page that is never selected for eviction.
        if len(self.heap) > max(64, 2 * len(self.candidates)):
            self.heap = list(self.candidates.values())
            heapq.heapify(self.heap)
