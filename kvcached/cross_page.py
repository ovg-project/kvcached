# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Block placement for pools whose blocks do not tile a physical page."""

from bisect import bisect_left
from itertools import islice


def block_pages(block_id: int, block_bytes: int, page_bytes: int) -> range:
    return range(block_id * block_bytes // page_bytes,
                 ((block_id + 1) * block_bytes - 1) // page_bytes + 1)


def _plan_pages(gains, joins, order, budget, need, count_only, reserved):
    from kvcached import _C  # type: ignore[attr-defined]

    return _C.plan_cross_page(gains, joins, order, budget, need, count_only, reserved)


class _PageFrontier:
    """One candidate snapshot, indexed by address and ranked by native order."""

    def __init__(self, pages, gains, joins, native_order=None):
        self.pages, self.gains, self.joins = pages, gains, joins
        positions = {p: i for i, p in enumerate(pages)}
        self.native_order = [positions[p] for p in (pages if native_order is None else native_order)]
        self._counts: list[int] = []
        self._capacity: dict[int, int] = {}

    def placement(self, budget, need, *, count_only=False, reserved=0):
        known = self._counts[budget] if budget < len(self._counts) else self._capacity.get(budget)
        if known is not None and (count_only or (need is not None and known < need)):
            return [], known
        probe = budget
        if count_only and self._counts:
            limit = len(self.pages) - len(self.pages) // 4
            probe = max(budget, min(limit, 2 * (len(self._counts) - 1)))
        indices, score, counts = _plan_pages(self.gains, self.joins, self.native_order, probe,
                                             need or 0, count_only, reserved)
        if counts:
            self._counts = counts
            return [], counts[budget]
        # A successful greedy placement proves feasibility only.
        if count_only or need is None or score < need:
            self._capacity[budget] = score
        return [self.pages[i] for i in indices], score


class CrossPageLayout:
    def __init__(self, block_bytes: int, page_bytes: int, limit: int):
        self.block_bytes = block_bytes
        self.page_bytes = page_bytes
        self.limit = limit
        # InternalPage already owns the slots that fit on one page.
        self.live: set[int] = set()
        self._last_search: tuple[tuple, _PageFrontier] | None = None

    def boundary(self, right: int) -> int | None:
        block, offset = divmod(right * self.page_bytes, self.block_bytes)
        return block if offset and block < self.limit else None

    def pins(self, page: int) -> int:
        return sum(self.boundary(right) in self.live for right in (page, page + 1))

    def resident(self, manager, count=None, *, packed=False):
        excluded = manager._unreusable_page_ids()
        partial = [(page.num_free_blocks(), i, page) for i, page in enumerate(manager.avail_pages.values())
                   if page.page_id not in excluded and page.num_free_blocks()]
        if count is None:
            yield range(sum(n for n, _, _ in partial))
        else:
            partial.sort()
            if packed:
                for n, _, page in partial:
                    yield page.get_free_blocks()
                    count -= n
                    if count <= 0:
                        return
            while not packed and partial and count > 0:
                index = bisect_left(partial, (count, -1))
                n, _, page = partial.pop(index if index < len(partial) else -1)
                yield page.get_free_blocks()
                count -= n
            if count <= 0:
                return
        # Only inspect full pages once the whole slots on partial pages run out.
        held = (manager.avail_pages.keys() | manager.full_pages.keys()) - excluded
        for right in held:
            if right - 1 in held:
                block = self.boundary(right)
                if block is not None and block not in self.live:
                    yield (block,)

    def _parts(self, page, held):
        lo = -(-page * self.page_bytes // self.block_bytes)
        hi = min(self.limit, (page + 1) * self.page_bytes // self.block_bytes)
        yield range(lo, hi)
        for neighbor, right in ((page - 1, page), (page + 1, page + 1)):
            if neighbor in held and (bid := self.boundary(right)) is not None:
                yield (bid,)

    def _single(self, snapshot, held, budget, need):
        """Read only the head on a hit, then a bounded prefix and held neighbors."""
        whole = self.page_bytes // self.block_bytes
        if need is not None:
            first, reserves = snapshot(1)
            if not first:
                return [], 0
            parts = list(self._parts(first[0], held))
            score = sum(map(len, parts))
            if score >= need and (reserves or len(parts[0]) >= min(need, whole)):
                return first, score
            if min(reserves, budget) > 1:
                # Several idle pages may serve the request without a fresh mapping.
                return [], 0

        edges = {n for p in held for n in (p - 1, p + 1)
                 if 0 <= n and n * self.page_bytes < self.limit * self.block_bytes and n not in held}
        limit = 16
        while True:
            pages, _ = snapshot(limit, edges)
            best, gain, best_whole = [], 0, 0
            for page in pages:
                parts = list(self._parts(page, held))
                slots, total = len(parts[0]), sum(map(len, parts))
                if need is not None and slots >= need:
                    return [page], total
                if need is not None and min(total, gain) >= need:
                    better = (slots, total) > (best_whole, gain)
                else:
                    better = (total, slots) > (gain, best_whole)
                if better:
                    best, gain, best_whole = [page], total, slots
            if gain >= whole or len(pages) < limit or (need is not None and gain >= need):
                return best, gain
            limit *= 2

    def _plan(self, manager, budget, need, *, count_only=False, prefer_native=True):
        if budget <= 0:
            return [], 0
        held = (manager.full_pages.keys() | manager.avail_pages.keys()) - manager._unreusable_page_ids()
        snapshot = manager.page_allocator.allocatable_page_snapshot
        if budget == 1 or (need is not None and need <= self.page_bytes // self.block_bytes + 2):
            pages, score = self._single(snapshot, held, budget, need)
            if budget == 1 or (need is not None and score >= need):
                return pages, score

        # With a resident prefix, packing the bytes tightly gives an upper
        # bound on capacity and a lower bound on the pages needed.
        start = len(held)
        if max(held, default=-1) == start - 1:
            base = start * self.page_bytes // self.block_bytes
            end = start + budget
            if need is not None:
                end = min(end, -(-(base + need) * self.block_bytes // self.page_bytes))
            pages, _ = snapshot(end - start)
            upper = max(0, min(self.limit, end * self.page_bytes // self.block_bytes) - base)
            if pages == list(range(start, end)):
                return pages, upper
            # A rotated free list can attain the same bound away from the
            # resident prefix. Count only blocks completed by this snapshot.
            active = held.copy()
            score = 0
            for page in pages:
                score += sum(map(len, self._parts(page, active)))
                active.add(page)
            if score == upper or (need is not None and score >= need):
                return pages, score

        # The reserve prefix and free-list order must describe the same instant.
        # All subsequent searches use this immutable snapshot outside the allocator lock.
        candidates, reserves = snapshot()
        budget = min(budget, len(candidates))
        if not budget:
            return [], 0
        geometry = (frozenset(held), tuple(candidates))
        if self._last_search is None or self._last_search[0] != geometry:
            order = sorted(candidates)
            gains = [sum(map(len, self._parts(p, held))) for p in order]
            joins = [int(i > 0 and p == order[i - 1] + 1 and self.boundary(p) is not None)
                     for i, p in enumerate(order)]
            self._last_search = geometry, _PageFrontier(order, gains, joins, candidates)
        pages, score = self._last_search[1].placement(
            budget, need, count_only=count_only, reserved=min(budget, reserves) if prefer_native else 0)
        if not prefer_native and need is not None and score < need and budget == len(candidates):
            # Demand still counts the useful slots in an exhausted pool.
            return candidates, score
        return pages, score

    def growth_capacity(self, manager, budget):
        return self._plan(manager, budget, None, count_only=True)[1]

    def growth(self, manager, budget, need=None):
        pages, _ = self._plan(manager, budget, need)
        if pages:
            held = (manager.full_pages.keys() | manager.avail_pages.keys()) - manager._unreusable_page_ids()
            for page in pages:
                yield from self._parts(page, held)
                held.add(page)

    def choose(self, manager, count, budget, *, packed=False):
        ids = manager.reserved_blocks[:count]
        if len(ids) == count:
            return ids
        for slots in self.resident(manager, count - len(ids), packed=packed):
            ids.extend(islice(slots, count - len(ids)))
            if len(ids) == count:
                return ids
        for slots in self.growth(manager, budget, count - len(ids)):
            ids.extend(islice(slots, count - len(ids)))
            if len(ids) == count:
                return ids
        return None

    def demand(self, manager, count, reserved_pages):
        remaining = count - len(manager.reserved_blocks)
        if remaining <= 0:
            return 0
        for slots in self.resident(manager):
            remaining -= len(slots)
            if remaining <= 0:
                return 0
        allocator = manager.page_allocator
        pages, _ = self._plan(manager, allocator.get_num_free_pages(), remaining, prefer_native=False)
        held = (manager.full_pages.keys() | manager.avail_pages.keys()) - manager._unreusable_page_ids()
        needed: set[int] = set()
        for page in pages:
            for slots in self._parts(page, held):
                take = min(remaining, len(slots))
                if take:
                    for bid in (slots[0], slots[take - 1]):
                        needed.update(block_pages(bid, self.block_bytes, self.page_bytes))
                    remaining -= take
            held.add(page)
            if remaining <= 0:
                break
        extra = -(-remaining * self.block_bytes // self.page_bytes)
        # Exact claims may trim idle backing at a different virtual ID.
        return max(0, len(needed.intersection(pages)) + extra - reserved_pages)
