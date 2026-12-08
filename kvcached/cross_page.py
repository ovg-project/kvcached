# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Block placement for pools whose blocks do not tile a physical page."""

from bisect import bisect_left
from collections import Counter
from itertools import islice


def block_pages(block_id: int, block_bytes: int, page_bytes: int) -> range:
    return range(block_id * block_bytes // page_bytes,
                 ((block_id + 1) * block_bytes - 1) // page_bytes + 1)


class CrossPageLayout:
    def __init__(self, block_bytes: int, page_bytes: int, limit: int):
        self.block_bytes = block_bytes
        self.page_bytes = page_bytes
        self.limit = limit
        # InternalPage already owns the slots that fit on one page.
        self.live: set[int] = set()
        self._last_search: tuple | None = None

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

    def _plan(self, manager, budget, need):
        """Choose pages before publishing any IDs. Native idle reserves come first."""
        if budget <= 0:
            return []
        excluded = manager._unreusable_page_ids()
        held = (manager.full_pages.keys() | manager.avail_pages.keys()) - excluded
        backend = manager.page_allocator

        fetch = backend.allocatable_page_ids
        if need is None:
            return self._best(held, fetch, budget, None)[0]
        reserve_count = min(budget, backend.get_num_reserved_pages())
        if reserve_count:
            active = set(held)
            reserved = []
            count = 0
            for page in fetch(reserve_count):
                count += sum(map(len, self._parts(page, active)))
                reserved.append(page)
                if count >= need:
                    return reserved
                active.add(page)
        return self._smallest(held, fetch, budget, need)[0]

    def _smallest(self, held, fetch, budget, need):
        if not budget:
            return [], 0
        # One page may complete a crossing block on either exposed side.
        # Find the smallest feasible grant instead of quoting the cost of
        # whichever native prefix happens to satisfy the request first.
        hi = min(budget, max(1, -(-need * self.block_bytes // self.page_bytes)))
        lo = -(-need // (self.page_bytes // self.block_bytes + 2))
        lo = min(lo, hi)
        pages, count = self._best(held, fetch, hi, need)
        while count < need and hi < budget:
            lo = hi + 1
            hi = min(budget, hi * 2)
            pages, count = self._best(held, fetch, hi, need)
        if count < need:
            return self._best(held, fetch, budget, None)
        hi = len(pages)
        while lo < hi:
            mid = (lo + hi) // 2
            smaller, got = self._best(held, fetch, mid, need)
            if got >= need:
                pages, count, hi = smaller, got, len(smaller)
            else:
                lo = mid + 1
        return pages, count

    def _best(self, held, fetch, budget, need):
        def prefix(pages):
            active = set(held)
            selected = []
            total = 0
            for page in islice(pages, budget):
                total += sum(map(len, self._parts(page, active)))
                selected.append(page)
                active.add(page)
                if need is not None and total >= need:
                    break
            return selected, total

        pages, score = prefix(fetch(budget))
        if need is not None and score >= need:
            return pages, score

        # New blocks can use the new bytes plus the existing portion of a
        # crossing block at each exposed edge. A contiguous native prefix
        # normally attains this bound without examining the rest of the VA.
        edges = {n for p in held for n in (p - 1, p + 1)
                 if 0 <= n and n * self.page_bytes < self.limit * self.block_bytes and n not in held}
        if budget == 1:
            upper = max((sum(map(len, self._parts(p, held))) for p in edges),
                        default=0)
            upper = max(upper, self.page_bytes // self.block_bytes)
        else:
            credit = 0
            for p in edges:
                if p - 1 in held and self.boundary(p) is not None:
                    credit += p * self.page_bytes % self.block_bytes
                if p + 1 in held and self.boundary(p + 1) is not None:
                    credit += self.block_bytes - (p + 1) * self.page_bytes % self.block_bytes
            upper = (budget * self.page_bytes + credit) // self.block_bytes
        if score >= upper or (need is not None and upper < need):
            return pages, score

        if budget == 1:
            # Look for a usable resident neighbor in native order. Once a
            # whole-page fit is known, unrelated IDs cannot improve it.
            seen, limit = 1, 16
            while True:
                batch = fetch(limit)
                for p in islice(batch, seen, None):
                    if p not in edges and score >= self.page_bytes // self.block_bytes:
                        continue
                    gain = sum(map(len, self._parts(p, held)))
                    if gain > score:
                        pages, score = [p], gain
                        if score >= upper or (need is not None and score >= need):
                            return pages, score
                if len(batch) < limit:
                    return pages, score
                seen, limit = limit, limit * 2
        candidates = fetch()
        ordered, count = prefix(candidates)
        if (need is not None and count >= need) or count >= upper or len(candidates) <= budget:
            return ordered, count

        # With scattered grants a greedy choice can miss two adjacent pages
        # whose shared block is usable only together. For each page cost and
        # previous-page selection retain the most blocks and its placement.
        order = sorted(candidates)
        # Try physical runs before the general search. Consecutive new
        # pages unlock each shared edge once; moving the window exchanges
        # just its two endpoints.
        gains = [sum(map(len, self._parts(p, held))) for p in order]
        joins = [int(i > 0 and p == order[i - 1] + 1 and self.boundary(p) is not None)
                 for i, p in enumerate(order)]
        window = sum(gains[:budget]) + sum(joins[1:budget])
        best_window, start = window, 0
        for end in range(budget, len(order)):
            old = end - budget
            window += gains[end] + joins[end] - gains[old] - joins[old + 1]
            if window > best_window:
                best_window, start = window, old + 1
        if best_window > count:
            count, ordered = best_window, order[start:start + budget]
        # Charge half a shared boundary to each endpoint. The highest
        # per-page credits bound even a noncontiguous placement.
        credits = Counter(2 * gain + joins[i] + (joins[i + 1] if i + 1 < len(joins) else 0)
                          for i, gain in enumerate(gains))
        left, doubled = budget, 0
        for credit in sorted(credits, reverse=True):
            take = min(left, credits[credit])
            doubled += take * credit
            left -= take
            if not left:
                break
        upper = min(upper, doubled // 2)
        if count >= upper or (need is not None and count >= need) or budget == 1:
            return ordered, count
        # The exact residual search depends only on physical geometry. Multiple
        # admission and placement queries can reuse it until that geometry changes.
        geometry = (frozenset(held), tuple(order), budget)
        if self._last_search is not None and self._last_search[0] == geometry:
            return self._last_search[1]
        states = {(0, False): (0, 0)}
        for index, page in enumerate(order):
            gain, shares = gains[index], joins[index]
            next_states: dict[tuple[int, bool], tuple[int, int]] = {}
            for (spent, prior), (total, mask) in states.items():
                key = (spent, False)
                if key not in next_states or total > next_states[key][0]:
                    next_states[key] = total, mask
                if spent < budget:
                    key = (spent + 1, True)
                    value = total + gain + int(prior and shares)
                    if key not in next_states or value > next_states[key][0]:
                        next_states[key] = value, mask | (1 << index)
            states = next_states
        best, mask = max(states.values(), key=lambda v: v[0])
        result = ((ordered, count) if best <= count else
                  ([page for i, page in enumerate(order) if mask & (1 << i)], best))
        self._last_search = (geometry, result)
        return result

    def growth(self, manager, budget, need=None):
        pages = self._plan(manager, budget, need)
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
        pages = self._plan(manager, allocator.get_num_free_pages(), remaining)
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
