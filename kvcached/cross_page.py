# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Block placement for pools whose blocks do not tile a physical page."""

from bisect import bisect_left
from collections.abc import Iterable
from itertools import combinations, islice
from math import comb


def block_pages(block_id: int, block_bytes: int, page_bytes: int) -> range:
    return range(block_id * block_bytes // page_bytes,
                 ((block_id + 1) * block_bytes - 1) // page_bytes + 1)


def _plan_pages(gains, joins, order, budget, need, count_only):
    from kvcached import _C  # type: ignore[attr-defined]

    return _C.plan_cross_page(gains, joins, order, budget, need, count_only)


class _PageFrontier:
    """One candidate snapshot, indexed by address and ranked by native order."""

    def __init__(self, pages, gains, joins, native_order=None):
        self.pages, self.gains, self.joins = pages, gains, joins
        positions = {p: i for i, p in enumerate(pages)}
        self.native_order = [positions[p] for p in (pages if native_order is None else native_order)]
        self._counts: list[int] = []
        self._capacity: dict[int, int] = {}

    def placement(self, budget, need, *, count_only=False):
        known = self._counts[budget] if budget < len(self._counts) else self._capacity.get(budget)
        if known is not None and (count_only or (need is not None and known < need)):
            return [], known
        probe = budget
        if count_only and self._counts:
            limit = len(self.pages) - len(self.pages) // 4
            probe = max(budget, min(limit, 2 * (len(self._counts) - 1)))
        indices, score, counts = _plan_pages(self.gains, self.joins, self.native_order, probe,
                                             need or 0, count_only)
        if counts:
            self._counts = counts
            return [], counts[budget]
        # A successful greedy placement proves feasibility only.
        if count_only or need is None or score < need:
            self._capacity[budget] = score
        return [self.pages[i] for i in indices], score

    def minimum(self, budget, need):
        """Find the first feasible count from one exact row, if available."""
        if budget > len(self.pages) - len(self.pages) // 4:
            return None
        if budget >= len(self._counts):
            self.placement(budget, None, count_only=True)
        if budget >= len(self._counts):
            return None
        return bisect_left(self._counts, need, 0, budget + 1)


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

    def _plan(self, manager, budget, need, *, count_only=False, prefer_native=True):
        """Choose pages before publishing any IDs. Native idle reserves come first."""
        if budget <= 0:
            return [], 0
        excluded = manager._unreusable_page_ids()
        held = (manager.full_pages.keys() | manager.avail_pages.keys()) - excluded
        backend = manager.page_allocator

        fetch = backend.allocatable_page_ids
        if need is None:
            return self._best(held, fetch, budget, None, count_only=count_only)
        reserve_count = min(budget, backend.get_num_reserved_pages())
        reserved = list(fetch(reserve_count)) if reserve_count else []
        reserve_slots = 0
        if reserved:
            mapped = set(held)
            for i, page in enumerate(reserved):
                reserve_slots += sum(map(len, self._parts(page, mapped)))
                if reserve_slots >= need:
                    return reserved[:i + 1], reserve_slots
                mapped.add(page)

        pages, score = self._smallest(held, fetch, budget, need)
        if not prefer_native or score < need or len(pages) <= 1:
            return pages, score
        reserve_set = set(reserved)
        fresh_order = [p for p in pages if p not in reserve_set]
        if len(fresh_order) <= 1 or not reserve_set.difference(pages):
            return pages, score
        candidates = fetch()
        if not reserve_set.issubset(candidates):
            return pages, score
        fresh = [p for p in candidates if p not in reserve_set]
        fresh_ids = self._snapshot(fresh)
        size = len(pages)
        paid = len(fresh_order)
        # All reserves backed gives a lower bound on fresh mappings. If the
        # corresponding plan fits the quoted page count, it is already optimal.
        extra, got = self._smallest(held | reserve_set, fresh_ids, paid - 1, need - reserve_slots)
        if got + reserve_slots < need:
            return pages, score
        minimum = max(len(extra), size - len(reserved))
        if minimum >= paid:
            return pages, score
        preferred, count = self._best(held, self._snapshot(reserved + extra), size, need)
        if count >= need:
            return preferred, count
        # Try the small number of possible reserve subsets directly. For a
        # large reserve queue, solve the two counts together on the page path.
        subset_count = 0
        for f in range(minimum, paid):
            n = size - f
            if 0 < n < len(reserved) and len(reserved) > 16:
                subset_count = 17
                break
            subset_count += comb(len(reserved), n)
            if subset_count > 16:
                break
        choices: Iterable[tuple]
        if subset_count <= 16:
            choices = (subset for f in range(minimum, paid) for subset in combinations(reserved, size - f))
        else:
            subset = self._mixed_reserves(held, candidates, reserved, size, minimum, paid - 1, need)
            choices = iter([subset]) if subset is not None else iter([])
        for subset in choices:
            active = held.union(subset)
            # Count each crossing between two chosen reserves exactly once.
            slots = sum(sum(map(len, self._parts(p, held))) for p in subset)
            slots += sum(self.boundary(p) is not None for p in subset if p - 1 in active and p - 1 not in held)
            added, count = self._best(active, fresh_ids, size - len(subset), need - slots)
            if count + slots >= need:
                return [*subset, *added], slots + count
        # If the minimum-page fallback would trim idle mappings, the all-
        # reserves search already supplies a trim-free witness when one fits
        # the actual grant. Recover its smallest feasible subset.
        fresh_headroom = budget - len(reserved)
        if paid > fresh_headroom and len(extra) <= fresh_headroom:
            feasible = reserved + extra
            return self._smallest(held, self._snapshot(feasible), len(feasible), need)
        return pages, score

    def _mixed_reserves(self, held, candidates, reserved, size, minimum, maximum, need):
        # For each (mapped reserves, fresh mappings), keep the maximum block
        # gain ending with a skipped or taken page. The low bits identify the
        # chosen reserves so we can recover the fresh IDs with the same frontier.
        bits = len(reserved)
        masks = {p: 1 << (bits - i - 1) for i, p in enumerate(reserved)}
        # Only a connected run containing a reserve can affect which
        # reserve IDs to select. Price all other runs together by fresh count.
        special: list[int] = []
        ordinary: list[int] = []
        run: list[int] = []
        has_reserve = False
        for p in sorted(candidates):
            if run and (p != run[-1] + 1 or self.boundary(p) is None):
                (special if has_reserve else ordinary).extend(run)
                run = []
                has_reserve = False
            run.append(p)
            has_reserve |= p in masks
        (special if has_reserve else ordinary).extend(run)
        # The exact capacity and a feasible minimum-page plan are already known.
        # This search only saves optional remaps; bound work under the manager lock.
        state_updates = len(special) * (min(bits, size - minimum) + 1) * (min(len(special), maximum) + 1)
        if state_updates > 65_536:
            return None
        ordinary_gains = [sum(map(len, self._parts(p, held))) for p in ordinary]
        ordinary_joins = [int(i > 0 and p == ordinary[i - 1] + 1 and self.boundary(p) is not None)
                          for i, p in enumerate(ordinary)]
        bulk = _PageFrontier(ordinary, ordinary_gains, ordinary_joins) if ordinary else None
        capacity = {0: 0}
        skip = {(0, 0): 0}
        take: dict[tuple[int, int], int] = {}
        previous = -2
        for p in special:
            bit = masks.get(p, 0)
            gain = (sum(map(len, self._parts(p, held))) << bits) + bit
            join = (p == previous + 1 and self.boundary(p) is not None) << bits
            next_take = {}
            for key, value in take.items():
                skip[key] = max(skip.get(key, -1), value)
            for (r, f), value in skip.items():
                nr, nf = r + bool(bit), f + (not bit)
                if nf <= maximum and nr <= size - minimum and nr + nf <= size:
                    predecessor = take.get((r, f))
                    best = value if predecessor is None else max(value, predecessor + join)
                    next_take[nr, nf] = best + gain
            take, previous = next_take, p
        for key, value in take.items():
            skip[key] = max(skip.get(key, -1), value)
        for f in range(minimum, maximum + 1):
            r = size - f
            for local in range(max(0, f - len(ordinary)), min(f, len(special) - r) + 1):
                local_best = skip.get((r, local))
                if local_best is None:
                    continue
                rest = f - local
                if rest not in capacity:
                    assert bulk is not None
                    capacity[rest] = bulk.placement(rest, None, count_only=True)[1]
                if (local_best >> bits) + capacity[rest] >= need:
                    return tuple(p for p in reserved if masks[p] & local_best)
        return None

    @staticmethod
    def _snapshot(pages):
        eligible = set(pages)

        def fetch(limit=None, neighbors=()):
            result = pages[:limit]
            if neighbors:
                return list(dict.fromkeys([*result, *(p for p in neighbors if p in eligible)]))
            return result

        return fetch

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
            probe = self._probe(held, fetch, mid, need)
            if isinstance(probe, _PageFrontier):
                # A fragmented pool needs a full candidate snapshot. Reuse
                # one capacity row rather than solving every binary probe.
                minimum = probe.minimum(hi - 1, need)
                if minimum is not None:
                    if minimum == hi:
                        break
                    return probe.placement(minimum, need)
                smaller, got = probe.placement(mid, need)
            else:
                smaller, got = probe
            if got >= need:
                pages, count, hi = smaller, got, len(smaller)
            else:
                lo = mid + 1
        return pages, count

    def _best(self, held, fetch, budget, need, *, count_only=False):
        probe = self._probe(held, fetch, budget, need)
        if isinstance(probe, _PageFrontier):
            return probe.placement(budget, need, count_only=count_only)
        return probe

    def _probe(self, held, fetch, budget, need):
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

        if budget == 1 and need is not None:
            first = fetch(1)
            if first:
                parts = list(self._parts(first[0], held))
                total = sum(map(len, parts))
                if total >= need and len(parts[0]) >= min(need, self.page_bytes // self.block_bytes):
                    return first, total
        if budget > 1:
            pages, score = prefix(fetch(budget))
            if need is not None and score >= need:
                return pages, score

        edges = {n for p in held for n in (p - 1, p + 1)
                 if 0 <= n and n * self.page_bytes < self.limit * self.block_bytes and n not in held}
        if budget == 1:
            def best_single(ids):
                best, gain, best_whole = [], 0, 0
                for page in ids:
                    parts = list(self._parts(page, held))
                    whole, slots = len(parts[0]), sum(map(len, parts))
                    if need is not None and whole >= need:
                        return [page], slots
                    if need is not None and slots >= need and gain >= need:
                        better = (whole, slots) > (best_whole, gain)
                    else:
                        better = (slots, whole) > (gain, best_whole)
                    if better:
                        best, gain, best_whole = [page], slots, whole
                return best, gain

            # Read a native prefix and eligible neighbors atomically. Only
            # a resident neighbor can add more than one page of whole slots.
            limit = 16
            while True:
                ids = fetch(limit, edges)
                pages, score = best_single(ids)
                if (score >= self.page_bytes // self.block_bytes or len(ids) < limit
                        or (need is not None and score >= need)):
                    return pages, score
                limit *= 2
        credit = 0
        for p in edges:
            if p - 1 in held and self.boundary(p) is not None:
                credit += p * self.page_bytes % self.block_bytes
            if p + 1 in held and self.boundary(p + 1) is not None:
                credit += self.block_bytes - (p + 1) * self.page_bytes % self.block_bytes
        upper = (budget * self.page_bytes + credit) // self.block_bytes
        if score >= upper or (need is not None and upper < need):
            return pages, score

        candidates = fetch()
        if len(candidates) <= budget:
            return prefix(candidates)
        geometry = (frozenset(held), tuple(candidates))
        if self._last_search is None or self._last_search[0] != geometry:
            order = sorted(candidates)
            gains = [sum(map(len, self._parts(p, held))) for p in order]
            joins = [int(i > 0 and p == order[i - 1] + 1 and self.boundary(p) is not None)
                     for i, p in enumerate(order)]
            self._last_search = geometry, _PageFrontier(order, gains, joins, candidates)
        return self._last_search[1]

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
