# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Block placement for pools whose blocks do not tile a physical page."""

from bisect import bisect_left
from collections.abc import Iterable
from itertools import combinations, islice
from math import comb, gcd, isqrt
from typing import NamedTuple


def block_pages(block_id: int, block_bytes: int, page_bytes: int) -> range:
    return range(block_id * block_bytes // page_bytes,
                 ((block_id + 1) * block_bytes - 1) // page_bytes + 1)


class _PriceBand(NamedTuple):
    minimum: int
    maximum: int
    price: int
    denominator: int
    net: int
    choices: bytearray
    low_ends_taken: bool
    high_ends_taken: bool


class _PageFrontier:
    """Maximum covered blocks for a fixed number of pages on a path."""

    def __init__(self, pages, gains, joins, native_order=None):
        self.pages, self.gains, self.joins = pages, gains, joins
        positions = {p: i for i, p in enumerate(pages)}
        self.native_order = [positions[p] for p in (pages if native_order is None else native_order)]
        self.band: _PriceBand | None = None
        self._reachable: tuple | None = None
        self._trace: tuple | None = None

    def _price(self, price, den, *, trace=False):
        # Price a page in block units. Carry the net value and the smallest
        # and largest optimal page counts ending with a skipped/taken page.
        skip = take = low_skip = low_take = high_skip = high_take = 0
        transitions = bytearray()
        for gain, join in zip(self.gains, self.joins):
            joined = take + den * join
            if trace:
                # Bits 0/1 allow a taken predecessor for skip/take. Bits
                # 2/3 allow a skipped predecessor for those same states.
                transitions.append((take >= skip) | ((joined >= skip) << 1)
                                   | ((skip >= take) << 2) | ((skip >= joined) << 3))
            low_skip, low_take = (low_take if take > skip else low_skip,
                                  1 + (low_take if joined > skip else low_skip))
            high_skip, high_take = (high_take if take >= skip else high_skip,
                                    1 + (high_take if joined >= skip else high_skip))
            skip, take = max(skip, take), max(skip, joined) + den * gain - price
        low = low_take if take > skip else low_skip
        high = high_take if take >= skip else high_skip
        return max(skip, take), low, high, transitions, take > skip, take >= skip

    def _locate(self, budget: int) -> _PriceBand:
        n = len(self.pages)
        lo, lo_value = 0, 0
        hi, hi_value = n, sum(self.gains) + sum(self.joins)
        # Hull chords usually find the price in a few passes. After eight
        # probes use bisection: distinct slopes have denominators <= n and
        # differ by at least 1/n虏, so adjacent grid points isolate one slope.
        grid = 2 * n * n
        left, right = 0, (max(self.gains) + 3) * grid
        probes = 0
        while True:
            if probes < 8 or right - left <= 1:
                price, den = hi_value - lo_value, hi - lo
            else:
                price, den = (left + right) // 2, grid
            common = gcd(price, den)
            price, den = price // common, den // common
            value, low, high, _, _, _ = self._price(price, den)
            if low <= budget <= high:
                break
            if budget < low:
                hi, hi_value = low, (value + price * low) // den
                left = max(left, price * grid // den)
            else:
                lo, lo_value = high, (value + price * high) // den
                right = min(right, -(-price * grid // den))
            probes += 1
        _, _, _, transitions, low_end, high_end = self._price(price, den, trace=True)
        band = _PriceBand(low, high, price, den, value, transitions, low_end, high_end)
        self.band = band
        self._reachable = None
        self._trace = None
        return band

    @staticmethod
    def _step(skip, take, choices, mask):
        # Bit k means that an optimal prefix uses exactly k pages.
        return (((take if choices & 1 else 0) | (skip if choices & 4 else 0)),
                (((take if choices & 2 else 0) | (skip if choices & 8 else 0)) << 1) & mask)

    def _ties(self, band, budget, *, trace=False):
        cached = self._trace if trace else self._reachable
        if cached is None or cached[4] < budget:
            # A larger query reuses prior work at geometrically spaced caps.
            # A cold two-page query only needs bits zero through two.
            if cached is not None:
                budget = min(band.maximum, max(budget, 2 * cached[4]))
            mask = (1 << (budget + 1)) - 1
            choices = band.choices
            stride = max(1, isqrt(len(choices)))
            checkpoints = []
            skip = take = 1
            for i, choice in enumerate(choices):
                if trace and i % stride == 0:
                    checkpoints.append((skip, take))
                skip, take = self._step(skip, take, choice, mask)
            valid = (take if band.high_ends_taken else 0) | (skip if not band.low_ends_taken else 0)
            cached = (valid, skip, checkpoints, stride, budget)
            if trace:
                self._trace = cached
            if self._reachable is None or self._reachable[4] < budget:
                self._reachable = cached
        return cached

    def _tied_pages(self, band, budget):
        choices = band.choices
        _, skip, checkpoints, stride, _ = self._ties(band, budget, trace=True)
        mask = (1 << (budget + 1)) - 1
        taken = band.low_ends_taken or not ((skip >> budget) & 1)
        selected = set()
        for chunk in range(len(checkpoints) - 1, -1, -1):
            if not budget:
                break
            start = chunk * stride
            rows = []
            skip, take = checkpoints[chunk]
            skip &= mask
            take &= mask
            for choice in choices[start:start + stride]:
                rows.append(skip)
                skip, take = self._step(skip, take, choice, mask)
            for j in range(len(rows) - 1, -1, -1):
                if not budget:
                    break
                i = start + j
                can_skip = choices[i] & (8 if taken else 4)
                if taken:
                    selected.add(i)
                    budget -= 1
                taken = not (can_skip and (rows[j] >> budget) & 1)
        return [self.pages[i] for i in self.native_order if i in selected]

    def placement(self, budget, need, *, count_only=False):
        band = self.band
        if band is None or not band.minimum <= budget <= band.maximum:
            band = self._locate(budget)
        low, high, price, den, net, choices, low_end, high_end = band

        def capacity(k):
            score, fraction = divmod(net + k * price, den)
            if not fraction and low < k < high:
                score -= not ((self._ties(band, k)[0] >> k) & 1)
            return score

        score = capacity(budget)
        if count_only or (need is not None and score < need):
            return [], score
        if need is not None:
            left = low
            while left < budget:
                mid = (left + budget) // 2
                if capacity(mid) >= need:
                    budget = mid
                else:
                    left = mid + 1
            score = capacity(budget)

        # Extremal optimal paths are nested (selecting an adjacent page
        # only increases its neighbor's gain). Fill the optional pages in
        # address order. The cut loses at most the single crossing block,
        # hence rounds the priced upper bound down, or misses it by one
        # when an exactly priced solution needs a different combination.
        take_low, take_high = low_end, high_end
        required, optional = set(), set()
        for i in range(len(choices) - 1, -1, -1):
            if take_low:
                required.add(i)
            elif take_high:
                optional.add(i)
            c = choices[i]
            take_low = not bool(c & (8 if take_low else 4))
            take_high = bool(c & (2 if take_high else 1))

        # Native order starts with already-backed reserves. Try it first so
        # equivalent plans can reuse an already mapped page.
        # A physical prefix of the optional pages then gives the one-cut bound.
        selected = required.union(islice((i for i in self.native_order if i in optional), budget - low))
        gained = sum(self.gains[i] + (self.joins[i] if i - 1 in selected else 0) for i in selected)
        if gained == score or (need is not None and gained >= need):
            return [self.pages[i] for i in self.native_order if i in selected], gained
        selected = required.union(islice(sorted(optional), budget - low))
        gained = sum(self.gains[i] + (self.joins[i] if i - 1 in selected else 0) for i in selected)
        if gained == score or (need is not None and gained >= need):
            return [self.pages[i] for i in self.native_order if i in selected], gained
        return self._tied_pages(band, budget), score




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
            smaller, got = self._best(held, fetch, mid, need)
            if got >= need:
                pages, count, hi = smaller, got, len(smaller)
            else:
                lo = mid + 1
        return pages, count

    def _best(self, held, fetch, budget, need, *, count_only=False):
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
        return self._last_search[1].placement(budget, need, count_only=count_only)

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
