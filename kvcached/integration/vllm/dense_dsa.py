# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Layer-major backing for the legacy vLLM resident MLA/index cache group."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from heapq import merge
from itertools import groupby, islice
from math import gcd

from kvcached.utils import PAGE_SIZE, KVCachedConfigError


class DenseRawTensors(dict):
    """Native per-owner byte slices, to be reshaped by vLLM."""

    def record_copies(self, caches, num_blocks):
        from kvcached.integration.vllm.interfaces import _set_block_copy_view

        for name, raw in self.items():
            view = caches[name]
            block_bytes = raw.numel() // num_blocks
            kernel_blocks, remainder = divmod(view.shape[0], num_blocks)
            if (remainder or not kernel_blocks or view.data_ptr() != raw.data_ptr()
                    or view.stride(0) * view.element_size() * kernel_blocks != block_bytes):
                raise KVCachedConfigError("Dense DSA requires a block-major view for each cache owner")
            _set_block_copy_view(view, raw, num_blocks, block_bytes)
        return caches


@dataclass(frozen=True)
class Region:
    start: int  # Physical page index of the first layer.
    width: int  # Bytes per native vLLM block in each layer.
    pages_per_layer: int
    layers: int


@dataclass(frozen=True)
class DenseLayout:
    num_blocks: int
    block_size: int
    page_size: int
    regions: tuple[Region, ...]

    @property
    def num_pages(self):
        last = self.regions[-1]
        return last.start + last.layers * last.pages_per_layer

    def physical_pages(self, keys):
        return sorted(region.start + layer * region.pages_per_layer + offset
                      for region, offset in keys for layer in range(region.layers))

    def keys(self, start, stop):
        """Page positions shared by equal-width layers for a range of block IDs."""
        for region in self.regions:
            first = start * region.width // self.page_size
            end = ((stop * region.width - 1) // self.page_size) + 1
            # The first physical page of every layer backs the permanent null block.
            for offset in range(max(1, first), end):
                yield region, offset

    def null_pages(self):
        return self.physical_pages((region, 0) for region in self.regions)

    def reserve(self, config, device):
        from kvcached.integration.vllm import interfaces as kvi

        raw, = kvi._create_registered_kv_tensors(
            self.num_pages, self.num_pages * self.page_size, 1, str(device), 1,
            num_kv_buffers=1, group_id=0, unified_pool=True, page_size=self.page_size,
        )
        tensors = sorted(config.kv_cache_tensors, key=lambda tensor: tensor.size)
        views = DenseRawTensors()
        owners = iter(tensors)
        for region in self.regions:
            for layer in range(region.layers):
                tensor = next(owners)
                offset = (region.start + layer * region.pages_per_layer) * self.page_size
                views[tensor.shared_by[0]] = raw.narrow(0, offset, tensor.size)
        return views


def normalize_fp8_specs_025(specs):
    """0.25 describes the 656-byte cache but forgets the mode its reshape reads."""
    from vllm.v1.kv_cache_interface import KVQuantMode, MLAAttentionSpec, get_kv_quant_mode

    owners = specs.values()
    if (not all(type(spec) is MLAAttentionSpec and spec.model_version is None for spec in owners)
            or len({spec.page_size_bytes for spec in owners}) < 2):
        return
    for name, spec in specs.items():
        if spec.cache_dtype_str == "fp8_ds_mla" and spec.kv_quant_mode == KVQuantMode.NONE:
            specs[name] = replace(spec, kv_quant_mode=get_kv_quant_mode(spec.cache_dtype_str))


def worker_layout(config):
    groups = config.kv_cache_groups
    if len(groups) != 1 or not hasattr(groups[0].kv_cache_spec, "kv_cache_specs"):
        return None
    from vllm.v1 import kv_cache_interface as iface

    if not isinstance(groups[0].kv_cache_spec, iface.UniformTypeKVCacheSpecs):
        return None
    specs = groups[0].kv_cache_spec.kv_cache_specs
    if not specs or not all(type(s) is iface.MLAAttentionSpec for s in specs.values()):
        return None
    widths = Counter(s.page_size_bytes for s in specs.values())
    if len(widths) < 2:
        return None
    block_size = groups[0].kv_cache_spec.block_size
    if any(s.block_size != block_size or getattr(s, "compress_ratio", 1) != 1
           or getattr(s, "model_version", None) is not None for s in specs.values()):
        raise KVCachedConfigError("Dense DSA backing requires resident, uncompressed MLA and index caches")
    sizes = {name: s.page_size_bytes * config.num_blocks for name, s in specs.items()}
    for tensor in config.kv_cache_tensors:
        if (len(tensor.shared_by) != 1 or getattr(tensor, "block_stride", 0) != 0
                or sizes.pop(tensor.shared_by[0], None) != tensor.size):
            raise KVCachedConfigError("Dense DSA requires one native allocation per cache owner")
    if sizes or config.num_blocks <= 0 or max(widths) > PAGE_SIZE:
        raise KVCachedConfigError("Dense DSA requires every cache owner and a physical page that fits block zero")
    regions = []
    start = 0
    for width, layers in sorted(widths.items()):
        pages = (config.num_blocks * width + PAGE_SIZE - 1) // PAGE_SIZE
        regions.append(Region(start, width, pages, layers))
        start += pages * layers
    return DenseLayout(config.num_blocks, block_size, PAGE_SIZE, tuple(regions))


def scheduler_layout(configs):
    layouts = [worker_layout(config) for config in configs]
    if any(layouts) and any(layout != layouts[0] for layout in layouts):
        raise KVCachedConfigError("Dense DSA requires matching layer widths and counts across worker ranks")
    return layouts[0] if layouts else None


def _runs(ids):
    for _, group in groupby(enumerate(sorted(ids)), lambda entry: entry[1] - entry[0]):
        first = last = next(group)[1]
        for _, last in group:
            pass
        yield first, last + 1


def _subtract(runs, selected):
    """Subtract sorted, disjoint subranges from the free intervals."""
    used = iter(selected)
    take = next(used, None)
    if take is None:
        return runs
    # One decode allocation can be at the far end of a fragmented arena.
    # Copy the untouched prefix without visiting each hole in Python.
    index = max(0, bisect_right(runs, take[0], key=lambda run: run[0]) - 1)
    remaining = runs[:index]
    for i in range(index, len(runs)):
        start, stop = runs[i]
        while take is not None and take[0] < stop:
            if start < take[0]:
                remaining.append((start, take[0]))
            start = take[1]
            take = next(used, None)
        if start < stop:
            remaining.append((start, stop))
        if take is None:
            remaining.extend(runs[i + 1:])
            break
    return remaining


def _coalesce(runs):
    combined: list[tuple[int, int]] = []
    for start, stop in runs:
        if combined and start <= combined[-1][1]:
            combined[-1] = (combined[-1][0], max(stop, combined[-1][1]))
        else:
            combined.append((start, stop))
    return combined


class DenseBlocks:
    """Lease physical pages for the same logical IDs in every dense layer."""

    def __init__(self, layout, manager):
        self.layout = layout
        self.manager = manager
        self.free_runs = [(1, layout.num_blocks)] if layout.num_blocks > 1 else []
        self.num_free = layout.num_blocks - 1
        self.step_blocks = 0
        self.refs: Counter[tuple[Region, int]] = Counter()
        self.live = set()
        # Free IDs needing no new mapping. A changed page affects only the
        # blocks intersecting its byte range, independent of total arena size.
        null_slots = min(layout.num_blocks, *(layout.page_size // r.width for r in layout.regions))
        self.resident: OrderedDict[int, None] = OrderedDict.fromkeys(range(1, null_slots))
        self.unclaimed_pages = layout.num_pages - len(layout.null_pages())
        self._quote = None
        self._forecast = None
        self._page_unit = gcd(*(region.layers for region in layout.regions))
        self._grant_capacity: dict[int, int] = {}
        self._mapped_offsets = Counter({r: 1 for r in layout.regions})  # Permanent null pages.

    @staticmethod
    def _prefix(runs, n):
        for start, stop in runs:
            if n <= 0:
                break
            count = min(n, stop - start)
            yield start, start + count
            n -= count

    def _cost(self, runs):
        total = 0
        for region in self.layout.regions:
            counted = 0  # The null page is permanent.
            for start, stop in runs:
                first = max(counted + 1, start * region.width // self.layout.page_size)
                last = (stop * region.width - 1) // self.layout.page_size
                if first > last:
                    continue
                # A live neighbor can touch only the ends of a free run.
                # Count its interior in O(1), including long empty arenas.
                missing = last - first + 1 - int((region, first) in self.refs)
                if last != first and (region, last) in self.refs:
                    missing -= 1
                total += missing * region.layers
                counted = last
        return total

    def missing_pages(self, n):
        n = min(n, self.num_free)
        fresh = n - len(self.resident)
        if fresh <= 0:
            return 0
        available = self.available_size()
        assert self._quote is not None
        budget = self._quote[0]
        if self._forecast is not None and self._forecast[:2] == (n, budget):
            return self._forecast[2]
        resident = list(_runs(self.resident))
        if n <= available:
            current = _subtract(self._quote[2], resident)
            return self._cost(list(self._prefix(current, fresh)))
        cold = _subtract(self.free_runs, resident)
        grant = self._cost(list(self._prefix(cold, fresh)))
        # The remaining suffix has no live neighbor at the far end. Only a
        # fragmented cold arena can trade an expensive hole for cheaper IDs.
        if len(cold) > 1 or cold[0][1] != self.layout.num_blocks:
            unit = self._page_unit
            occupied = 1 + len(self.live) + n  # Include the null block.
            page = self.layout.page_size
            # Spare MLA pages cannot cover an index shortfall, or vice versa.
            minimum = sum(max(0, (occupied * r.width + page - 1) // page - self._mapped_offsets[r]) * r.layers
                          for r in self.layout.regions)
            start = max(budget // unit + 1, minimum // unit)
            smallest_group = min(r.layers for r in self.layout.regions)
            # Increasing the budget can buy an earlier hole and strand a
            # cheaper placement. Check attainable units in order, retaining
            # capacities for other request sizes until the placement changes.
            for candidate in range(start * unit, grant, unit):
                if 0 < candidate - minimum < smallest_group:
                    continue  # A further physical offset costs at least one group.
                if candidate not in self._grant_capacity:
                    runs = self._affordable_runs(candidate)
                    self._grant_capacity[candidate] = sum(stop - start for start, stop in runs)
                if self._grant_capacity[candidate] >= n:
                    grant = candidate
                    break
        self._forecast = (n, budget, grant)
        return grant

    def _affordable_runs(self, budget):
        """Visit ranges with the same page footprint. Skip expensive holes,
        so free IDs in a still-mapped page remain usable at zero headroom.
        """
        if self.unclaimed_pages <= budget or self._cost(self.free_runs) <= budget:
            return self.free_runs
        # Quote a long affordable prefix by counting interval endpoints, even
        # when a one-block decode follows every quote. Only inspect holes
        # beyond the first unaffordable block.
        low, high = 0, self.num_free
        while low < high:
            mid = (low + high + 1) // 2
            if self._cost(list(self._prefix(self.free_runs, mid))) <= budget:
                low = mid
            else:
                high = mid - 1
        runs = list(self._prefix(self.free_runs, low))
        budget -= self._cost(runs)
        if len(self.free_runs) == 1 and self.free_runs[0][1] == self.layout.num_blocks:
            return runs
        # Subsequent IDs can overlap the prefix only on its last block's pages.
        selected = set(self.layout.keys(runs[-1][1] - 1, runs[-1][1])) if runs else set()
        page = self.layout.page_size
        for start, stop in _subtract(self.free_runs, runs):
            while start < stop:
                end = stop
                skip = start
                missing: list[tuple[Region, int]] = []
                missing_planes = 0
                next_backed = stop
                for region in self.layout.regions:
                    width = region.width
                    first, last = start * width // page, ((start + 1) * width - 1) // page
                    end = min(end, ((first + 1) * page + width - 1) // width,
                              (last + 1) * page // width)
                    before = len(missing)
                    for offset in range(max(1, first), last + 1):
                        key = (region, offset)
                        if key in self.refs or key in selected:
                            continue
                        missing.append(key)
                        if region.layers > budget:
                            # Only the far edge of a free run can share a later
                            # page of this plane with a live neighboring block.
                            tail = (stop * width - 1) // page
                            skip = max(skip, (max(offset + 1, tail) * page + width - 1) // width)
                    if len(missing) != before:
                        missing_planes += region.layers
                        tail = (stop * width - 1) // page
                        if (region, tail) in self.refs:
                            next_backed = min(next_backed, (tail * page + width - 1) // width)
                if missing_planes > budget:
                    skip = max(skip, next_backed)
                if skip > start:
                    start = skip
                    continue
                cost = sum(region.layers for region, _ in missing)
                if cost <= budget:
                    if runs and runs[-1][1] == start:
                        runs[-1] = (runs[-1][0], end)
                    else:
                        runs.append((start, end))
                    selected.update(missing)
                    budget -= cost
                start = end
        return runs

    def available_size(self):
        self.manager.wait_ready()
        pages = self.manager.available_size()
        if self._quote is None or self._quote[0] != pages:
            if pages == 0:
                self._quote = (0, len(self.resident), [])
            else:
                runs = self._affordable_runs(pages)
                count = self.num_free if runs is self.free_runs else sum(stop - start for start, stop in runs)
                self._quote = (pages, count, runs)
        return self._quote[1]

    def _affected_ranges(self, keys):
        page = self.layout.page_size
        return _coalesce(sorted((offset * page // r.width,
                                 min(self.layout.num_blocks, ((offset + 1) * page + r.width - 1) // r.width))
                                for r, offset in keys))

    def _index_resident(self, ids):
        for block in ids:
            if all(key in self.refs for key in self.layout.keys(block, block + 1)):
                self.resident[block] = None

    def alloc(self, n):
        if not n:
            return []
        if n < 0 or n > self.available_size():
            return None
        assert self._quote is not None
        ids = list(islice(self.resident, n))
        if len(ids) < n:
            fresh = (block for start, stop in self._quote[2] for block in range(start, stop)
                     if block not in self.resident)
            ids.extend(islice(fresh, n - len(ids)))
        refs = Counter(key for block in ids for key in self.layout.keys(block, block + 1))
        added = [key for key in refs if key not in self.refs]
        pages = self.layout.physical_pages(added)
        if pages and self.manager.alloc_exact(pages) is None:
            self._quote = None
            return None
        runs = list(_runs(ids))
        self._forecast = None
        self._grant_capacity.clear()
        self.free_runs = _subtract(self.free_runs, runs)
        self.refs.update(refs)
        self.live.update(ids)
        self.unclaimed_pages -= len(pages)
        self.num_free -= n
        for block in ids:
            self.resident.pop(block, None)
        if added:
            self._mapped_offsets.update(r for r, _ in added)
            # The claimed IDs are live. Only free neighbors of newly mapped
            # pages can have become available at zero headroom.
            for start, stop in self._affected_ranges(added):
                self._index_resident(b for b in range(start, stop) if b not in self.live)
            self._quote = None
        else:
            budget, count, eligible = self._quote
            if budget and count - n == self.num_free:
                remaining = self.free_runs
            else:
                remaining = _subtract(eligible, runs) if budget else []
            self._quote = (budget, count - n, remaining)
        return ids

    def free(self, ids):
        if not ids:
            return
        if len(set(ids)) != len(ids) or not self.live.issuperset(ids):
            raise ValueError("Dense DSA can only release live block IDs once")
        refs = Counter(key for block in ids for key in self.layout.keys(block, block + 1))
        dropped = [key for key, n in refs.items() if self.refs[key] == n]
        pages = self.layout.physical_pages(dropped)
        if pages:
            self.manager.free(pages)
            self._mapped_offsets.subtract(r for r, _ in dropped)
        self._forecast = None
        self._grant_capacity.clear()
        self.refs.subtract(refs)
        for key in dropped:
            del self.refs[key]
        freed = list(_runs(ids))
        self.free_runs = _coalesce(merge(self.free_runs, freed))
        self.live.difference_update(ids)
        for start, stop in self._affected_ranges(dropped):
            for block in range(start, stop):
                self.resident.pop(block, None)
        self._index_resident(ids)
        self.unclaimed_pages += len(pages)
        self.num_free += len(ids)
        if self._quote is not None and not dropped:
            budget, count, eligible = self._quote
            if budget and count + len(ids) == self.num_free:
                runs = self.free_runs
            else:
                runs = _coalesce(merge(eligible, freed)) if budget else []
            self._quote = (budget, count + len(ids), runs)
        else:
            self._quote = None


class DenseEvictionIndex:
    """Count a physical page only when every logical block touching it is evictable."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.cached = {}

    def add(self, block):
        for key in self.blocks.layout.keys(block, block + 1):
            self.cached.setdefault(key, {})[block] = None

    def remove(self, block):
        for key in self.blocks.layout.keys(block, block + 1):
            owners = self.cached.get(key)
            if owners is not None:
                owners.pop(block, None)
                if not owners:
                    del self.cached[key]

    def changed(self, ids):
        pass  # Occupancy is read from the live backing leases.

    def clear(self):
        self.cached.clear()

    def _candidates(self):
        return ((key, owners) for key, owners in self.cached.items()
                if len(owners) == self.blocks.refs[key])

    def whole_pages(self):
        return sum(region.layers for (region, _), _owners in self._candidates())

    def victims(self, budget, max_pages=None):
        victims: dict[int, None] = {}
        pages = 0
        for (region, _), owners in sorted(self._candidates(), key=lambda item: len(item[1])):
            if len(victims) + len(owners.keys() - victims.keys()) > budget:
                continue
            victims.update(owners)
            pages += region.layers
            if len(victims) == budget or (max_pages is not None and pages >= max_pages):
                break
        return list(victims)
