# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Translate SGLang's compressed storage owners to full-page backing leases."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

from kvcached.utils import KVCachedConfigError

if TYPE_CHECKING:
    from kvcached.integration.sglang.dsv4_backing import SWABacking

# Keep reservation order stable for engines with partial or missing registries.
_LEGACY_KV = {4: "c4_kv_pool", 128: "c128_kv_pool"}
_LEGACY_INDEX = {4: "c4_indexer_kv_pool"}


class CompressedPool(NamedTuple):
    ratio: int
    indexer: bool = False
    # A full allocator ID can cover multiple contiguous native index rows.
    rows_per_page: int = 1

    @property
    def name(self) -> str:
        return f"c{self.ratio}_{'indexer_kv' if self.indexer else 'kv'}"

    @property
    def buffers(self) -> tuple[str, ...]:
        if self.indexer:
            return ("index_k_with_scale_buffer", "index_k_payload_buffer", "index_k_scale_buffer")
        return ("kv_buffer",)


def _registry(owner: Any, indexer: bool) -> dict[int, Any]:
    legacy = _LEGACY_INDEX if indexer else _LEGACY_KV
    pools = {ratio: getattr(owner, attr, None) for ratio, attr in legacy.items()}
    pools.update(getattr(owner, "index_pools" if indexer else "kv_pools", None) or {})
    return pools


def compressed_pools(owner: Any) -> Iterator[tuple[CompressedPool, Any]]:
    """Visit each storage owner once, independent of the number of reader layers."""
    seen: set[int] = set()
    for indexer in (False, True):
        for ratio, pool in _registry(owner, indexer).items():
            if pool is None or id(pool) in seen:
                continue
            seen.add(id(pool))
            spec = getattr(pool, "_kvcached_compressed_pool", None)
            if spec is None:
                spec = CompressedPool(ratio, indexer)
            elif (spec.ratio, spec.indexer) != (ratio, indexer):
                raise KVCachedConfigError("Compressed pool does not match its native registry")
            yield spec, pool


def full_page_backings(owner: Any, page_size: int) -> tuple[SWABacking, ...]:
    """Freeze the manager list used for acquisition, rollback, and release."""
    backings = []
    for spec, pool in compressed_pools(owner):
        backing = getattr(pool, "_kvcached_dsv4_backing", None)
        if backing is None:
            continue
        if pool.page_size * spec.rows_per_page * spec.ratio != page_size:
            raise KVCachedConfigError(f"{spec.name} and full allocator page geometry differs")
        backings.append((spec, backing))
    # Preserve the original acquisition order (C128, C4, indexer) even if
    # SGLang constructs its pools in a different order.
    backings.sort(key=lambda item: (item[0].indexer, -item[0].ratio))
    return tuple(backing for _, backing in backings)


def kv_spec(owner: Any, full_width: int, width: int, size: int, layers: int) -> CompressedPool | None:
    if width <= 0 or full_width <= 0 or full_width % width:
        return None
    ratio = full_width // width
    configs = getattr(owner, "compressed_pool_configs", None)
    if configs is None:
        return CompressedPool(ratio) if ratio in _LEGACY_KV else None
    config = configs.get(ratio)
    if config is not None:
        return CompressedPool(ratio) if getattr(config, "kv_size", None) == size else None
    # Source-owned pools store one buffer per producer, even when multiple
    # layers read it. Their size is derived from the full allocator.
    sources = getattr(owner, "sources_by_ratio", {}).get(ratio)
    if sources and len(sources) == layers and getattr(owner, "full_size", None) == size * ratio:
        return CompressedPool(ratio)
    return None


def index_spec(owner: Any, args: dict[str, Any]) -> CompressedPool | None:
    """Match the index factory call before SGLang publishes index_pools."""
    width = args["page_size"]
    if width <= 0:
        return None
    matches = []
    for ratio, kv in _registry(owner, False).items():
        if not hasattr(kv, "_kvcached_dsv4_backing") or kv.layer_num != args["layer_num"]:
            continue
        if args.get("global_page_size") not in (None, ratio * kv.page_size):
            continue
        if args.get("force_fp4"):
            # Native packed source indices include padding for full page zero.
            if (not getattr(owner, "sources_by_ratio", {}).get(ratio)
                    or args["size"] != kv.size + kv.page_size or kv.page_size % width):
                continue
        else:
            config = getattr(owner, "compressed_pool_configs", {}).get(ratio)
            if width != kv.page_size or (
                config is not None and getattr(config, "indexer_size", None) != args["size"]
            ):
                continue
        matches.append(CompressedPool(ratio, True, kv.page_size // width))
    return matches[0] if len(matches) == 1 else None


def has_pool_metadata(owner: Any) -> bool:
    """Without native configs, only the legacy named pools can be bound."""
    return getattr(owner, "compressed_pool_configs", None) is not None or all(
        not ratio or ratio in _LEGACY_KV for ratio in getattr(owner, "compression_ratios", ())
    )
