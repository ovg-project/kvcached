# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""SGLang 1.0.0's paged SWA allocator with kvcached's platform hook active.

SGLang builds both SWA sub-allocators from ``get_paged_allocator_cls()``.
They must still go through DeepSeekV4SWAAllocatorPatch's dispatch: DSV4,
whose first child gets ``kvcache=None``, keeps native IDs, elastic
MHA sub-pools get kvcached's native allocator, and pools it does not
cover stay elastic.
"""

import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch

import kvcached.integration.sglang.autopatch  # noqa: F401

assert "sglang.srt.mem_cache.allocator.swa" not in sys.modules
import sglang.srt.platforms as platforms  # noqa: E402

from kvcached.integration.sglang import patches, rank_groups  # noqa: E402
from kvcached.integration.sglang.native import platform as native_platform  # noqa: E402

# The platform SGLang resolves when the plugin activates on a GPU host.
platforms._current_platform = native_platform.KVCachedCudaPlatform()
patches._resolve_sglang_parallel_context = lambda: (0, 1, 0)
rank_groups.pipeline_stages = lambda: 1
patches._is_supported_gpu_device = lambda device: True

import sglang.srt.mem_cache.allocator as allocator_pkg  # noqa: E402
import sglang.srt.mem_cache.memory_pool as memory_pool  # noqa: E402
from sglang.srt.mem_cache.allocator import swa  # noqa: E402
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from sglang.srt.mem_cache.swa_memory_pool import BaseSWAKVPool  # noqa: E402

from kvcached.integration.sglang import dsv4_backing, dsv4_pools  # noqa: E402
from kvcached.integration.sglang.native import allocator as native_allocator  # noqa: E402

Pool: Any = type("Pool", (BaseSWAKVPool,), {"register_mapping": lambda self, mapping: None})
Pool.__abstractmethods__ = frozenset()  # Built without the pool's storage.


class Manager:
    def __getattr__(self, name):
        return lambda *args, **kwargs: 0


def build(**pools):
    kvcache: Any = object.__new__(Pool)
    kvcache.__dict__.update(pools)
    return swa.SWATokenToKVPoolAllocator(256, 256, 16, torch.float16, "cpu", kvcache, False)


bind = mock.Mock()
dsv4_backing.bind_native_swa = bind
dsv4_pools.full_page_backings = lambda *args, **kwargs: ()

# DeepSeek V4 has no full_kv_pool.
v4 = build(swa_kv_pool=SimpleNamespace(
    _kvcached_dsv4_backing=SimpleNamespace(manager=None), kvcached_allocator=object()))
assert type(v4.full_attn_allocator) is PagedTokenToKVPoolAllocator
assert type(v4.swa_attn_allocator) is PagedTokenToKVPoolAllocator
assert bind.called
assert native_allocator.swa_native_children(v4) == []

elastic = allocator_pkg.ElasticPagedTokenToKVPoolAllocator
other = build(full_kv_pool=SimpleNamespace(kvcached_allocator=Manager(), size=256),
              swa_kv_pool=SimpleNamespace(kvcached_allocator=Manager(), size=256))
assert type(other.full_attn_allocator) is elastic
assert type(other.swa_attn_allocator) is elastic


def sub_pool(label):
    pool: Any = object.__new__(memory_pool.ElasticMHATokenToKVPool)
    pool.__dict__.update(kvcached_allocator=Manager(), size=256, allocation_label=label)
    return pool


mha = build(full_kv_pool=sub_pool("Full"), swa_kv_pool=sub_pool("SWA"))
native = swa.current_platform.get_paged_allocator_cls()
assert issubclass(native, native_allocator.NativeBackedPagedAllocatorMixin)
assert type(mha.full_attn_allocator) is native
assert type(mha.swa_attn_allocator) is native
assert native_allocator.swa_native_children(mha) == [mha.full_attn_allocator,
                                                     mha.swa_attn_allocator]

# The composite's decode gate supplies both children. It wraps kvcached's
# elastic gate, which still runs for composites without a native child.
composite_gate = swa.SWATokenToKVPoolAllocator.check_decode_capacity
assert composite_gate._kvcached_native_swa_gate
assert composite_gate.__wrapped__.__code__.co_name == "_check_decode"
gate = mock.Mock(return_value=True)
native_allocator.check_swa_decode_capacity = gate
assert mha.check_decode_capacity(num_tokens=16, tree_cache=None)
assert gate.call_args.args[:2] == (mha, [mha.full_attn_allocator, mha.swa_attn_allocator])
