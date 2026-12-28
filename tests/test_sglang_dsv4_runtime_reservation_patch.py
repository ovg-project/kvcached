# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import gc
import importlib
import importlib.util
import sys
import types
from typing import Any
from unittest import mock

import pytest

from kvcached import runtime_reservations


class FakeTensor:
    def __init__(self, nbytes=0):
        self.nbytes = nbytes
        self.views = []

    def view(self, *args, **kwargs):
        self.views.append((args, kwargs))
        return self

    def __getitem__(self, _key):
        return self


class PoolOwner:
    device = "cuda:0"
    unified_kv_pool: types.SimpleNamespace
    c4_indexer_kv_pool: types.SimpleNamespace


@pytest.mark.parametrize("device", ["cuda", "hip"])
def test_dsv4_bare_device_uses_bound_worker_index(monkeypatch, device):
    interfaces, patches, torch = _load_sglang_modules(monkeypatch)
    torch.cuda.current_device.return_value = 3
    pool = PoolOwner()
    pool.device = device
    patches._register_dsv4_runtime_reservations(pool, {"dsv4.swa_kv_pool": 4096})
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:3") == 4096


def test_live_pools_keep_independent_reservations(monkeypatch):
    interfaces, patches, _ = _load_sglang_modules(monkeypatch)
    target, draft = PoolOwner(), PoolOwner()
    patches._register_dsv4_runtime_reservations(target, {"dsv4.swa_kv_pool": 4096})
    patches._register_dsv4_runtime_reservations(draft, {"dsv4.swa_kv_pool": 2048})
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 6144
    patches._register_dsv4_runtime_reservations(draft, {"dsv4.swa_kv_pool": 0})
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 4096
    patches._register_dsv4_runtime_reservations(draft, {"dsv4.swa_kv_pool": 1024})
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {
        "dsv4.swa_kv_pool": 5120
    }
    del target
    gc.collect()
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 1024
    del draft
    gc.collect()
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {}


def test_split_indexer_buffers_are_counted_unless_managed(monkeypatch):
    _, patches, _ = _load_sglang_modules(monkeypatch)
    pool = PoolOwner()
    pool.c4_indexer_kv_pool = types.SimpleNamespace(
        index_k_with_scale_buffer=None,
        index_k_payload_buffer=[FakeTensor(23)],
        index_k_scale_buffer=[FakeTensor(7)],
    )
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.c4_indexer_kv_pool"] == 30
    pool.c4_indexer_kv_pool._kvcached_managed = True
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.c4_indexer_kv_pool"] == 0


def test_request_window_and_ratio_maps_count_only_native_storage(monkeypatch):
    _, patches, _ = _load_sglang_modules(monkeypatch)
    c4 = types.SimpleNamespace(kv_buffer=[FakeTensor(19)])
    index = types.SimpleNamespace(index_k_with_scale_buffer=[FakeTensor(7)])
    pool = types.SimpleNamespace(
        request_window_memory=FakeTensor(31), c4_kv_pool=c4, c4_indexer_kv_pool=index,
        kv_pools={1: types.SimpleNamespace(kv_buffer=[FakeTensor(11)]), 4: c4},
        index_pools={2: types.SimpleNamespace(index_k_payload_buffer=[FakeTensor(5)],
                                              index_k_scale_buffer=[FakeTensor(2)]), 4: index},
    )
    sizes = patches._collect_dsv4_runtime_reservations(pool)
    assert {name: size for name, size in sizes.items() if size} == {
        "dsv4.request_window_memory": 31, "dsv4.c1_kv_pool": 11, "dsv4.c4_kv_pool": 19,
        "dsv4.c2_indexer_kv_pool": 7, "dsv4.c4_indexer_kv_pool": 7,
    }
    pool.kv_pools[1]._kvcached_managed = True
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.c1_kv_pool"] == 0


def test_request_window_counts_state_tags_and_lazily_allocated_workspace(monkeypatch):
    _, patches, _ = _load_sglang_modules(monkeypatch)
    window = types.SimpleNamespace(state=types.SimpleNamespace(kv_buffer=[FakeTensor(17)]),
                                   tags=FakeTensor(11), workspace=None)
    pool = types.SimpleNamespace(request_window=window)
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.request_window_memory"] == 28
    window.workspace = types.SimpleNamespace(kv_buffer=[FakeTensor(3)])
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.request_window_memory"] == 31
    pool.request_window_memory = FakeTensor(31)
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.request_window_memory"] == 31


@pytest.mark.parametrize("split_rope", [False, True])
def test_unified_fp8_rope_buffers_are_counted_unless_managed(monkeypatch, split_rope):
    _, patches, _ = _load_sglang_modules(monkeypatch)
    pool = PoolOwner()
    pool.unified_kv_pool = types.SimpleNamespace(
        kv_buffer=[FakeTensor(5), FakeTensor(7)],
        kv_buffer_rope=[FakeTensor(24) if split_rope else None],
    )
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.unified_kv_pool"] == (
        12 + (24 if split_rope else 0))
    pool.unified_kv_pool._kvcached_managed = True
    assert patches._collect_dsv4_runtime_reservations(pool)["dsv4.unified_kv_pool"] == 0


def _load_sglang_modules(monkeypatch):
    runtime_reservations.clear_runtime_owned_reservations(integration="sglang")
    torch_mock = mock.MagicMock()
    torch_mock.__version__ = "2.6.0"
    torch_mock.cuda.is_available.return_value = True
    torch_mock.cuda.current_device.return_value = 0
    torch_mock.device.side_effect = lambda device: types.SimpleNamespace(
        index=int(device.split(":")[1]) if ":" in device else None)
    torch_mock.cuda.get_device_properties.return_value = types.SimpleNamespace(
        total_memory=64 * 1024 * 1024
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mock)
    monkeypatch.setitem(sys.modules, "torch.cuda", torch_mock.cuda)
    monkeypatch.setitem(sys.modules, "posix_ipc", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())

    import kvcached.integration.sglang as package

    # Do not replace exception classes in modules held by other test files.
    loaded = []
    for name in ("interfaces", "patches"):
        original = importlib.import_module(f"{package.__name__}.{name}")
        spec = importlib.util.spec_from_file_location(original.__name__, original.__file__)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, original.__name__, module)
        monkeypatch.setattr(package, name, module)
        spec.loader.exec_module(module)
        loaded.append(module)
    interfaces, patches = loaded
    return interfaces, patches, torch_mock


def test_dsv4_runtime_reservation_patch_registers_per_pool_breakdown(monkeypatch):
    interfaces, patches, _torch_mock = _load_sglang_modules(monkeypatch)
    fake_mod: Any = types.SimpleNamespace()
    registrations: list[tuple[str, str, int]] = []

    class DeepSeekV4TokenToKVPool:
        def __init__(self):
            self.device = "cuda:0"
            self.unified_kv_pool = types.SimpleNamespace(
                kv_buffer=[FakeTensor(5), FakeTensor(7)]
            )
            self.swa_kv_pool = types.SimpleNamespace(
                kv_buffer=[FakeTensor(11), FakeTensor(13)],
                _kvcached_managed=True,
            )
            self.c4_kv_pool = types.SimpleNamespace(kv_buffer=[FakeTensor(17)])
            self.c128_kv_pool = types.SimpleNamespace(kv_buffer=[FakeTensor(19)])
            self.c4_indexer_kv_pool = types.SimpleNamespace(
                index_k_with_scale_buffer=[FakeTensor(23)]
            )
            self.compress_state_pools = [
                types.SimpleNamespace(
                    kv_score_buffer=types.SimpleNamespace(kv_score=FakeTensor(29))
                ),
                types.SimpleNamespace(
                    kv_score_buffer=types.SimpleNamespace(kv_score=FakeTensor(37)),
                    _kvcached_managed=True,
                ),
                None,
            ]
            self.indexer_compress_state_pools = [
                types.SimpleNamespace(
                    kv_score_buffer=types.SimpleNamespace(kv_score=FakeTensor(31))
                )
            ]

    fake_mod.DeepSeekV4TokenToKVPool = DeepSeekV4TokenToKVPool
    monkeypatch.setattr(
        patches.DeepSeekV4RuntimeReservationPatch,
        "initialize_version_info",
        lambda self: True,
    )
    monkeypatch.setattr(
        interfaces,
        "register_runtime_owned_reservation",
        lambda device, pool, num_bytes, *, owner: registrations.append((device, pool, num_bytes)),
    )

    patch = patches.DeepSeekV4RuntimeReservationPatch()
    assert patch.apply(fake_mod)

    pool: Any = fake_mod.DeepSeekV4TokenToKVPool()

    assert registrations == [
        ("cuda:0", "dsv4.unified_kv_pool", 12),
        ("cuda:0", "dsv4.swa_kv_pool", 0),
        ("cuda:0", "dsv4.c4_kv_pool", 17),
        ("cuda:0", "dsv4.c128_kv_pool", 19),
        ("cuda:0", "dsv4.c4_indexer_kv_pool", 23),
        ("cuda:0", "dsv4.compress_state_pools", 29),
        ("cuda:0", "dsv4.indexer_compress_state_pools", 31),
    ]
    assert pool._kvcached_runtime_reservation_breakdown == {
        "dsv4.unified_kv_pool": 12,
        "dsv4.swa_kv_pool": 0,
        "dsv4.c4_kv_pool": 17,
        "dsv4.c128_kv_pool": 19,
        "dsv4.c4_indexer_kv_pool": 23,
        "dsv4.compress_state_pools": 29,
        "dsv4.indexer_compress_state_pools": 31,
    }


def test_dsv4_runtime_reservation_patch_is_automatic(monkeypatch):
    interfaces, patches, _torch_mock = _load_sglang_modules(monkeypatch)
    fake_mod: Any = types.SimpleNamespace()
    registrations: list[tuple[str, str, int]] = []

    class DeepSeekV4TokenToKVPool:
        def __init__(self):
            self.device = "cuda:0"
            self.swa_kv_pool = types.SimpleNamespace(kv_buffer=[FakeTensor(7)])

    fake_mod.DeepSeekV4TokenToKVPool = DeepSeekV4TokenToKVPool
    monkeypatch.setattr(
        patches.DeepSeekV4RuntimeReservationPatch,
        "initialize_version_info",
        lambda self: True,
    )
    monkeypatch.setattr(
        interfaces,
        "register_runtime_owned_reservation",
        lambda device, pool, num_bytes, *, owner: registrations.append(
            (device, pool, num_bytes)
        ),
    )

    patch = patches.DeepSeekV4RuntimeReservationPatch()
    assert patch.apply(fake_mod)

    pool: Any = fake_mod.DeepSeekV4TokenToKVPool()
    assert ("cuda:0", "dsv4.swa_kv_pool", 7) in registrations
    assert pool._kvcached_runtime_reservation_breakdown["dsv4.swa_kv_pool"] == 7


def test_zero_reservation_clears_stale_pool_value(monkeypatch):
    interfaces, _patches, _torch_mock = _load_sglang_modules(monkeypatch)
    owner = PoolOwner()
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.swa_kv_pool", 4096, owner=owner
    )
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.c4_kv_pool", 8192, owner=owner
    )
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.swa_kv_pool", 0, owner=owner
    )

    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {
        "dsv4.c4_kv_pool": 8192
    }


@pytest.mark.parametrize("device", ["cuda:0", "cuda"])
def test_sglang_alloc_kv_cache_subtracts_runtime_owned_reservations(monkeypatch, device):
    interfaces, _patches, torch_mock = _load_sglang_modules(monkeypatch)
    page_size = interfaces.PAGE_SIZE
    captured: dict[str, Any] = {}

    torch_mock.cuda.get_device_properties.return_value = types.SimpleNamespace(
        total_memory=16 * page_size
    )

    def fake_create_kv_tensors(mem_size, *args, **kwargs):
        captured["mem_size"] = mem_size
        return [FakeTensor()]

    monkeypatch.setattr(interfaces, "create_kv_tensors", fake_create_kv_tensors)
    monkeypatch.setattr(interfaces, "_kvcached_initialized", True)
    monkeypatch.setattr(interfaces, "_contiguous_layout", False)
    owner = PoolOwner()
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.swa_kv_pool", 3 * page_size, owner=owner
    )
    # General reports do not opt unrelated memory into the DSV4 budget rule.
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "workspace", 4 * page_size, owner=owner
    )

    interfaces.alloc_kv_cache(
        kvcache_shape=(1, 1, 1),
        dtype=types.SimpleNamespace(itemsize=1),
        device=device,
        num_layers=1,
        page_size=1,
        attention_type="MLA",
    )

    # MLA allocations are aligned to 2 * PAGE_SIZE.  (16P - 3P) rounds down to 12P.
    assert captured["mem_size"] == 12 * page_size


@pytest.mark.parametrize("device", ["cuda", "hip"])
def test_dsv4_adapter_resolves_the_runtime_device_before_reporting(monkeypatch, device):
    interfaces, patches, _ = _load_sglang_modules(monkeypatch)
    owner = PoolOwner()
    owner.device = device
    patches._register_dsv4_runtime_reservations(owner, {"dsv4.swa_kv_pool": 1024})
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 1024
    snapshot, = interfaces.runtime_reservation_snapshot_dicts()
    assert snapshot["integration"] == "sglang"
    assert snapshot["device"] == "cuda:0"
    assert snapshot["num_bytes"] == 1024


def test_sglang_shutdown_clears_runtime_owned_reservations(monkeypatch):
    interfaces, _patches, _torch_mock = _load_sglang_modules(monkeypatch)
    owner = PoolOwner()
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.swa_kv_pool", 4096, owner=owner
    )

    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 4096

    assert interfaces.shutdown_kvcached() is True

    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 0


def test_sglang_shutdown_preserves_reservations_until_listener_stops(monkeypatch):
    interfaces, _patches, _torch_mock = _load_sglang_modules(monkeypatch)
    monkeypatch.setattr(interfaces, "_kvcached_initialized", True)
    stop = mock.Mock(side_effect=[False, True])
    shutdown = mock.Mock()
    monkeypatch.setattr(interfaces, "stop_worker_listener_threads", stop)
    monkeypatch.setattr(interfaces, "_shutdown_kvcached_impl", shutdown)
    owner = PoolOwner()
    interfaces.register_runtime_owned_reservation(
        "cuda:0", "dsv4.swa_kv_pool", 4096, owner=owner
    )

    assert interfaces.shutdown_kvcached() is False
    assert interfaces._kvcached_initialized
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 4096
    shutdown.assert_not_called()

    assert interfaces.shutdown_kvcached() is True
    assert not interfaces._kvcached_initialized
    assert interfaces.get_runtime_owned_reservation_bytes("cuda:0") == 0
    shutdown.assert_called_once_with()


_POOL_BYTES = {
    "unified_kv_pool": 12,
    "swa_kv_pool": 24,
    "c4_kv_pool": 17,
    "c128_kv_pool": 19,
    "c4_indexer_kv_pool": 30,
    "compress_state_pools": 29,
    "indexer_compress_state_pools": 31,
}


def _make_ownership_contract_module(shared_allocator):
    class DeepSeekV4TokenToKVPool:
        def __init__(self, managed=None, failure=None):
            self.device = "cuda:0"
            for field, num_bytes in _POOL_BYTES.items():
                # An allocator handle is not evidence that this storage is
                # managed: target and draft may share IDs but own buffers.
                pool = types.SimpleNamespace(kvcached_allocator=shared_allocator)
                if field == "c4_indexer_kv_pool":
                    pool.index_k_payload_buffer = [FakeTensor(23)]
                    pool.index_k_scale_buffer = [FakeTensor(7)]
                elif field.endswith("state_pools"):
                    pool.kv_score_buffer = types.SimpleNamespace(
                        kv_score=FakeTensor(num_bytes))
                elif field == "unified_kv_pool":
                    pool.kv_buffer = [FakeTensor(5)]
                    pool.kv_buffer_rope = [FakeTensor(7)]
                else:
                    pool.kv_buffer = [FakeTensor(num_bytes)]
                if field == managed:
                    pool._kvcached_managed = True
                setattr(self, field, [pool] if field.endswith("state_pools") else pool)
            if failure is not None:
                raise failure

    return types.SimpleNamespace(DeepSeekV4TokenToKVPool=DeepSeekV4TokenToKVPool)


@pytest.mark.parametrize("managed_pool", _POOL_BYTES)
def test_mixed_storage_ownership_keeps_shared_allocator_owners_independent(
    monkeypatch, managed_pool
):
    interfaces, patches, _ = _load_sglang_modules(monkeypatch)
    module = _make_ownership_contract_module(shared_allocator=object())
    monkeypatch.setattr(patches.DeepSeekV4RuntimeReservationPatch,
                        "initialize_version_info", lambda self: True)
    assert patches.DeepSeekV4RuntimeReservationPatch().apply(module)

    target = module.DeepSeekV4TokenToKVPool(managed=managed_pool)
    draft = module.DeepSeekV4TokenToKVPool()
    expected = {f"dsv4.{field}": size * (1 if field == managed_pool else 2)
                for field, size in _POOL_BYTES.items()}
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == expected
    snapshots = {row["pool_name"]: row for row in
                 interfaces.runtime_reservation_snapshot_dicts()}
    assert {name: row["owner_count"] for name, row in snapshots.items()} == {
        f"dsv4.{field}": 1 if field == managed_pool else 2 for field in _POOL_BYTES
    }

    # Destroying target must not remove the shared-ID draft's native storage.
    del target
    gc.collect()
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {
        f"dsv4.{field}": size for field, size in _POOL_BYTES.items()
    }
    del draft
    gc.collect()
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {}


@pytest.mark.parametrize("managed_pool", [None, "swa_kv_pool"])
def test_failed_pool_construction_does_not_publish_or_clear_reservations(
    monkeypatch, managed_pool
):
    interfaces, patches, _ = _load_sglang_modules(monkeypatch)
    module = _make_ownership_contract_module(shared_allocator=object())
    monkeypatch.setattr(patches.DeepSeekV4RuntimeReservationPatch,
                        "initialize_version_info", lambda self: True)
    assert patches.DeepSeekV4RuntimeReservationPatch().apply(module)
    live = module.DeepSeekV4TokenToKVPool()
    before = interfaces.runtime_reservation_snapshot_dicts()
    failure = RuntimeError("pool construction failed after creating buffers")
    with pytest.raises(RuntimeError) as caught:
        module.DeepSeekV4TokenToKVPool(managed=managed_pool, failure=failure)
    assert caught.value is failure
    assert interfaces.runtime_reservation_snapshot_dicts() == before
    del live
    gc.collect()
    assert interfaces.get_runtime_owned_reservation_breakdown("cuda:0") == {}
