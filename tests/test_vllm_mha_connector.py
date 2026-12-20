# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Check the experimental connector without installing a patched vLLM."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from kvcached.integration import vllm as integration
from kvcached.integration.vllm import model_runner_v2


@pytest.fixture
def adapter(monkeypatch):
    base = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")
    monkeypatch.setattr(base, "KVConnectorBase_V1", object, raising=False)
    monkeypatch.setattr(base, "KVConnectorMetadata", object, raising=False)
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setattr(integration, "interfaces", SimpleNamespace(init_kvcached=None), raising=False)
    path = Path(model_runner_v2.__file__).with_name("mha_connector.py")
    spec = spec_from_file_location("test_connector", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_claim_keeps_live_ids_on_miss_and_only_maps_missing_ids(adapter):
    manager = Mock(null_block=[0])
    backing = adapter.PhysicalBacking(manager)
    assert backing.claim([0])
    manager.wait_ready.assert_called_once_with()
    manager.alloc_exact.assert_not_called()
    manager.alloc_exact.side_effect = [[7], None, [2, 5]]
    assert backing.claim([7])
    assert not backing.claim([2, 7, 5])
    assert backing.mapped == {7}
    manager.alloc_exact.assert_called_with([2, 5])
    assert backing.claim([2, 7, 5])
    assert backing.claim([7])
    backing.release([2, 5])
    manager.free.assert_called_once_with([2, 5])
    backing.reset()
    manager.free.assert_called_with([7])
    assert not backing.mapped


def test_missing_hooks_and_wrong_padding_id_fail_closed(adapter):
    with pytest.raises(RuntimeError, match="backing hook"):
        adapter.MHAConnector.bind_gpu_block_pool(None, object())
    with pytest.raises(RuntimeError, match="allocation scope"):
        with adapter.BufferScope():
            pass
    with pytest.raises(RuntimeError, match="padding ID"):
        adapter.PhysicalBacking(Mock(null_block=[3])).claim([0])


def test_scope_forwards_native_byte_request(adapter, monkeypatch):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: "BLNHC"),
        scheduler_config=SimpleNamespace(async_scheduling=True),
    )
    init = Mock()
    allocate = Mock(return_value="packed")
    monkeypatch.setattr(adapter.kvi, "init_kvcached", init)
    monkeypatch.setattr(adapter, "_allocate_packed_buffer", allocate)
    with adapter.BufferScope() as scope:
        callback = scope.kv_buffer_allocator("plan", "cuda", [16], config)
        assert callback(512) == "packed"
    init.assert_called_once_with(is_worker=True, device="cuda", async_sched=True)
    allocate.assert_called_once_with("plan", "cuda", "BLNHC", [16], 512)


def test_unused_allocator_is_not_a_successful_allocation(adapter, monkeypatch):
    config = Mock()
    monkeypatch.setattr(adapter.kvi, "init_kvcached", Mock())
    with pytest.raises(RuntimeError, match="allocation scope"):
        with adapter.BufferScope() as scope:
            scope.kv_buffer_allocator("plan", "cuda", [16], config)


def test_native_ids_require_whole_blocks_and_a_backed_tail(adapter, monkeypatch):
    geometry = SimpleNamespace(physical_page_size=2**21, page_bytes=96 * 1024)
    monkeypatch.setattr(adapter, "cache_geometry", lambda _: geometry)
    create = Mock()
    monkeypatch.setattr(adapter, "create_cache_manager", create)
    connector = SimpleNamespace(_kv_cache_config=object())
    pool = Mock(num_gpu_blocks=65)
    with pytest.raises(ValueError, match="divide"):
        adapter.MHAConnector.bind_gpu_block_pool(connector, pool)
    create.assert_not_called()
    pool.bind_backing.assert_not_called()
    geometry.page_bytes = 32 * 1024
    adapter.MHAConnector.bind_gpu_block_pool(connector, pool)
    create.assert_called_once_with(128, geometry)
    assert pool.num_gpu_blocks == 65
    assert pool.kv_cache_manager is create.return_value
