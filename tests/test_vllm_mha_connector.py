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

    class ConnectorBase:
        def __init__(self, config, role, cache):
            self._kv_cache_config = cache

        def bind_kv_cache_manager(self, manager):
            self._kv_cache_manager = manager

    monkeypatch.setattr(base, "KVConnectorBase_V1", ConnectorBase, raising=False)
    monkeypatch.setattr(base, "KVConnectorMetadata", object, raising=False)
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setattr(integration, "interfaces", SimpleNamespace(init_kvcached=None), raising=False)
    path = Path(model_runner_v2.__file__).with_name("mha_connector.py")
    spec = spec_from_file_location("test_connector", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("version", ["0.33.0", "0.34.0rc1", "0.36.0"])
def test_untested_versions_cannot_use_the_experimental_entry(adapter, monkeypatch, version):
    monkeypatch.setattr(adapter, "version", lambda _: version)
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "native_block_plan", lambda _: ((object, 16),))
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1))
    with pytest.raises(ValueError, match="vLLM"):
        adapter.MHAConnector(config, None, SimpleNamespace(kv_cache_groups=[object()]))


def test_miss_and_abort_preserve_resident_blocks(adapter):
    manager = Mock()
    provider = adapter.PhysicalBacking(manager)
    manager.alloc_exact.side_effect = [[7], None, [2, 5], [2, 5]]
    provider.reserve((7,)).commit()
    assert provider.reserve((2, 7, 5)) is None
    assert provider.mapped == {7}
    manager.alloc_exact.assert_called_with([2, 5])
    manager.free.assert_not_called()

    ticket = provider.reserve((2, 7, 5))
    ticket.abort(may_be_live=False)
    ticket.abort(may_be_live=False)
    manager.free.assert_called_once_with([2, 5])
    assert provider.mapped == {7}
    provider.reserve((2, 7, 5)).commit()
    assert provider.mapped == {2, 5, 7}


def test_native_failure_quarantines_backing(adapter):
    manager = Mock()
    manager.alloc_exact.return_value = [1]
    provider = adapter.PhysicalBacking(manager)
    ticket = provider.reserve((1,))
    ticket.commit()
    ticket.abort(may_be_live=True)
    ticket.abort(may_be_live=False)
    manager.free.assert_not_called()
    with pytest.raises(RuntimeError, match="Cannot reuse"):
        provider.reserve((1,))


def test_missing_or_occupied_hooks_fail_closed(adapter):
    connector = object.__new__(adapter.MHAConnector)
    with pytest.raises(RuntimeError, match="reserve_backing"):
        connector.bind_kv_cache_manager(object())
    with pytest.raises(RuntimeError, match="already"):
        connector.bind_kv_cache_manager(SimpleNamespace(reserve_backing=Mock()))
    with pytest.raises(RuntimeError, match="allocation scope"):
        with adapter.BufferScope():
            pass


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
    connector = object.__new__(adapter.MHAConnector)
    connector._kv_cache_config = object()
    pool = SimpleNamespace(num_gpu_blocks=65, null_block=SimpleNamespace(block_id=0))
    native = SimpleNamespace(block_pool=pool, reserve_backing=None)
    with pytest.raises(ValueError, match="divide"):
        connector.bind_kv_cache_manager(native)
    create.assert_not_called()
    geometry.page_bytes = 32 * 1024
    manager = create.return_value
    manager.null_block = [3]
    with pytest.raises(RuntimeError, match="padding ID"):
        connector.bind_kv_cache_manager(native)
    assert native.reserve_backing is None

    create.reset_mock()
    manager.null_block = [0]
    native = SimpleNamespace(block_pool=pool, reserve_backing=None)
    connector.bind_kv_cache_manager(native)
    assert callable(native.reserve_backing)
    create.assert_called_once_with(128, geometry)
    manager.wait_ready.assert_called_once_with()
    assert pool.num_gpu_blocks == 65
    assert pool.kv_cache_manager is manager

    # Reusing a resident ID does not allocate its backing a second time.
    manager.alloc_exact.side_effect = [[1], [2]]
    native.reserve_backing((1,)).commit()
    native.reserve_backing((2,)).commit()
    native.reserve_backing((1, 2)).commit()
    assert manager.alloc_exact.call_count == 2
    manager.alloc_exact.assert_called_with([2])
    manager.free.assert_not_called()
