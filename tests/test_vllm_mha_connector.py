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


@pytest.mark.parametrize("version", ["0.33.0", "0.34.0rc1", "0.36.0rc1", "0.36.1"])
def test_untested_versions_cannot_use_the_experimental_entry(adapter, monkeypatch, version):
    monkeypatch.setattr(adapter, "version", lambda _: version)
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "native_block_plan", lambda _: ((object, 16),))
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1))
    with pytest.raises(ValueError, match="vLLM"):
        adapter.MHAConnector(config, None, SimpleNamespace(kv_cache_groups=[object()]))


def test_unified_plan_binds_only_matching_worker_geometry(adapter, monkeypatch):
    from kvcached.integration.vllm import mha_offload
    from kvcached.utils import KVCachedConfigError

    monkeypatch.setattr(adapter, "version", lambda _: "0.36.0+cu132")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", True)
    monkeypatch.setattr(adapter, "native_block_plan", lambda _: ((object, 16),))
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1))
    plan = SimpleNamespace(kv_cache_groups=[object()], kv_cache_tensors=[], num_blocks=65)
    connector = adapter.MHAConnector(config, None, plan)
    pool = SimpleNamespace(num_gpu_blocks=65, null_block=SimpleNamespace(block_id=0))
    native = SimpleNamespace(block_pool=pool)
    create = Mock()
    monkeypatch.setitem(sys.modules, "kvcached.integration.vllm.mha_connector", adapter)
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(connector=connector, kv_cache_manager=native),
        vllm_config=SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector="MHAConnector")),
    )
    with pytest.raises(KVCachedConfigError, match="bound MHA"):
        mha_offload.install_offload_copy_pins(engine, None)
    monkeypatch.setattr(adapter, "create_cache_manager", create)
    with pytest.raises(RuntimeError, match="reserve_backing"):
        connector.bind_kv_cache_manager(native)
    native.reserve_backing = None
    geometry = SimpleNamespace(physical_page_size=2**21, page_bytes=32 * 1024)
    for count, workers, layout in [(65, 1, None), (65, 0, geometry), (65, 2, geometry), (64, 1, geometry)]:
        plan.num_blocks = count
        plan._kvcached_native_workers = workers
        plan._kvcached_geometry = layout
        with pytest.raises(ValueError, match="matching single-worker"):
            connector.bind_kv_cache_manager(native)
        assert native.reserve_backing is None
        create.assert_not_called()

    plan.num_blocks = 65
    create.return_value.null_block = [0]
    create.return_value.available_size.return_value = 64
    connector.bind_kv_cache_manager(native)
    create.assert_called_once_with(128, geometry)
    assert pool.num_gpu_blocks == 65
    assert pool.kv_cache_manager.fixed_capacity is True
    assert callable(native.reserve_backing)
    assert not mha_offload.install_offload_copy_pins(engine, pool.kv_cache_manager)
    with pytest.raises(KVCachedConfigError, match="bound MHA"):
        mha_offload.install_offload_copy_pins(engine, object())
    native.reserve_backing = adapter.PhysicalBacking(pool.kv_cache_manager).reserve
    with pytest.raises(KVCachedConfigError, match="bound MHA"):
        mha_offload.install_offload_copy_pins(engine, pool.kv_cache_manager)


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


def test_sustained_pressure_is_bounded_even_with_resident_hits(adapter, monkeypatch):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(adapter, "time", SimpleNamespace(monotonic=clock))
    manager = Mock()
    manager.alloc_exact.side_effect = [None, [1], None, None, None, None, None]
    provider = adapter.PhysicalBacking(manager)
    assert provider.reserve((1,)) is None
    clock.return_value = 1.0
    provider.reserve((1,)).commit()
    # The failed request is cancelled. After an idle window the native
    # queue may present the same uncommitted ID to a different request.
    assert provider.reserve((1, 65)) is None
    clock.return_value = 20.0
    assert provider.reserve((1, 65)) is None
    clock.return_value += adapter._BACKING_STALL_SECONDS - 1
    assert provider.reserve((1, 65)) is None
    provider.reserve((1,)).commit()
    clock.return_value += 1
    assert provider.reserve((66,)) is None
    with pytest.raises(TimeoutError, match="without progress"):
        provider.reserve((1, 65))
    assert provider.mapped == {1}
    manager.free.assert_not_called()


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
    connector._kv_cache_config = SimpleNamespace(kv_cache_tensors=[object()])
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
    manager.available_size.return_value = 63
    with pytest.raises(RuntimeError, match="full native block pool"):
        connector.bind_kv_cache_manager(native)
    assert native.reserve_backing is None
    assert not hasattr(pool, "kv_cache_manager")

    create.reset_mock()
    manager.available_size.return_value = 64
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


@pytest.fixture
def metrics(adapter, monkeypatch):
    # Run without a vLLM installation, as for the connector fixture.
    path = "vllm.distributed.kv_transfer.kv_connector.v1"
    monkeypatch.setitem(sys.modules, path + ".metrics", SimpleNamespace(
        KVConnectorStats=SimpleNamespace, KVConnectorPromMetrics=object))
    monkeypatch.setitem(sys.modules, path + ".multi_connector", SimpleNamespace(
        MultiConnector=type("MultiConnector", (), {}), MultiKVConnectorStats=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", SimpleNamespace(EngineCoreOutputs=SimpleNamespace))
    name = "kvcached.integration.vllm.mha_metrics"
    spec = spec_from_file_location(name, Path(adapter.__file__).with_name("mha_metrics.py"))
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_explicit_mha_keeps_the_native_offload_budget(monkeypatch):
    from kvcached.integration.vllm import mha_offload
    from kvcached.utils import KVCachedConfigError

    class Config:
        def __init__(self):
            self.cache_config = SimpleNamespace(kv_offloading_size=None)
            self.backend = "SimpleCPUOffloadConnector"

        def _resolve_extensible_kv_cache(self):
            pass

        def _post_init_kv_transfer_config(self):
            if self.cache_config.kv_offloading_size is not None:
                self.kv_transfer_config = SimpleNamespace(
                    kv_connector=self.backend, kv_role="kv_both",
                    kv_connector_extra_config={"cpu_bytes_to_use": 4 << 30})

    module = SimpleNamespace(KVCacheAccess=SimpleNamespace(IN_PROCESS=1))
    monkeypatch.setitem(sys.modules, "vllm.config.kv_transfer", module)
    monkeypatch.setattr(model_runner_v2, "enable_kvcached", lambda: True)
    patch = model_runner_v2.ExtensibleKVConfigPatch()
    patch.compose_offload = mha_offload.compose_offload
    assert patch.apply(SimpleNamespace(VllmConfig=Config))
    original = SimpleNamespace(
        kv_connector="MHAConnector", kv_connector_module_path=mha_offload._MHA_MODULE,
        kv_role="kv_both", kv_connector_extra_config={}, engine_id="engine",
        uses_custom_mem_pool=lambda: False, kv_cache_access=lambda: 1)
    config = Config()
    config.kv_transfer_config = original
    config._post_init_kv_transfer_config()
    assert config.kv_transfer_config is original
    config.cache_config.kv_offloading_size = 4
    with pytest.raises(KVCachedConfigError):
        config._post_init_kv_transfer_config()
    assert config.kv_transfer_config is original
    config.backend = "OffloadingConnector"
    config._post_init_kv_transfer_config()
    multi = config.kv_transfer_config
    assert multi.engine_id == "engine" and multi.kv_connector_module_path is None
    assert multi.kv_connector == "MultiConnector" and original.kv_connector == "MHAConnector"
    children = multi.kv_connector_extra_config["connectors"]
    assert [c["kv_connector"] for c in children] == ["MHAConnector", "OffloadingConnector"]
    assert children[1]["kv_connector_extra_config"] == {"cpu_bytes_to_use": 4 << 30}


def test_only_the_scheduler_samples_the_native_pool(adapter, metrics, monkeypatch):
    connector = object.__new__(adapter.MHAConnector)
    connector._kv_cache_manager = None
    assert connector.get_kv_connector_stats() is None
    pool = SimpleNamespace(num_gpu_blocks=65, get_num_free_blocks=lambda: 61,
                           kv_cache_manager=SimpleNamespace(num_blocks=128))
    connector._kv_cache_manager = SimpleNamespace(block_pool=pool)
    connector._next_sample = 0
    sample = SimpleNamespace(mapped_bytes=2048, reserved_mapped_bytes=0, inuse_pages=1, reserved_pages=0)
    snapshot = Mock(side_effect=[RuntimeError("unavailable"), sample])
    monkeypatch.setattr(metrics, "build_kv_cache_pool_snapshot", snapshot)
    monkeypatch.setattr(adapter, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0.5, 1])))
    assert connector.get_kv_connector_stats() is None
    assert connector.get_kv_connector_stats() is None
    assert snapshot.call_count == 1
    result = connector.get_kv_connector_stats()
    assert result.data["logical_blocks"] == 65
    assert result.data["free_blocks"] == 61
    assert result.data["mapped_bytes"] == 2048
    latest = connector.build_kv_connector_stats({"mapped_bytes": 0})
    assert result.aggregate(latest).reduce() == {"mapped_bytes": 0}
    result.reset()
    assert result.is_empty() and not latest.is_empty()


@pytest.mark.parametrize("flag", ["log_stats", "collect_stats"])
def test_idle_refresh_uses_only_the_backing_snapshot(metrics, monkeypatch, flag):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

    connector = MultiConnector()
    connector.get_kv_connector_stats = Mock(side_effect=AssertionError("would drain offload stats"))
    scheduler = SimpleNamespace(connector=connector, kv_cache_manager=SimpleNamespace(block_pool=object()),
                                has_requests=lambda: False, make_stats=SimpleNamespace)
    engine = SimpleNamespace(scheduler=scheduler, batch_queue=[], output_queue=Mock())
    sample = metrics.MHAStats(data={"mapped_bytes": 0})
    collect = Mock(return_value=sample)
    monkeypatch.setattr(metrics, "sample_pool", collect)
    setattr(scheduler, flag, False)
    metrics.publish_idle_stats(engine)
    setattr(scheduler, flag, True)
    engine.batch_queue.append(object())
    metrics.publish_idle_stats(engine)
    collect.assert_not_called()
    engine.batch_queue.clear()
    metrics.publish_idle_stats(engine)
    engine.output_queue.put_nowait.assert_called_once()
    index, output = engine.output_queue.put_nowait.call_args.args[0]
    assert index == 0
    assert output.scheduler_stats.kv_connector_stats.data == {"MHAConnector": sample}
