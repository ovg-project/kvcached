# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import sys
import types
from typing import Any
from unittest import mock

import pytest


@pytest.fixture
def vllm_modules(monkeypatch):
    torch = mock.MagicMock()
    torch.__version__ = "2.6.0"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.cuda", torch.cuda)
    monkeypatch.setitem(sys.modules, "torch.utils", torch.utils)
    monkeypatch.setitem(
        sys.modules, "torch.utils.cpp_extension", torch.utils.cpp_extension
    )
    monkeypatch.setitem(sys.modules, "posix_ipc", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())
    monkeypatch.delitem(
        sys.modules, "kvcached.integration.vllm.interfaces", raising=False
    )
    monkeypatch.delitem(
        sys.modules, "kvcached.integration.vllm.patches", raising=False
    )

    interfaces: Any = importlib.import_module(
        "kvcached.integration.vllm.interfaces"
    )
    patches: Any = importlib.import_module("kvcached.integration.vllm.patches")
    return interfaces, patches



def test_hash_granularity_preserves_native_value(vllm_modules):
    _, patches = vllm_modules
    assert patches._get_native_hash_block_size(types.SimpleNamespace(hash_block_size=4)) == 4


@pytest.mark.parametrize("value", [None, 0, -4, "4"])
def test_invalid_native_hash_granularity(vllm_modules, value):
    _, patches = vllm_modules
    with pytest.raises(RuntimeError, match="positive integer"):
        patches._get_native_hash_block_size(types.SimpleNamespace(hash_block_size=value))


def test_missing_native_pool(vllm_modules):
    _, patches = vllm_modules
    with pytest.raises(RuntimeError, match="missing its native BlockPool"):
        patches._get_native_hash_block_size(None)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("version", ["0.20.0", "0.28.0"])
def test_coordinator_missing_hash_field_fails_before_initialization(
    monkeypatch, vllm_modules, enabled, version,
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: enabled)
    monkeypatch.setattr(patches, "_validate_kv_cache_groups", lambda cfg: None)
    monkeypatch.setattr(patches, "_get_first_attention_group", lambda cfg: types.SimpleNamespace(
        kv_cache_spec=types.SimpleNamespace(block_size=16),
    ))
    monkeypatch.setattr(patches, "_infer_attention_type", lambda cfg: "MHA")
    monkeypatch.setattr(patches, "_get_kv_cache_params", lambda *args, **kwargs: (1024, 2))
    monkeypatch.setattr(patches, "_get_group_size", lambda cfg: 1)
    monkeypatch.setattr(interfaces, "get_world_size", lambda: 1)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    constructor = mock.Mock(return_value=types.SimpleNamespace(null_block=object()))
    pool_module = types.ModuleType("vllm.v1.core.block_pool")
    setattr(pool_module, "ElasticBlockPool", constructor)
    monkeypatch.setitem(sys.modules, pool_module.__name__, pool_module)
    native_pool = types.SimpleNamespace()

    class Coordinator:
        def __init__(self):
            self.block_pool = native_pool
            # An unrelated coordinator field must not conceal a broken pool.
            self.hash_block_size = 16
            self.enable_caching = True
            self.kv_cache_config = types.SimpleNamespace(num_blocks=8)
            self.single_type_managers = []

    patch = patches.KVCacheCoordinatorPatch()
    patch.detected_version = version
    assert patch.patch_coordinator(types.SimpleNamespace(KVCacheCoordinator=Coordinator))
    if enabled:
        with pytest.raises(RuntimeError, match="BlockPool.hash_block_size is missing"):
            Coordinator()
        initialize.assert_not_called()
        constructor.assert_not_called()
    else:
        assert Coordinator().block_pool is native_pool
        initialize.assert_not_called()
        constructor.assert_not_called()


def test_get_world_size_returns_engine_core_recorded_value(
    monkeypatch, vllm_modules
):
    interfaces, _ = vllm_modules
    monkeypatch.setattr(interfaces, "_kvcached_initialized", True)
    monkeypatch.setattr(interfaces, "_world_size", 4)

    assert interfaces.get_world_size() == 4


@pytest.mark.parametrize("device", [None, "cuda", "hip", "cpu:0"])
def test_model_runner_rejects_invalid_device_before_initializing(
    monkeypatch, vllm_modules, device
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    torch = sys.modules["torch"]
    torch.device.side_effect = lambda value: types.SimpleNamespace(
        type=value.split(":")[0],
        index=int(value.split(":")[1]) if ":" in value else None,
    )
    init = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", init)

    class Runner:
        def __init__(self):
            if device is not None:
                self.device = device

    assert patches.GPUModelRunnerPatch().patch_model_runner_init(Runner)
    with pytest.raises(ValueError, match="explicitly indexed worker GPU"):
        Runner()
    init.assert_not_called()
    torch.cuda.current_device.assert_not_called()


@pytest.mark.parametrize("device", ["cuda:3", "hip:3"])
def test_model_runner_passes_initialized_device(monkeypatch, vllm_modules, device):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    torch = sys.modules["torch"]
    torch.device.return_value = types.SimpleNamespace(type="cuda", index=3)
    init = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", init)

    class Runner:
        def __init__(self):
            self.device = device
            self.vllm_config = object()

    assert patches.GPUModelRunnerPatch().patch_model_runner_init(Runner)
    Runner()
    torch.device.assert_called_once_with("cuda:3")
    init.assert_called_once()
    assert init.call_args.kwargs["device"] == "cuda:3"
    torch.cuda.current_device.assert_not_called()


def test_get_world_size_rejects_uninitialized_state(monkeypatch, vllm_modules):
    interfaces, _ = vllm_modules
    monkeypatch.setattr(interfaces, "_kvcached_initialized", False)

    with pytest.raises(RuntimeError, match="kvcached is not initialized"):
        interfaces.get_world_size()


def test_engine_core_records_tp_world_size_before_original_init(
    monkeypatch, vllm_modules
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: True)
    init_kvcached = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", init_kvcached)

    def assert_kvcached_initialized_first(*args, **kwargs):
        init_kvcached.assert_called_once()

    original_init = mock.Mock(side_effect=assert_kvcached_initialized_first)
    engine_mod = types.ModuleType("mock_engine_mod")

    class FakeEngineCore:
        __init__ = original_init

    setattr(engine_mod, "EngineCore", FakeEngineCore)
    assert patches.EngineCorePatch().patch_engine_init(engine_mod)

    config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        )
    )
    engine_mod.EngineCore(config)

    init_kvcached.assert_called_once_with(
        tp_rank=0,
        world_size=4,
        pp_rank=0,
        is_worker=False,
        async_sched=True,
    )
    original_init.assert_called_once()


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("moe,ep", [(False, False), (True, False), (True, True)])
def test_dp_replica_binds_before_executor_start(monkeypatch, vllm_modules, tp, moe, ep):
    from kvcached import tp_ipc_util, utils

    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setenv("KVCACHED_PP_SIZE", "1")
    monkeypatch.setenv("KVCACHED_IPC_NAME", "engine")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "engine")
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", utils.get_tp_socket_dir())
    ns = types.SimpleNamespace
    platform = ns(logical_device_id_to_visible_device_id=lambda i: i + 2)
    monkeypatch.setitem(sys.modules, "vllm.platforms", ns(current_platform=platform))
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    parent = ns(data_parallel_rank=0, data_parallel_size_local=2,
                tensor_parallel_size=tp, pipeline_parallel_size=1)
    directories = patches._worker_socket_dirs(parent)
    owned = patches._owned_worker_paths(parent, directories)
    assert len(set(owned)) == 2 * tp
    seen: list[str] = []

    class EngineCore:
        def __init__(self, config):
            index = config.parallel_config.data_parallel_index
            name = "engine_dp1" if index else "engine"
            assert utils.DEFAULT_IPC_NAME == utils._obtain_default_ipc_name() == name
            assert initialize.call_args.kwargs["world_size"] == tp
            if index:
                assert initialize.call_args.kwargs["device"] == f"cuda:{tp + 2}"
            seen.extend(tp_ipc_util.get_worker_socket_path(rank) for rank in range(tp))

    patch = patches.EngineCorePatch()
    patch.detected_version = "0.35.0"
    assert patch.patch_engine_init(ns(EngineCore=EngineCore))
    for rank in range(2):
        config = ns(tensor_parallel_size=tp, pipeline_parallel_size=1,
                    data_parallel_size=2 if moe else 1,
                    data_parallel_rank=rank if moe else 0, data_parallel_index=rank,
                    get_local_gpu_index=lambda i, dp=rank: dp * tp + i,
                    enable_expert_parallel=ep)
        EngineCore(ns(parallel_config=config))
    assert seen == owned
    assert initialize.call_count == 2


def test_dp_long_instance_names_survive_spawn(monkeypatch, vllm_modules):
    from kvcached import utils

    _, patches = vllm_modules
    names = set()
    for base in ("a" * 63 + "b", "a" * 63 + "c"):
        for index in (1, 2):
            name = patches._replica_name(base, index)
            monkeypatch.setenv("KVCACHED_IPC_NAME", name)
            assert utils._obtain_default_ipc_name() == name
            names.add(name)
    assert len(names) == 4


def test_engine_core_propagates_kvcached_initialization_failure(
    monkeypatch, vllm_modules
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    init_error = RuntimeError("failed to record TP state")
    monkeypatch.setattr(
        interfaces, "init_kvcached", mock.Mock(side_effect=init_error)
    )

    original_init = mock.Mock(return_value=None)
    engine_mod = types.ModuleType("mock_engine_mod")

    class FakeEngineCore:
        __init__ = original_init

    setattr(engine_mod, "EngineCore", FakeEngineCore)
    assert patches.EngineCorePatch().patch_engine_init(engine_mod)

    config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        )
    )
    with pytest.raises(RuntimeError, match="failed to record TP state"):
        engine_mod.EngineCore(config)

    original_init.assert_not_called()


class FakeElasticBlockPool:
    def __init__(self, *args, **kwargs):
        self.null_block = object()
        self.kwargs = kwargs


@pytest.mark.parametrize("version,tp,pp,peer,expected", [
    ("0.33.0", 2, 1, "full", False),
    ("0.34.0", 2, 1, "full", True),
    ("0.34.0", 1, 2, "full", True),
    ("0.35.0", 4, 1, "full", True),
    ("0.35.0", 2, 2, "full", True),
    ("0.35.0", 2, 2, "missing", False),
    ("0.35.0", 2, 2, "special", False),
    ("0.36.0", 2, 2, "full", True),
    ("0.36.0", 2, 2, "special", False),
    ("0.36.0", 2, 2, "state", True),
    ("0.36.0", 2, 2, "different_order", False),
    ("0.36.0", 2, 2, "different_tokens", False),
    ("0.34.0", 1, 2, "different_tokens", False),
    ("0.34.0", 1, 1, "state", True),
    ("0.34.0", 2, 2, "window", True),
    ("0.35.0", 2, 2, "state", True),
    ("0.35.0", 1, 2, "different_order", False),
    ("0.34.0", 2, 1, "different_size", False),
    ("0.34.0", 1, 1, "custom", False),
    ("0.34.0", 1, 1, "collapsed", False),
])
def test_native_pool_requires_all_worker_plans(monkeypatch, vllm_modules, version, tp, pp, peer, expected):
    from kvcached.integration.vllm import model_runner_v2 as adapter

    interfaces, patches = vllm_modules
    ns = types.SimpleNamespace
    monkeypatch.setenv("KVCACHED_PP_SIZE", str(pp))
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(interfaces, "get_world_size", lambda: tp)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    monkeypatch.setitem(sys.modules, "vllm.v1.core", ns(kv_cache_planning=ns()))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.block_pool", ns(
        ElasticBlockPool=FakeElasticBlockPool,
        BlockPool=ns(touch=object(), free_blocks=object()),
    ))
    full, swa, mamba = (type(name, (), {}) for name in ("Full", "Window", "State"))
    classes = {"full": full, "window": swa, "state": mamba}
    monkeypatch.setattr(adapter, "native_block_plan", lambda groups: (
        tuple((classes[g.kind], g.size) for g in groups) if all(g.kind in classes for g in groups) else ()
    ))
    monkeypatch.setattr(adapter, "enable_kvcached", lambda: True)
    monkeypatch.setattr(adapter, "cache_geometry", lambda cfg: getattr(cfg, "_kvcached_geometry", None) or cfg.geometry)

    def worker(pools):
        groups = [ns(kind="full", size=16, prefix_cacheable=True)]
        if peer in ("window", "state", "different_order", "different_size", "custom"):
            groups.append(ns(kind="window" if peer == "window" else "state", size=16, prefix_cacheable=True))
        for group in groups:
            if version.startswith(("0.35.", "0.36.")):
                group.manager_config = object()
            else:
                group.kv_cache_spec = object()
        geometry = adapter.CacheGeometry(16, 96, pools, 256)
        return ns(kv_cache_groups=groups, num_blocks=16, geometry=geometry)

    plans = [worker(3 - stage) for stage in range(pp) for _ in range(tp)]
    if peer == "missing":
        plans.pop()
    elif peer == "special":
        plans[-1].kv_cache_groups[0].kind = "other"
    elif peer == "different_order":
        plans[-1].kv_cache_groups.reverse()
    elif peer == "different_size":
        plans[-1].kv_cache_groups[-1].size = 32
    elif peer == "different_tokens":
        plans[-1].geometry = adapter.CacheGeometry(8, 96, 2, 256)

    def scheduler_config(configs):
        result = ns(**vars(configs[0]))
        if peer == "collapsed":
            result.kv_cache_groups = [ns(kind="full", size=16, prefix_cacheable=True)]
        return result

    if peer == "collapsed":
        plans[0].kv_cache_groups[0].kind = "other"
    engine = ns(EngineCore=type("EngineCore", (), {}), generate_scheduler_kv_cache_config=scheduler_config)
    if version.startswith("0.36."):
        engine = ns(EngineCore=engine.EngineCore, plan_kv_cache=lambda *_: (
            ns(kv_cache_groups=plans[0].kv_cache_groups, num_blocks=16, kv_cache_tensors=[]), plans))
    engine_patch = patches.EngineCorePatch()
    engine_patch.detected_version = version
    assert engine_patch.patch_engine_init(engine)

    def schedule():
        if version.startswith("0.36."):
            return engine.plan_kv_cache(ns(), [], [], [])[0]
        return engine.generate_scheduler_kv_cache_config(plans)

    if peer == "different_tokens":
        with pytest.raises(patches.KVCachedConfigError, match="different physical pages"):
            schedule()
        return
    config = schedule()

    class Coordinator:
        def __init__(self):
            self.kv_cache_config = config
            self.block_pool = ns(hash_block_size=16)
            self.single_type_managers = [classes[g.kind]() for g in config.kv_cache_groups]
            if peer == "custom":
                self.single_type_managers[-1] = ns()

    patch = patches.KVCacheCoordinatorPatch()
    patch.detected_version = version
    assert patch.patch_coordinator(ns(KVCacheCoordinator=Coordinator))
    coordinator = Coordinator()
    assert isinstance(coordinator.block_pool, FakeElasticBlockPool)
    assert hasattr(coordinator.block_pool, "free_block_queue") is expected
    assert all(m.block_pool is coordinator.block_pool for m in coordinator.single_type_managers)
    assert initialize.call_args.kwargs["world_size"] == tp
    assert initialize.call_args.kwargs["pp_rank"] == (-1 if pp > 1 else 0)


def test_coordinator_uses_recorded_world_size(monkeypatch, vllm_modules):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_validate_kv_cache_groups", lambda cfg: None)
    monkeypatch.setattr(
        patches,
        "_get_first_attention_group",
        lambda cfg: types.SimpleNamespace(
            kv_cache_spec=types.SimpleNamespace(block_size=64)
        ),
    )
    monkeypatch.setattr(patches, "_infer_attention_type", lambda cfg: "MHA")
    monkeypatch.setattr(
        patches, "_get_kv_cache_params", lambda *args, **kwargs: (1024, 2)
    )
    monkeypatch.setattr(patches, "_get_group_size", lambda cfg: 1)
    monkeypatch.setattr(patches, "get_prefix_cache_retention_limit", lambda: 64)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    monkeypatch.setattr(interfaces, "_kvcached_initialized", True)
    monkeypatch.setattr(interfaces, "get_world_size", lambda: 4)
    init_kvcached = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", init_kvcached)

    fake_block_pool_mod = types.ModuleType("vllm.v1.core.block_pool")
    setattr(fake_block_pool_mod, "ElasticBlockPool", FakeElasticBlockPool)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.block_pool", fake_block_pool_mod
    )

    kvcoord_mod = types.ModuleType("mock_kvcoord_mod")

    class FakeKVCacheCoordinator:
        def __init__(self, *args, **kwargs):
            self.enable_caching = False
            self.kv_cache_config = types.SimpleNamespace(num_blocks=8, kv_cache_groups=[
                types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(prefix_cacheable=value))
                for value in (True, False)
            ])
            self.single_type_managers = [types.SimpleNamespace()]
            self.block_pool = types.SimpleNamespace(hash_block_size=16)

    setattr(kvcoord_mod, "KVCacheCoordinator", FakeKVCacheCoordinator)

    assert patches.KVCacheCoordinatorPatch().patch_coordinator(kvcoord_mod)
    coordinator = kvcoord_mod.KVCacheCoordinator()

    assert init_kvcached.call_args.kwargs["world_size"] == 4
    assert isinstance(getattr(coordinator, "block_pool"), FakeElasticBlockPool)
    assert coordinator.block_pool.kwargs["hash_block_size"] == 16
    assert coordinator.block_pool.kwargs["num_kv_cache_groups"] == 1
    assert coordinator.block_pool.kwargs["max_cached_blocks"] == 1


def test_coordinator_propagates_uninitialized_world_size(
    monkeypatch, vllm_modules
):
    """An uninitialized kvcached must abort startup, not warn and continue.

    ``get_world_size()`` raises when ``init_kvcached()`` never ran, and the
    coordinator patch used to swallow that into a warning — leaving the engine
    running with a half-applied patch and no signal beyond one log line.
    """
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_validate_kv_cache_groups", lambda cfg: None)
    monkeypatch.setattr(
        patches,
        "_get_first_attention_group",
        lambda cfg: types.SimpleNamespace(
            kv_cache_spec=types.SimpleNamespace(block_size=16)
        ),
    )
    monkeypatch.setattr(patches, "_infer_attention_type", lambda cfg: "MHA")
    monkeypatch.setattr(
        patches, "_get_kv_cache_params", lambda *args, **kwargs: (1024, 2)
    )
    monkeypatch.setattr(patches, "_get_group_size", lambda cfg: 1)
    monkeypatch.setattr(patches, "_get_max_cached_blocks", lambda block_size, *groups: 0)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    # EngineCore never recorded a world size, so get_world_size() raises.
    monkeypatch.setattr(interfaces, "_kvcached_initialized", False)

    fake_block_pool_mod = types.ModuleType("vllm.v1.core.block_pool")
    setattr(fake_block_pool_mod, "ElasticBlockPool", FakeElasticBlockPool)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.block_pool", fake_block_pool_mod
    )

    kvcoord_mod = types.ModuleType("mock_kvcoord_mod")

    class FakeKVCacheCoordinator:
        def __init__(self, *args, **kwargs):
            self.enable_caching = False
            self.kv_cache_config = types.SimpleNamespace(num_blocks=8)
            self.single_type_managers = [types.SimpleNamespace()]
            self.block_pool = types.SimpleNamespace(hash_block_size=16)

    setattr(kvcoord_mod, "KVCacheCoordinator", FakeKVCacheCoordinator)

    assert patches.KVCacheCoordinatorPatch().patch_coordinator(kvcoord_mod)

    with pytest.raises(RuntimeError, match="not initialized"):
        kvcoord_mod.KVCacheCoordinator()


@pytest.mark.parametrize(
    "version,enabled,use_v2,reject",
    [
        ("0.24.0", True, None, False),
        # Before 0.28 kvcached has no Model Runner V2 adapter: fail at startup.
        ("0.22.0", True, True, True),
        ("0.25.1", True, True, True),
        ("0.27.1", True, True, True),
        ("0.27.1", True, False, False),
        ("0.27.1", False, True, False),
        ("0.28.0", True, True, False),
        ("0.29.0", True, True, False),
        ("0.29.0", True, False, True),
        ("0.30.0", True, True, False),
        ("0.30.0", True, False, True),
        ("0.31.0", True, True, False),
        ("0.32.0", True, True, False),
        ("0.33.0", True, True, False),
        ("0.34.0", True, True, False),
        ("0.31.0", True, False, True),
        ("0.32.0", True, False, True),
        ("0.33.0", True, False, True),
        ("0.34.0", True, False, False),
        ("0.35.0", True, None, False),
        ("0.35.1", True, None, True),
        ("0.29.0", False, None, False),
        ("0.30.0", False, None, False),
    ],
)
def test_engine_core_rejects_partial_integration_before_initialization(
    monkeypatch, vllm_modules, version, enabled, use_v2, reject
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: enabled)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    original_init = mock.Mock(return_value=None)

    class EngineCore:
        __init__ = original_init

    patch = patches.EngineCorePatch()
    patch.detected_version = version
    engine_mod = types.SimpleNamespace(EngineCore=EngineCore)
    assert patch.patch_engine_init(engine_mod)
    config = types.SimpleNamespace(parallel_config=types.SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1,
    ))
    # Older/disabled routes must not read a property they do not need.
    if use_v2 is not None:
        config.use_v2_model_runner = use_v2
    if reject:
        with pytest.raises(patches.KVCachedConfigError):
            EngineCore(config)
        initialize.assert_not_called()
        original_init.assert_not_called()
    else:
        EngineCore(config)
        assert initialize.call_count == int(enabled)
        original_init.assert_called_once()


@pytest.mark.parametrize("version", ["0.35.0rc0", "0.35.0", "0.35.0+cu130"])
def test_manager_groups_validate_stage_mappings_before_scheduler_config(monkeypatch, vllm_modules, version):
    _, patches = vllm_modules
    patch = patches.EngineCorePatch()
    patch.detected_version = version
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr("kvcached.integration.vllm.model_runner_v2.CONTIGUOUS_LAYOUT", True)
    validate = mock.Mock(side_effect=patches.KVCachedConfigError("incompatible stage mappings"))
    monkeypatch.setattr("kvcached.integration.vllm.model_runner_v2.validate_stage_mappings", validate)
    planning = types.ModuleType("vllm.v1.core.kv_cache_planning")
    core = types.ModuleType("vllm.v1.core")
    setattr(core, "kv_cache_planning", planning)
    monkeypatch.setitem(sys.modules, core.__name__, core)
    native = mock.Mock()
    engine_mod = types.SimpleNamespace(EngineCore=type("EngineCore", (), {}), generate_scheduler_kv_cache_config=native)
    assert patch.patch_engine_init(engine_mod)
    stages = [
        types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(manager_config=object())])
        for _ in range(2)
    ]
    with pytest.raises(patches.KVCachedConfigError, match="incompatible stage mappings"):
        engine_mod.generate_scheduler_kv_cache_config(stages)
    validate.assert_called_once_with(stages)
    native.assert_not_called()


def test_coordinator_scales_cache_cap_by_kv_cache_groups(monkeypatch, vllm_modules):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(
        "kvcached.prefix_cache_retention._policy.limit_tokens", 160)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_validate_kv_cache_groups", lambda cfg: None)
    monkeypatch.setattr(
        patches, "_get_first_attention_group",
        lambda cfg: types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=64)),
    )
    monkeypatch.setattr(patches, "_infer_attention_type", lambda cfg: "MHA")
    monkeypatch.setattr(patches, "_get_kv_cache_params", lambda *args, **kwargs: (1024, 2))
    monkeypatch.setattr(patches, "_get_group_size", lambda cfg: 1)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    monkeypatch.setattr(interfaces, "get_world_size", lambda: 1)
    monkeypatch.setattr(interfaces, "init_kvcached", mock.Mock())
    fake_block_pool_mod = types.ModuleType("vllm.v1.core.block_pool")
    setattr(fake_block_pool_mod, "ElasticBlockPool", FakeElasticBlockPool)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.block_pool", fake_block_pool_mod)

    class FakeKVCacheCoordinator:
        def __init__(self, *args, **kwargs):
            self.enable_caching = True
            # e.g. one full-attention and two sliding-window groups
            group = types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=64))
            self.kv_cache_config = types.SimpleNamespace(num_blocks=8, kv_cache_groups=[group] * 3)
            self.single_type_managers = [types.SimpleNamespace() for _ in range(3)]
            self.block_pool = types.SimpleNamespace(hash_block_size=16)

    kvcoord_mod = types.ModuleType("mock_kvcoord_mod")
    setattr(kvcoord_mod, "KVCacheCoordinator", FakeKVCacheCoordinator)
    assert patches.KVCacheCoordinatorPatch().patch_coordinator(kvcoord_mod)
    coordinator = kvcoord_mod.KVCacheCoordinator()
    # 160 tokens of 64-token blocks is 2 blocks per group.
    assert coordinator.block_pool.kwargs["max_cached_blocks"] == 6


@pytest.mark.parametrize("version,pp,checked", [
    ("0.28.0", 2, False), ("0.29.0", 2, True), ("0.30.0", 2, True), ("0.30.0", 1, True),
])
def test_engine_checks_qsa_worker_plans(monkeypatch, vllm_modules, version, pp, checked):
    from kvcached.integration.vllm import model_runner_v2

    _, patches = vllm_modules
    configs = [object(), object()]
    planner = mock.Mock(return_value=configs)
    module = types.SimpleNamespace(EngineCore=type("EngineCore", (), {}), get_kv_cache_configs=planner)
    engine = types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(indexer_compress_ratio=4)),
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=pp),
    )
    monkeypatch.setattr(model_runner_v2, "has_qsa_ring", lambda config: config is configs[1])
    validate = mock.Mock()
    monkeypatch.setattr(model_runner_v2, "validate_qsa_cache_plan", validate)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    patch = patches.EngineCorePatch()
    patch.detected_version = version
    assert patch.patch_engine_init(module)
    assert module.get_kv_cache_configs(engine, [], []) is configs
    planner.assert_called_once_with(engine, [], [])
    assert validate.call_args_list == ([mock.call(engine, configs)] if checked else [])


@pytest.mark.parametrize("tp,pcp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage_ranks_are_unique_across_pcp(monkeypatch, vllm_modules, tp, pcp):
    _, patches = vllm_modules
    config = types.SimpleNamespace(prefill_context_parallel_size=pcp)
    parallel_state = types.SimpleNamespace(get_tensor_model_parallel_world_size=lambda: tp)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)

    ranks = []
    for pcp_rank in range(pcp):
        parallel_state.get_pcp_group = lambda rank=pcp_rank: types.SimpleNamespace(rank_in_group=rank)
        for tp_rank in range(tp):
            parallel_state.get_tensor_model_parallel_rank = lambda rank=tp_rank: rank
            rank, size = patches.stage_rank_and_size(config)
            assert size == tp * pcp
            ranks.append(rank)
    assert ranks == list(range(tp * pcp))


@pytest.mark.parametrize("version,tp,pp,pcp,dcp,enabled,supported", [
    ("0.20.0", 1, 1, 2, 1, True, False),
    ("0.27.0", 1, 1, 2, 1, True, False),
    ("0.28.0", 2, 1, 2, 1, True, True),
    ("0.35.0", 1, 1, 2, 1, True, True),
    ("0.35.0", 2, 1, 2, 1, True, True),
    ("0.28.0", 2, 2, 2, 1, True, False),
    ("0.35.0", 2, 2, 2, 1, True, False),
    ("0.35.0", 2, 2, 1, 1, True, True),
    ("0.35.0", 2, 1, 1, 2, True, True),
    ("0.35.0", 2, 2, 2, 1, False, True),
])
def test_engine_core_prefill_context_parallelism(
    monkeypatch, vllm_modules, version, tp, pp, pcp, dcp, enabled, supported
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: enabled)
    monkeypatch.setenv("KVCACHED_PP_SIZE", "7")
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    original_init = mock.Mock(return_value=None)

    class EngineCore:
        __init__ = original_init

    patch = patches.EngineCorePatch()
    patch.detected_version = version
    assert patch.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore))
    config = types.SimpleNamespace(
        use_v2_model_runner=version != "0.20.0",
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp,
        ),
    )
    if not supported:
        with pytest.raises(patches.KVCachedConfigError, match="--prefill-context-parallel-size 1"):
            EngineCore(config)
        initialize.assert_not_called()
        original_init.assert_not_called()
        assert os.environ["KVCACHED_PP_SIZE"] == "7"
    else:
        EngineCore(config)
        original_init.assert_called_once()
        if enabled:
            initialize.assert_called_once()
            assert initialize.call_args.kwargs["world_size"] == tp * pcp
            assert initialize.call_args.kwargs["pp_rank"] == (-1 if pp > 1 else 0)
        else:
            initialize.assert_not_called()


def test_engine_core_rejects_hisparse(monkeypatch, vllm_modules):
    # HiSparse allocates through vLLM's own allocator on 0.30.
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    original_init = mock.Mock(return_value=None)

    class EngineCore:
        __init__ = original_init

    patch = patches.EngineCorePatch()
    patch.detected_version = "0.30.0"
    assert patch.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore))
    config = types.SimpleNamespace(
        use_v2_model_runner=True,
        attention_config=types.SimpleNamespace(hisparse_config=object()),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
    )
    with pytest.raises(patches.KVCachedConfigError, match="HiSparse"):
        EngineCore(config)
    initialize.assert_not_called()
    original_init.assert_not_called()


@pytest.mark.parametrize("version", ["0.16.0", "0.20.2", "0.21.0", "0.28.0", "0.29.0", "0.30.0"])
@pytest.mark.parametrize(
    "connector,enabled,reject",
    [
        ("OffloadingConnector", True, True),
        ("OffloadingConnector", False, False),
        ("NixlConnector", True, False),
        (None, True, False),
    ],
)
def test_engine_core_rejects_kv_offloading_before_initialization(
    monkeypatch, vllm_modules, version, connector, enabled, reject
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: enabled)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    original_init = mock.Mock(return_value=None)

    class EngineCore:
        __init__ = original_init

    patch = patches.EngineCorePatch()
    patch.detected_version = version
    assert patch.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore))
    config = types.SimpleNamespace(
        use_v2_model_runner=version in ("0.29.0", "0.30.0") and not reject,
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1,
        ),
        kv_transfer_config=(
            None if connector is None else types.SimpleNamespace(kv_connector=connector)
        ),
    )
    if reject:
        with pytest.raises(patches.KVCachedConfigError, match="--kv-offloading-size"):
            EngineCore(config)
        initialize.assert_not_called()
        original_init.assert_not_called()
    else:
        EngineCore(config)
        assert initialize.call_count == int(enabled)
        original_init.assert_called_once()


@pytest.mark.parametrize("version", ["0.29.0", "0.30.0"])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_engine_core_starts_with_kv_offloading_on_model_runner_v2(
    monkeypatch, vllm_modules, version, tp_size
):
    # From 0.29 OffloadingConnector allocates through kvcached, and its copies
    # are pinned once the engine is up (offload_pins.py).
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    initialize = mock.Mock()
    monkeypatch.setattr(interfaces, "init_kvcached", initialize)
    original_init = mock.Mock(return_value=None)

    class EngineCore:
        __init__ = original_init

    patch = patches.EngineCorePatch()
    patch.detected_version = version
    assert patch.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore))
    EngineCore(types.SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp_size, pipeline_parallel_size=1,
            distributed_executor_backend="mp" if tp_size > 1 else "uni",
        ),
        kv_transfer_config=types.SimpleNamespace(kv_connector="OffloadingConnector"),
    ))
    initialize.assert_called_once()
    assert initialize.call_args.kwargs["world_size"] == tp_size
    original_init.assert_called_once()


@pytest.mark.parametrize("coordinator_flag,pool_flag,expected,lookahead", [
    (True, False, True, None),   # <= 0.29: the coordinator owns the flag
    (False, True, False, None),
    (None, True, True, None),    # 0.30: only the native pool has it
    (None, False, False, None),
    (None, True, True, 2),       # 0.33: the pool also owns hash lookahead
])
@pytest.mark.parametrize("events", [False, True])
def test_coordinator_preserves_native_pool_settings(
    monkeypatch, vllm_modules, coordinator_flag, pool_flag, expected, lookahead, events
):
    interfaces, patches = vllm_modules
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    monkeypatch.setattr(patches, "_validate_kv_cache_groups", lambda cfg: None)
    monkeypatch.setattr(
        patches, "_get_first_attention_group",
        lambda cfg: types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=64)),
    )
    monkeypatch.setattr(patches, "_infer_attention_type", lambda cfg: "MHA")
    monkeypatch.setattr(patches, "_get_kv_cache_params", lambda *args, **kwargs: (1024, 2))
    monkeypatch.setattr(patches, "_get_group_size", lambda cfg: 1)
    monkeypatch.setattr(patches, "_get_max_cached_blocks", lambda block_size, num_kv_cache_groups=1: 0)
    monkeypatch.setattr(patches, "_should_enable_async_sched", lambda cfg: False)
    monkeypatch.setattr(interfaces, "get_world_size", lambda: 1)
    monkeypatch.setattr(interfaces, "init_kvcached", mock.Mock())
    fake_block_pool_mod = types.ModuleType("vllm.v1.core.block_pool")
    setattr(fake_block_pool_mod, "ElasticBlockPool", FakeElasticBlockPool)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.block_pool", fake_block_pool_mod)

    class FakeKVCacheCoordinator:
        def __init__(self, *args, **kwargs):
            if coordinator_flag is not None:
                self.enable_caching = coordinator_flag
            self.kv_cache_config = types.SimpleNamespace(num_blocks=8)
            self.single_type_managers = [types.SimpleNamespace()]
            self.block_pool = types.SimpleNamespace(
                hash_block_size=16, enable_caching=pool_flag, enable_kv_cache_events=events)
            if lookahead is not None:
                self.block_pool.num_hash_lookahead_tokens = lookahead

    kvcoord_mod = types.ModuleType("mock_kvcoord_mod")
    setattr(kvcoord_mod, "KVCacheCoordinator", FakeKVCacheCoordinator)
    assert patches.KVCacheCoordinatorPatch().patch_coordinator(kvcoord_mod)
    coordinator = kvcoord_mod.KVCacheCoordinator()
    assert coordinator.block_pool.kwargs["enable_caching"] is expected
    assert coordinator.block_pool.kwargs.get("enable_kv_cache_events", False) is events
    assert coordinator.block_pool.kwargs["num_hash_lookahead_tokens"] == (lookahead or 0)
