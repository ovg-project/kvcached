# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Select managed or native backing before constructing a multi-rank pool."""

import importlib
import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import test_sglang_rank_coordination as consensus

config = importlib.import_module(consensus.package.__name__ + ".config")


@pytest.fixture
def runtime(monkeypatch):
    values = dict(
        parallel=NS(pp_size=1, enable_dp_attention=False, pp_async_batch_depth=0,
                    attn_cp_size=1, dcp_size=1, enable_prefill_cp=False),
        device=NS(device="cuda"),
        spec=NS(speculative_algorithm=None),
        disagg=NS(disaggregation_mode="null"),
        exec=NS(dllm=NS(dllm_algorithm=None)),
        lora=NS(enable_lora=False),
        memory=NS(hicache_storage_backend=None, enable_hisparse=False, enable_hierarchical_cache=False,
                  disable_radix_cache=False),
        schedule=NS(
            enable_mixed_chunk=False,
            enable_dynamic_chunking=False,
            enable_priority_scheduling=False,
            disable_priority_preemption=True,
            enable_prefill_delayer=False,
            min_free_slots_delay=None,
            max_running_requests=None,
        ),
    )
    module = NS(**{f"get_{name}": lambda value=value: value for name, value in values.items()})
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", module)
    cuda_utils = NS(is_cuda=lambda: True)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", cuda_utils)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.common", NS())
    return values


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("parallel", "enable_dp_attention", True),
        ("parallel", "attn_cp_size", 2),
        ("parallel", "dcp_size", 2),
        ("parallel", "enable_prefill_cp", True),
        ("device", "device", "cpu"),
        ("spec", "speculative_algorithm", "EAGLE"),
        ("disagg", "disaggregation_mode", "prefill"),
        ("lora", "enable_lora", True),
        ("memory", "hicache_storage_backend", "configured"),
        ("memory", "enable_hisparse", True),
        ("memory", "disable_radix_cache", True),
        ("schedule", "enable_mixed_chunk", True),
        ("schedule", "enable_dynamic_chunking", True),
        ("schedule", "enable_prefill_delayer", True),
        ("schedule", "min_free_slots_delay", 2),
    ],
)
def test_unsupported_configuration_stays_native(runtime, section, field, value):
    setattr(runtime[section], field, value)
    assert config.rank_coordination_fallback_reason()


def test_supported_configuration(runtime):
    assert config.rank_coordination_fallback_reason() is None


@pytest.mark.parametrize("enabled", [True, False])
def test_published_dp_attention_flag(runtime, enabled):
    del runtime["parallel"].enable_dp_attention
    runtime["parallel"].attn_dp_enabled = enabled
    assert config.rank_coordination_fallback_reason() == ("DP attention is enabled" if enabled else None)


@pytest.mark.parametrize("delay,limit", [(None, None), (0, None), (1, None), (8, 1)])
def test_disabled_slot_delay_preserves_supported_configuration(runtime, delay, limit):
    runtime["schedule"].min_free_slots_delay = delay
    runtime["schedule"].max_running_requests = limit
    assert config.rank_coordination_fallback_reason() is None


@pytest.mark.parametrize("section,field,value,reason", [
    ("parallel", "enable_dp_attention", True, "DP attention"),
    ("spec", "speculative_algorithm", "EAGLE", "EAGLE"),
    ("schedule", "enable_prefill_delayer", True, "prefill delay"),
    ("schedule", "min_free_slots_delay", 2, "free-slot delay"),
    ("memory", "disable_radix_cache", True, "radix cache"),
])
def test_unsupported_config_keeps_native_pool(
    runtime, monkeypatch, section, field, value, reason
):
    from test_sglang_dsv4_kv_pool_patch import _load_modules, _make_dsv4_module

    interfaces, patches, _ = _load_modules(monkeypatch)
    monkeypatch.setattr("kvcached.integration.sglang.scheduler.rank_coordination._PATCHED", True)
    distributed = sys.modules["sglang.srt.distributed"]
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: 4)
    setattr(runtime[section], field, value)
    monkeypatch.setattr(interfaces, "alloc_dsv4_swa_cache",
                        lambda **kwargs: pytest.fail("unsupported launch allocated managed SWA"))
    module = _make_dsv4_module()
    assert patches.DeepSeekV4KVPoolPatch().inject_dsv4_swa_pool(module)
    pool = module.DeepSeekV4TokenToKVPool()
    assert reason in pool._kvcached_dsv4_native_reason
    assert not hasattr(pool.swa_kv_pool, "_kvcached_managed")


@pytest.mark.parametrize("tp,pp", [(2, 1), (2, 2), (1, 4)])
def test_supported_pool_requires_installed_scheduler_hooks(runtime, monkeypatch, tp, pp):
    from test_sglang_dsv4_kv_pool_patch import FakeTensor, _load_modules, _make_dsv4_module

    from kvcached.integration.sglang.scheduler import rank_coordination

    interfaces, patches, _ = _load_modules(monkeypatch)
    distributed = sys.modules["sglang.srt.distributed"]
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(distributed, "get_pipeline_model_parallel_world_size", lambda: pp)
    runtime["parallel"].pp_size = pp
    monkeypatch.setattr(rank_coordination, "_PATCHED", False)
    module = _make_dsv4_module()
    assert patches.DeepSeekV4KVPoolPatch().inject_dsv4_swa_pool(module)
    assert module.DeepSeekV4TokenToKVPool()._kvcached_dsv4_native_reason == "rank coordination hooks are unavailable"
    monkeypatch.setattr(rank_coordination, "_PATCHED", True)
    monkeypatch.setattr(interfaces, "init_kvcached", lambda **kwargs: None)
    monkeypatch.setattr(interfaces, "alloc_dsv4_swa_cache",
                        lambda **kwargs: ([FakeTensor(), FakeTensor()], []))
    monkeypatch.setattr(patches, "_new_tp_scoped_kvcached_allocator", lambda *a, **kw: object())
    pool = module.DeepSeekV4TokenToKVPool()
    assert pool._kvcached_dsv4_native_reason is None
    assert pool.swa_kv_pool._kvcached_managed


def test_disabled_library_skips_coordination(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    monkeypatch.setattr(consensus.coord, "_PATCHED", False)
    assert not consensus.coord.patch_rank_coordination(None)


@pytest.mark.parametrize("section,field,value,reason", [
    ("parallel", "pp_async_batch_depth", 1, "--pp-async-batch-depth=0"),
    ("device", "device", "xpu", "CUDA is required"),
    ("memory", "enable_hierarchical_cache", True, "hierarchical caching"),
])
def test_pipeline_restrictions_before_backing(runtime, monkeypatch, section, field, value, reason):
    runtime["parallel"].pp_size = 2
    test_unsupported_config_keeps_native_pool(
        runtime, monkeypatch, section, field, value, reason)


def test_pipeline_configuration(runtime):
    runtime["parallel"].pp_size = 4
    assert config.rank_coordination_fallback_reason() is None


def test_pipeline_rejects_hip_with_cuda_device_name(runtime, monkeypatch):
    runtime["parallel"].pp_size = 2
    monkeypatch.setattr(sys.modules["sglang.srt.utils"], "is_cuda", lambda: False)
    assert config.rank_coordination_fallback_reason()


@pytest.mark.parametrize("version,metrics_enabled,rank_enabled", [
    ("0.0.0.dev0", False, False),
    ("0.5.12.post1", False, False),
    ("0.5.13", True, False),
    ("0.5.17", True, False),
    ("0.5.19", True, False),
    ("0.5.20rc1", False, False),
    ("0.5.20", True, True),
    ("0.5.20.0", True, True),
    ("0.5.21", True, True),
    ("0.5.22", True, True),
    ("0.5.23", True, True),
    ("0.5.24", False, False),
    ("1.0.0rc1", False, False),
    ("1.0.0", True, True),
    ("1.0.0+cu130", True, True),
    ("1.0.1.dev0", False, False),
    ("1.0.1", True, True),
    ("1.0.2", False, False),
])
def test_source_install_defers_http_metrics_and_rank_hooks(
    monkeypatch, version, metrics_enabled, rank_enabled
):
    from kvcached.integration.sglang import autopatch, instance_id, metrics
    from kvcached.integration.sglang.scheduler import rank_coordination
    from kvcached.integration.version_utils import VersionManager

    engine = ModuleType("sglang")
    monkeypatch.setattr(engine, "__version__", version, raising=False)
    monkeypatch.setitem(sys.modules, "sglang", engine)
    monkeypatch.setattr(VersionManager.get_instance(), "_version_cache", {})
    metadata = Mock(side_effect=importlib.metadata.PackageNotFoundError("sglang"))
    monkeypatch.setattr(importlib.metadata, "version", metadata)
    monkeypatch.setenv("ENABLE_KVCACHED", "1")
    monkeypatch.setenv("KVCACHED_AUTOPATCH", "1")
    monkeypatch.setattr(autopatch.PatchManager, "apply_all_patches", lambda self: {})
    register, install, metrics_hook, http_hook = Mock(), Mock(), Mock(), Mock()

    def register_hook(module):
        if module == "sglang.srt.entrypoints.http_server":
            return http_hook
        if module == "sglang.srt.observability.metrics_collector":
            return metrics_hook
        return register(module)

    monkeypatch.setattr(autopatch, "when_imported", register_hook)
    monkeypatch.setattr(rank_coordination, "patch_rank_coordination", install)
    autopatch._patch_sglang(engine)
    metadata.assert_not_called()
    install.assert_not_called()
    if metrics_enabled:
        http_hook.assert_called_once_with(instance_id.patch_http_server)
        metrics_hook.assert_called_once_with(metrics.patch_scheduler_metrics)
    else:
        http_hook.assert_not_called()
        metrics_hook.assert_not_called()
    if rank_enabled:
        register.assert_called_once_with("sglang.srt.managers.scheduler")
        register.return_value.assert_called_once_with(install)
    else:
        register.assert_not_called()


@pytest.mark.parametrize("legacy,tp,pp", [(True, 1, 1), (True, 2, 1), (False, 2, 1), (False, 2, 2)])
def test_scheduler_controls_use_parallel_topology(monkeypatch, legacy, tp, pp):
    from test_sglang_dsv4_kv_pool_patch import _load_modules

    _, patches, _ = _load_modules(monkeypatch)
    context = None if legacy else NS(get_parallel=lambda: NS(tp_size=tp, pp_size=pp))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context)
    manager = object()
    monkeypatch.setattr(patches, "_token_kv_managers", lambda allocator: [manager])
    monkeypatch.setattr(patches, "_sglang_lockstep_shrink_groups", lambda scheduler: [])
    initialize = Mock(return_value=(manager,))
    monkeypatch.setattr("kvcached.runtime_control.initialize_runtime_controls", initialize)

    class Scheduler:
        def __init__(self):
            self.pp_group = object()
            if legacy:
                self.tp_size, self.pp_size = tp, pp

        def on_idle(self):
            pass

    module = NS(Scheduler=Scheduler, SchedulerRequestReceiver=type("Receiver", (), {}))
    assert patches.SchedulerIdleLimitPatch().patch_idle_hook(module)
    Scheduler()
    options = initialize.call_args.kwargs
    assert options["ranks"] == tp * pp
    assert ("count_participants" in options) == (pp > 1)
    assert options["can_shrink"](manager) == (tp * pp == 1)


@pytest.mark.parametrize("legacy,overlap,pp", [
    (True, False, 1), (True, True, 1),
    (False, False, 1), (False, True, 1), (False, False, 2),
])
def test_qsa_index_uses_decode_stream(monkeypatch, legacy, overlap, pp):
    from test_sglang_dsv4_kv_pool_patch import _load_modules

    _, patches, _ = _load_modules(monkeypatch)
    context = NS(get_parallel=lambda: NS(tp_size=1, pp_size=pp))
    if not legacy:
        context.get_schedule = lambda: NS(launches_before_result=overlap)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context)
    index = NS(manager=object())
    manager = NS(_block_backing=index)
    monkeypatch.setattr(patches, "_token_kv_managers", lambda allocator: [manager])
    monkeypatch.setattr(patches, "_sglang_lockstep_shrink_groups", lambda scheduler: [])
    monkeypatch.setattr("kvcached.runtime_control.initialize_runtime_controls", Mock(return_value=(manager,)))
    monkeypatch.setattr("kvcached.priority_reclaim.PriorityReclaimGroup", Mock())
    forward, schedule = object(), object()

    class Scheduler:
        def __init__(self):
            self.tp_worker = NS(model_runner=NS(forward_stream=forward))
            self.schedule_stream = schedule
            self.pp_group = object()
            if legacy:
                self.enable_overlap = overlap

        def on_idle(self):
            pass

    module = NS(Scheduler=Scheduler, SchedulerRequestReceiver=type("Receiver", (), {}))
    assert patches.SchedulerIdleLimitPatch().patch_idle_hook(module)
    Scheduler()
    assert index.forward_stream is (forward if overlap or pp > 1 else schedule)


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v32"])
@pytest.mark.parametrize("hooks,priority,uses_native", [(True, False, False), (False, False, True), (True, True, True)])
def test_dsa_tp_builder_uses_profiler_backing_decision(runtime, monkeypatch, model_type, hooks, priority, uses_native):
    import torch

    # SGLang before 1.0: TP needs the coordinated allocator.
    monkeypatch.setattr("kvcached.integration.sglang.native.dsa.native_dsa_enabled", lambda: False)

    from kvcached.integration import sglang
    from kvcached.integration.sglang import dsa_pool
    from kvcached.integration.sglang.scheduler import rank_coordination

    class Pool:
        def _create_buffers(self):
            pass

        def _create_index_key_cache(self):
            pass

    class Configurator:
        device = "cuda"
        is_draft_worker = False
        spec_algorithm = NS(is_none=lambda: True)
        model_config = NS(hf_config=NS(model_type=model_type))

        def _build_dsa_kv_pool(self):
            return Pool()

    runtime["parallel"].tp_size = 2
    runtime["parallel"].attn_dp_size = runtime["parallel"].attn_dcp_size = 1
    runtime["memory"].enable_unified_cache_external_linker = False
    runtime["exec"].features = NS(enable_memory_saver=False)
    runtime["schedule"].enable_priority_scheduling = priority
    runtime["schedule"].disable_priority_preemption = False
    module = NS(KVCacheConfigurator=Configurator, DSATokenToKVPool=Pool,
                **{f"get_{k}": lambda value=v: value for k, v in runtime.items()})
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(dsa_pool, "enable_kvcached", lambda: True)
    monkeypatch.setattr(sglang, "interfaces", NS(per_layer_layout_available=lambda: True), raising=False)
    monkeypatch.setattr(rank_coordination, "installed", lambda: hooks)
    assert dsa_pool.ResidentDSAPoolPatch().patch_resident_dsa(module)
    config = module.KVCacheConfigurator()
    assert config._kvcached_use_native_dsa() is uses_native
    assert getattr(config._build_dsa_kv_pool(), "_kvcached_dsa_native_allocator", False) is uses_native
    runtime["parallel"].pp_size = 2
    assert config._kvcached_use_native_dsa()
    assert config._build_dsa_kv_pool()._kvcached_dsa_native_allocator


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v32"])
@pytest.mark.parametrize("native_fallback", [False, True])
def test_dsa_hooks_bind_mla_and_index_on_each_rank(runtime, monkeypatch, model_type, native_fallback):
    monkeypatch.setattr("kvcached.integration.sglang.native.dsa.native_dsa_enabled", lambda: False)
    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip=None)))
    from kvcached.integration import sglang
    from kvcached.integration.sglang import dsa_pool
    from kvcached.integration.sglang.scheduler import config, rank_coordination

    monkeypatch.setattr(dsa_pool, "enable_kvcached", lambda: True)
    monkeypatch.setattr(rank_coordination, "installed", lambda: not native_fallback)
    monkeypatch.setattr(config, "rank_coordination_fallback_reason", lambda: None)
    setup = Mock()
    monkeypatch.setattr(sglang, "interfaces", NS(
        per_layer_layout_available=lambda: True, init_kvcached=setup,
    ), raising=False)
    backing = Mock()
    create_mla = Mock(return_value=("managed MLA", backing))
    create_index = Mock(return_value=("managed index", Mock()))
    monkeypatch.setitem(sys.modules, sglang.__name__ + ".dsa_backing", NS(
        create_dsa_mla_backing=create_mla, create_dsa_index_cache=create_index,
    ))

    class Pool:
        size = index_buf_size = 8192
        page_size, kv_cache_dim, layer_num, index_kpool = 64, 512, 1, 1
        store_dtype = object()
        device = "cuda"

        def _create_buffers(self):
            self.kv_buffer = "native MLA"

        def _create_index_key_cache(self):
            return "native index"

    class Configurator:
        device = "cuda"
        is_draft_worker = False
        spec_algorithm = NS(is_none=lambda: True)
        model_config = NS(hf_config=NS(model_type=model_type))

        def _build_dsa_kv_pool(self, *, dsa_pool_class, **kwargs):
            pool = dsa_pool_class()
            pool._create_buffers()
            pool.index = pool._create_index_key_cache()
            return pool

    parallel = runtime["parallel"]
    parallel.tp_size, parallel.pp_rank = 2, 0
    parallel.attn_dp_size = parallel.attn_dcp_size = 1
    runtime["memory"].enable_unified_cache_external_linker = False
    runtime["exec"].features = NS(enable_memory_saver=False)
    module = NS(KVCacheConfigurator=Configurator, DSATokenToKVPool=Pool,
                **{f"get_{key}": lambda value=value: value for key, value in runtime.items()})

    patch = dsa_pool.ResidentDSAPoolPatch()
    monkeypatch.setattr(patch.version_manager, "detect_version", lambda _: "1.0.0")
    assert patch.apply(module)
    for parallel.tp_rank in (0, 1):
        pool = Configurator()._build_dsa_kv_pool(dsa_pool_class=Pool)
        if native_fallback:
            assert (pool.kv_buffer, pool.index) == ("native MLA", "native index")
            assert pool._kvcached_dsa_native_allocator
        else:
            assert (pool.kv_buffer, pool.index) == ("managed MLA", "managed index")
            assert pool._kvcached_dsa_mla_backing is backing
            assert pool._kvcached_dsa_index_backing is not None
    if native_fallback:
        setup.assert_not_called()
        create_mla.assert_not_called()
        create_index.assert_not_called()
    else:
        assert [call.kwargs["tp_rank"] for call in setup.call_args_list] == [0, 1]
        assert all(call.kwargs["world_size"] == 2 for call in setup.call_args_list)
        assert create_mla.call_count == create_index.call_count == 2
        assert backing.manager.page_allocator.start_prealloc_thread.call_count == 2


@pytest.mark.parametrize("tp,pp,version,override,managed", [
    (2, 1, "1.0.0", {}, True),
    (2, 1, "1.0.1", {}, True),
    (2, 1, "0.5.20", {}, False),
    (2, 1, "1.0.1rc1", {}, False),
    (4, 1, "1.0.0", {}, True),
    (4, 1, "1.0.1", {}, True),
    (8, 1, "1.0.1", {}, True),
    (2, 2, "1.0.1", {}, False),
    (2, 1, "1.0.0", {"speculative_algorithm": "EAGLE3"}, False),
    (2, 1, "1.0.1", {"speculative_eagle_topk": 2}, False),
    (2, 1, "1.0.1", {"speculative_adaptive": True}, False),
    (2, 1, "1.0.1", {"speculative_draft_model_path": "other"}, False),
    (2, 1, "1.0.0", {"speculative_draft_model_revision": "other"}, False),
])
def test_dsv4_mtp_pool_selection(runtime, monkeypatch, tp, pp, version, override, managed):
    from test_sglang_dsv4_kv_pool_patch import FakeTensor, _load_modules, _make_dsv4_module

    from kvcached.integration.sglang.scheduler import rank_coordination
    from kvcached.integration.version_utils import VersionManager

    interfaces, patches, _ = _load_modules(monkeypatch)
    monkeypatch.setattr(VersionManager.get_instance(), "detect_version", lambda _: version)
    ctx = sys.modules["sglang.srt.runtime_context"]
    monkeypatch.setattr(ctx, "get_model", lambda: NS(model_path="v4", revision="main"), raising=False)
    runtime["parallel"].pp_size = pp
    runtime["parallel"].tp_size = tp
    runtime["parallel"].dp_size = 1
    spec = runtime["spec"]
    spec.speculative_algorithm = "EAGLE"
    spec.speculative_eagle_topk = 1
    spec.speculative_num_draft_tokens = 4
    spec.speculative_num_steps = 3
    spec.speculative_draft_model_path = "v4"
    spec.speculative_draft_model_revision = "main"
    spec.enable_multi_layer_eagle = spec.speculative_adaptive = False
    vars(spec).update(override)
    assert config.rank_coordination_fallback_reason()  # Other pool types stay native.
    distributed = sys.modules["sglang.srt.distributed"]
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(distributed, "get_pipeline_model_parallel_world_size", lambda: pp)
    monkeypatch.setattr(rank_coordination, "_PATCHED", True)
    monkeypatch.setattr(interfaces, "init_kvcached", lambda **kwargs: None)
    allocate = Mock(return_value=([FakeTensor(), FakeTensor()], []))
    monkeypatch.setattr(interfaces, "alloc_dsv4_swa_cache", allocate)
    monkeypatch.setattr(patches, "_new_tp_scoped_kvcached_allocator", lambda *a, **kw: object())
    module = _make_dsv4_module()
    assert patches.DeepSeekV4KVPoolPatch().inject_dsv4_swa_pool(module)
    pool = module.DeepSeekV4TokenToKVPool()
    assert (pool._kvcached_dsv4_native_reason is None) == managed
    assert bool(getattr(pool.swa_kv_pool, "_kvcached_managed", False)) == allocate.called == managed
