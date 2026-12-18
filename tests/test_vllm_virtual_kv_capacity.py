# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import importlib
import sys
import threading
import types
from typing import Any
from unittest import mock

import pytest


@pytest.fixture
def patches(monkeypatch):
    torch = mock.MagicMock()
    torch.__version__ = "2.6.0"
    inference_mode_enabled = False

    def inference_mode():
        def decorate(func):
            @functools.wraps(func)
            def wrapped(*args, **kwargs):
                nonlocal inference_mode_enabled
                previous = inference_mode_enabled
                inference_mode_enabled = True
                try:
                    return func(*args, **kwargs)
                finally:
                    inference_mode_enabled = previous

            return wrapped

        return decorate

    torch.inference_mode = inference_mode
    torch.is_grad_enabled.side_effect = lambda: not inference_mode_enabled
    torch.is_inference_mode_enabled.side_effect = lambda: inference_mode_enabled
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
    importlib.import_module("kvcached.integration.vllm.interfaces")
    return importlib.import_module("kvcached.integration.vllm.patches")


def _worker_config(*, utilization=0.9, explicit_budget=None):
    return types.SimpleNamespace(
        gpu_memory_utilization=utilization,
        kv_cache_memory_bytes=explicit_budget,
    )


def _patch_worker(
    patches, monkeypatch, worker_cls, *, enabled=True, version=None, **native_helpers
) -> Any:
    monkeypatch.setattr(patches, "enable_kvcached", lambda: enabled)
    module = types.ModuleType("mock_gpu_worker")
    setattr(module, "Worker", worker_cls)
    for name, helper in native_helpers.items():
        setattr(module, name, helper)
    patch = patches.GPUWorkerPatch()
    patch.detected_version = version
    assert patch.patch_worker_init_device(module)
    assert patch.patch_worker_determine_available_memory(module)
    return getattr(module, "Worker")


def _install_memory_profiling(
    monkeypatch, *, torch_peak_increase, before_torch_peak=0,
    before_allocated=None, after_allocated=None, events=None,
    modern_accounting=False,
):
    calls = []

    @contextlib.contextmanager
    def memory_profiling(init_snapshot, *, weights_memory):
        calls.append((init_snapshot, weights_memory))
        if events is not None:
            events.append("profile_enter")
        result = types.SimpleNamespace(
            weights_memory=weights_memory,
            torch_peak_increase=torch_peak_increase,
            non_torch_increase=10_000,
            total_consumed=20_000,
            before_profile=types.SimpleNamespace(
                torch_peak=before_torch_peak,
                torch_allocated=before_allocated,
            ),
            after_profile=types.SimpleNamespace(torch_allocated=after_allocated),
        )
        if modern_accounting:
            result.transient_peak_headroom = 9999
        yield result
        if events is not None:
            events.append("profile_exit")

    module = types.ModuleType("vllm.utils.mem_utils")
    setattr(module, "memory_profiling", memory_profiling)
    monkeypatch.setitem(sys.modules, "vllm.utils.mem_utils", module)
    return calls


def test_virtual_capacity_uses_total_memory_and_utilization(patches):
    snapshot = types.SimpleNamespace(total_memory=1001)
    config = _worker_config(utilization=0.9)

    assert patches._get_virtual_kv_capacity_bytes(snapshot, config) == 901


@pytest.mark.parametrize("extra", [(), (250,), (900,)])
def test_request_memory_uses_virtual_budget_and_warns(monkeypatch, patches, extra):
    def request_memory(snapshot, config, external_weight_memory=0):
        budget = snapshot.total_memory * config.gpu_memory_utilization - external_weight_memory
        if budget <= 0:
            raise ValueError("externally held weights exceed budget")
        if snapshot.free_memory < budget:
            raise ValueError("insufficient free memory")
        return int(budget)

    class Worker:
        def determine_available_memory(self):
            return 1

    module = types.ModuleType("mock_gpu_worker")
    setattr(module, "Worker", Worker)
    setattr(module, "request_memory", request_memory)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)

    patch = patches.GPUWorkerPatch()
    warning = mock.Mock()
    patch.logger.warning = warning
    assert patch.patch_worker_init_device(module)

    snapshot = types.SimpleNamespace(total_memory=1000, free_memory=100)
    config = _worker_config(utilization=0.9)
    patched = getattr(module, "request_memory")
    if extra == (900,):
        with pytest.raises(ValueError, match="externally held weights"):
            patched(snapshot, config, *extra)
        warning.assert_not_called()
    else:
        assert patched(snapshot, config, *extra) == (650 if extra else 900)
        assert "whole-device startup memory guard" in warning.call_args.args[0]
    assert snapshot.free_memory == 100


@pytest.mark.parametrize("kwargs", [{}, {"external_weight_memory": 250}])
def test_request_memory_keeps_original_behavior_when_disabled(monkeypatch, patches, kwargs):
    original_request_memory = mock.Mock(return_value=123)

    class Worker:
        def determine_available_memory(self):
            return 1

    module = types.ModuleType("mock_gpu_worker")
    setattr(module, "Worker", Worker)
    setattr(module, "request_memory", original_request_memory)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: False)

    patch = patches.GPUWorkerPatch()
    assert patch.patch_worker_init_device(module)

    snapshot = types.SimpleNamespace(total_memory=1000, free_memory=100)
    config = _worker_config(utilization=0.9)
    assert getattr(module, "request_memory")(snapshot, config, **kwargs) == 123
    original_request_memory.assert_called_once_with(snapshot, config, **kwargs)


def test_init_device_does_not_hide_unrelated_value_error(monkeypatch, patches):
    class Worker:
        def init_device(self):
            raise ValueError("invalid model configuration")

        def determine_available_memory(self):
            return 1

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)

    with pytest.raises(ValueError, match="invalid model configuration"):
        PatchedWorker().init_device()


def test_startup_memory_guard_preserves_requested_memory(monkeypatch, patches):
    set_seed = mock.Mock()
    init_dist = mock.Mock()
    init_workspace = mock.Mock()
    report_usage = mock.Mock()

    class MemorySnapshot:
        def __init__(self, device):
            self.device = device
            self.total_memory = 1000
            self.free_memory = 100

    class GPUModelRunner:
        def __init__(self, config, device):
            self.config = config
            self.device = device

    modules: dict[str, dict[str, Any]] = {
        "vllm.utils.mem_utils": {"MemorySnapshot": MemorySnapshot},
        "vllm.utils.torch_utils": {"set_random_seed": set_seed},
        "vllm.v1.utils": {"report_usage_stats": report_usage},
        "vllm.v1.worker.gpu_model_runner": {"GPUModelRunner": GPUModelRunner},
        "vllm.v1.worker.gpu_worker": {
            "init_worker_distributed_environment": init_dist,
        },
        "vllm.v1.worker.workspace": {"init_workspace_manager": init_workspace},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)

    class Worker:
        def __init__(self):
            self.device = "cuda:0"
            self.cache_config = _worker_config(utilization=0.9)
            self.vllm_config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(enable_dbo=False)
            )
            self.model_config = types.SimpleNamespace(seed=7)
            self.rank = 0
            self.local_rank = 0
            self.distributed_init_method = "mock://"

        def init_device(self):
            self.init_snapshot = MemorySnapshot(device=self.device)
            self.requested_memory = 777
            raise ValueError(
                "Free memory on device cuda:0 (0.1/1.0 GiB) on startup "
                "is less than desired GPU memory utilization"
            )

        def determine_available_memory(self):
            return 1

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)
    worker = PatchedWorker()
    worker.init_device()

    assert getattr(worker, "requested_memory") == 777
    assert getattr(worker, "init_snapshot").free_memory == 100
    assert isinstance(getattr(worker, "model_runner"), GPUModelRunner)
    init_dist.assert_called_once()
    set_seed.assert_called_once_with(7)
    init_workspace.assert_called_once_with("cuda:0", 1)
    report_usage.assert_called_once_with(worker.vllm_config)


def test_determine_available_memory_injects_automatic_virtual_budget(
    monkeypatch, patches
):
    torch = sys.modules["torch"]
    profile_modes = []

    def profile_run():
        profile_modes.append(
            (
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
            )
        )

    profile_run = mock.Mock(side_effect=profile_run)
    profile_calls = _install_memory_profiling(
        monkeypatch, torch_peak_increase=50
    )

    class Worker:
        def __init__(self):
            self.init_snapshot = types.SimpleNamespace(
                total_memory=4096, free_memory=200
            )
            self.cache_config = _worker_config(utilization=0.8)
            self.requested_memory = 800
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=200, profile_run=profile_run
            )

        def init_device(self):
            return None

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)
    worker = PatchedWorker()
    capacity = mock.Mock(side_effect=AssertionError("must reuse requested_memory"))
    monkeypatch.setattr(patches, "_get_virtual_kv_capacity_bytes", capacity)

    assert worker.determine_available_memory() == 550
    assert profile_calls == [(worker.init_snapshot, 200)]
    profile_run.assert_called_once_with()
    assert worker.cache_config.kv_cache_memory_bytes is None
    assert getattr(worker, "available_kv_cache_memory_bytes") == 550
    assert worker.non_torch_memory == 0
    assert worker.total_consumed == 200
    assert worker.peak_activation_memory == 50
    assert profile_modes == [(False, True)]
    capacity.assert_not_called()


@pytest.mark.parametrize(("version", "randomize", "fail"), [
    ("0.30.0", True, False), ("0.31.0", False, False), ("0.31.0", True, False),
    ("0.31.0", True, True), ("0.32.0rc0", True, False),
    ("0.32.0", True, False), ("0.32.0", False, True),
])
def test_worker_preserves_native_profile_context(monkeypatch, patches, version, randomize, fail):
    events: list[object] = []
    _install_memory_profiling(monkeypatch, torch_peak_increase=50, events=events)

    @contextlib.contextmanager
    def scope(name):
        events.append(("enter", name))
        try:
            yield
        finally:
            events.append(("exit", name))

    def profile_run(**kwargs):
        events.append(("forward", kwargs))
        if fail:
            raise RuntimeError("profile failed")

    class Worker:
        init_device = determine_available_memory = mock.Mock(side_effect=AssertionError)
        vllm_config = object()
        init_snapshot = object()
        requested_memory = 800
        cache_config = _worker_config()
        model_runner = types.SimpleNamespace(model_memory_usage=200, profile_run=profile_run)

        def _scoped_allocator_max_split(self, *, max_split_size_mb):
            return scope(max_split_size_mb)

    if version != "0.30.0":
        setattr(Worker, "randomize_dummy_inputs", property(lambda self: randomize))
    worker = _patch_worker(patches, monkeypatch, Worker, version=version, set_current_vllm_config=scope)()
    if fail:
        with pytest.raises(RuntimeError, match="profile failed"):
            worker.determine_available_memory()
    else:
        assert worker.determine_available_memory() == 550
    expected: list[object] = ["profile_enter"]
    if version == "0.30.0":
        expected.append(("forward", {}))
    else:
        expected.append(("enter", 20))
        if version.startswith("0.32."):
            expected.append(("enter", worker.vllm_config))
        expected.append(("forward", {"randomize_inputs": randomize}))
        if version.startswith("0.32."):
            expected.append(("exit", worker.vllm_config))
        expected.append(("exit", 20))
    assert events == (expected if fail else [*expected, "profile_exit"])


def test_determine_available_memory_records_but_ignores_cudagraph_estimate(
    monkeypatch, patches
):
    torch = sys.modules["torch"]
    profile_modes = []
    events = []

    def record_profile_mode(result=None):
        events.append("graph" if result is not None else "forward")
        profile_modes.append(
            (
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
            )
        )
        return result

    profile_run = mock.Mock(side_effect=lambda: record_profile_mode())
    profile_cudagraph = mock.Mock(side_effect=lambda: record_profile_mode(30))
    _install_memory_profiling(
        monkeypatch,
        torch_peak_increase=70,
        before_torch_peak=10,
        events=events,
    )
    torch = sys.modules["torch"]
    torch.accelerator.memory_stats.return_value = {
        "allocated_bytes.all.peak": 80
    }
    vllm = types.ModuleType("vllm")
    setattr(
        vllm,
        "envs",
        types.SimpleNamespace(
            VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=True
        ),
    )
    platforms = types.ModuleType("vllm.platforms")
    setattr(
        platforms,
        "current_platform",
        types.SimpleNamespace(
            is_cuda=lambda: True,
            is_rocm=lambda: False,
            is_cuda_alike=lambda: True,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

    class Worker:
        def __init__(self):
            self.device = "cuda:0"
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.cache_config = _worker_config(utilization=0.8)
            self.requested_memory = 800
            self.model_config = types.SimpleNamespace(enforce_eager=False)
            self.vllm_config = types.SimpleNamespace(
                compilation_config=types.SimpleNamespace()
            )
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=200,
                profile_run=profile_run,
                profile_cudagraph_memory=profile_cudagraph,
            )

        def init_device(self):
            return None

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)
    worker = PatchedWorker()

    assert worker.determine_available_memory() == 530
    assert worker.non_torch_memory == 0
    assert worker.peak_activation_memory == 70
    # The 0.29 warmup consumer reconstructs non-KV usage from these fields.
    assert worker.total_consumed + worker.peak_activation_memory == 270
    assert worker.cudagraph_memory_estimate == 30
    assert worker.total_consumed == 200
    profile_run.assert_called_once_with()
    profile_cudagraph.assert_called_once_with()
    assert profile_modes == [(False, True), (False, True)]
    assert events == ["profile_enter", "forward", "profile_exit", "graph"]


@pytest.mark.parametrize(
    "before,after,modern,persistent,transient",
    [(200, 220, True, 20, 50), (200, 200, True, 0, 70),
     (200, 180, True, 0, 70), (200, 300, True, 70, 0),
     (None, None, True, 0, 70), (200, 220, False, 0, 70)],
)
def test_warmup_accounting_preserves_process_local_capacity(
    monkeypatch, patches, before, after, modern, persistent, transient
):
    _install_memory_profiling(
        monkeypatch, torch_peak_increase=70,
        before_allocated=before, after_allocated=after,
        modern_accounting=modern,
    )

    class Worker:
        def __init__(self):
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.cache_config = _worker_config()
            self.requested_memory = 800
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=200, profile_run=mock.Mock(),
            )

        def init_device(self):
            pass

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    worker = _patch_worker(patches, monkeypatch, Worker)()
    assert worker.determine_available_memory() == 530
    assert worker.total_consumed == 200 + persistent
    assert worker.peak_activation_memory == transient
    assert (worker.requested_memory - worker.total_consumed
            - worker.peak_activation_memory) == 530
    assert worker.non_torch_memory == 0


@pytest.mark.parametrize(("supported", "v2", "encoder", "eager", "expected"), [
    (False, True, True, False, False),
    (True, True, True, False, True),
    (True, False, True, False, False),
    (True, True, False, False, False),
    (True, True, True, True, False),
])
@pytest.mark.parametrize("rocm", [False, True])
def test_cudagraph_profile_respects_none_mode(monkeypatch, patches, supported, v2, encoder, eager, expected, rocm):
    platforms = types.ModuleType("vllm.platforms")
    setattr(platforms, "current_platform", types.SimpleNamespace(
        is_cuda=lambda: not rocm, is_rocm=lambda: rocm, is_cuda_alike=lambda: True))
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    worker = types.SimpleNamespace(
        use_v2_model_runner=v2,
        model_config=types.SimpleNamespace(enforce_eager=eager),
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(cudagraph_mode="NONE", cudagraph_mm_encoder=encoder)
        ),
        model_runner=types.SimpleNamespace(
            profile_cudagraph_memory=mock.Mock()
        ),
    )

    assert patches._should_profile_cudagraph_memory(worker, supported) is expected


def test_cudagraph_failure_is_not_hidden(monkeypatch, patches):
    _install_memory_profiling(monkeypatch, torch_peak_increase=70)
    monkeypatch.setattr(patches, "_should_profile_cudagraph_memory", lambda *_: True)

    class Worker:
        def __init__(self):
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.cache_config = _worker_config()
            self.requested_memory = 800
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=200, profile_run=mock.Mock(),
                profile_cudagraph_memory=mock.Mock(
                    side_effect=RuntimeError("graph capture failed")),
            )

        def init_device(self):
            pass

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    worker = _patch_worker(patches, monkeypatch, Worker)()
    with pytest.raises(RuntimeError, match="graph capture failed"):
        worker.determine_available_memory()
    assert not hasattr(worker, "available_kv_cache_memory_bytes")


def test_determine_available_memory_preserves_explicit_user_budget(
    monkeypatch, patches
):
    calls = mock.Mock(return_value=321)

    class Worker:
        def __init__(self):
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.cache_config = _worker_config(explicit_budget=321)

        def init_device(self):
            return None

        determine_available_memory = calls

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)
    worker = PatchedWorker()

    assert worker.determine_available_memory() == 321
    assert worker.cache_config.kv_cache_memory_bytes == 321
    calls.assert_called_once()


def test_determine_available_memory_propagates_profile_failure(
    monkeypatch, patches
):
    _install_memory_profiling(monkeypatch, torch_peak_increase=25)

    class Worker:
        def __init__(self):
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.cache_config = _worker_config(utilization=0.5)
            self.requested_memory = 500
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=100,
                profile_run=mock.Mock(side_effect=RuntimeError("profile run failed")),
            )

        def init_device(self):
            return None

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker)
    worker = PatchedWorker()

    with pytest.raises(RuntimeError, match="profile run failed"):
        worker.determine_available_memory()
    assert worker.cache_config.kv_cache_memory_bytes is None


@pytest.fixture
def startup_worker(monkeypatch):
    _install_memory_profiling(monkeypatch, torch_peak_increase=50)

    class Worker:
        def __init__(self):
            self.cache_config = _worker_config()
            self.init_snapshot = types.SimpleNamespace(total_memory=1000)
            self.requested_memory = 800
            self.model_config = types.SimpleNamespace(multimodal_config=object())
            self.parallel_config = types.SimpleNamespace(_api_process_count=3)
            self.model_runner = types.SimpleNamespace(
                model_memory_usage=200, profile_run=mock.Mock(),
            )

        def init_device(self):
            pass

        def determine_available_memory(self):
            raise AssertionError("whole-device profiling must not run")

    return Worker


@pytest.mark.parametrize("accepted", [False, True])
def test_startup_plan_precedes_budget_selection(
    patches, monkeypatch, startup_worker, accepted,
):
    effective_applications = []

    def maybe_apply(worker):
        if worker.cache_config.kv_cache_memory_bytes is None and accepted:
            effective_applications.append(worker)
            worker.cache_config.kv_cache_memory_bytes = 400

    apply_plan = mock.Mock(side_effect=maybe_apply)
    reserve = mock.Mock(side_effect=lambda capacity, *_: capacity - 100)

    def native_determine(worker):
        # Native vLLM rechecks the plan, but an already selected budget is
        # authoritative: the second helper call must have no effective change.
        apply_plan(worker)
        assert worker.cache_config.kv_cache_memory_bytes == 400
        worker.model_runner.profile_run()
        return reserve(400, worker.model_config.multimodal_config, 3)

    startup_worker.determine_available_memory = native_determine
    worker = _patch_worker(
        patches, monkeypatch, startup_worker,
        maybe_apply_startup_plan=apply_plan,
        reserve_mm_ipc_gpu_memory=reserve,
    )()

    assert worker.determine_available_memory() == (300 if accepted else 450)
    assert effective_applications == ([worker] if accepted else [])
    assert apply_plan.call_count == (2 if accepted else 1)
    worker.model_runner.profile_run.assert_called_once_with()
    reserve.assert_called_once_with(
        400 if accepted else 550, worker.model_config.multimodal_config, 3,
    )


def test_startup_plan_errors_propagate(patches, monkeypatch, startup_worker):
    apply_plan = mock.Mock(side_effect=RuntimeError("startup plan failed"))
    worker = _patch_worker(
        patches, monkeypatch, startup_worker,
        maybe_apply_startup_plan=apply_plan,
    )()
    with pytest.raises(RuntimeError, match="startup plan failed"):
        worker.determine_available_memory()
    worker.model_runner.profile_run.assert_not_called()


@pytest.mark.parametrize("explicit,enabled", [(True, True), (False, False)])
def test_delegated_startup_calls_helpers_only_in_native_method(
    patches, monkeypatch, startup_worker, explicit, enabled,
):
    apply_plan = mock.Mock()
    reserve = mock.Mock(return_value=321)

    def native_determine(worker):
        apply_plan(worker)
        worker.model_runner.profile_run()
        return reserve(400, worker.model_config.multimodal_config, 3)

    startup_worker.determine_available_memory = native_determine
    worker = _patch_worker(
        patches, monkeypatch, startup_worker, enabled=enabled,
        maybe_apply_startup_plan=apply_plan,
        reserve_mm_ipc_gpu_memory=reserve,
    )()
    if explicit:
        worker.cache_config.kv_cache_memory_bytes = 400
    assert worker.determine_available_memory() == 321
    apply_plan.assert_called_once_with(worker)
    reserve.assert_called_once_with(400, worker.model_config.multimodal_config, 3)
    worker.model_runner.profile_run.assert_called_once_with()


@pytest.mark.parametrize("frontend_count", [None, 1, 3])
@pytest.mark.parametrize("remaining", [550, 450])
def test_automatic_memory_reservation_preserves_warmup_accounting(
    patches, monkeypatch, startup_worker, frontend_count, remaining,
):
    reserve = mock.Mock(return_value=remaining)
    worker = _patch_worker(
        patches, monkeypatch, startup_worker,
        reserve_mm_ipc_gpu_memory=reserve,
    )()
    if frontend_count is None:
        del worker.parallel_config._api_process_count
        worker.model_config.multimodal_config = None
    else:
        worker.parallel_config._api_process_count = frontend_count

    assert worker.determine_available_memory() == remaining
    reserve.assert_called_once_with(
        550, worker.model_config.multimodal_config, frontend_count or 1,
    )
    # Native warmup uses the pre-reservation field, not the returned budget.
    assert worker.available_kv_cache_memory_bytes == 550
    assert worker.total_consumed == 200
    assert worker.peak_activation_memory == 50
    assert worker.non_torch_memory == 0
    worker.model_runner.profile_run.assert_called_once_with()


def test_reservation_failure_and_retry_keep_automatic_budget(
    patches, monkeypatch, startup_worker,
):
    reserve = mock.Mock(side_effect=[ValueError("no KV budget"), 450])
    worker = _patch_worker(
        patches, monkeypatch, startup_worker,
        reserve_mm_ipc_gpu_memory=reserve,
    )()
    with pytest.raises(ValueError, match="no KV budget"):
        worker.determine_available_memory()
    assert worker.cache_config.kv_cache_memory_bytes is None
    assert worker.determine_available_memory() == 450
    assert worker.cache_config.kv_cache_memory_bytes is None
    assert reserve.call_count == 2
    assert worker.model_runner.profile_run.call_count == 2


def test_dense_null_pages_retry_as_one_claim(monkeypatch, patches):
    module = importlib.import_module("kvcached.kv_cache_manager")
    manager = object.__new__(module.KVCacheManager)
    manager.reserve_null_block = True
    manager.permanent_block_ids = frozenset({4, 7})
    manager._reserve_padding_together = True
    manager.full_pages = {}
    manager._lock = threading.Lock()
    manager._shutdown_requested = threading.Event()
    manager.available_size = mock.Mock(return_value=3)
    manager.page_allocator = mock.Mock()
    manager.page_allocator.get_transaction_state.return_value = {"quarantined_page_ids": []}
    manager._alloc_exact_impl = mock.Mock(side_effect=[None, [0, 4, 7]])
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    manager._reserve_null_block()
    assert manager.null_block == [0]
    manager.page_allocator.trim_selected.assert_called_once_with([0, 4, 7])
    assert manager._alloc_exact_impl.call_args_list == [
        mock.call([0, 4, 7], apply_resize=False, initializing_null=True)] * 2


def test_null_block_reservation_waits_for_physical_capacity(monkeypatch, patches):
    manager_module = importlib.import_module("kvcached.kv_cache_manager")
    log = types.SimpleNamespace(warning=mock.Mock(), info=mock.Mock())
    monkeypatch.setattr(manager_module, "logger", log)
    manager = object.__new__(manager_module.KVCacheManager)
    manager.reserve_null_block = True
    manager.null_block = None
    manager._shutdown_requested = threading.Event()
    manager.available_size = mock.Mock(side_effect=[0, 0, 1])
    manager._alloc = mock.Mock(return_value=[0])
    sleep = mock.Mock()
    monkeypatch.setattr(manager_module.time, "sleep", sleep)

    manager._reserve_null_block()

    assert manager.null_block == [0]
    assert sleep.call_count == 2
    manager._alloc.assert_called_once_with(1, _skip_wait=True)
    assert "reason=no_effective_capacity" in log.warning.call_args.args[0]
    assert "Reserved null block after waiting" in log.info.call_args.args[0]


def test_null_block_reservation_retries_allocator_race(monkeypatch, patches):
    manager_module = importlib.import_module("kvcached.kv_cache_manager")
    log = types.SimpleNamespace(warning=mock.Mock(), info=mock.Mock())
    monkeypatch.setattr(manager_module, "logger", log)
    manager = object.__new__(manager_module.KVCacheManager)
    manager.reserve_null_block = True
    manager.null_block = None
    manager._shutdown_requested = threading.Event()
    manager.available_size = mock.Mock(return_value=1)
    manager._alloc = mock.Mock(side_effect=[None, [0]])
    sleep = mock.Mock()
    monkeypatch.setattr(manager_module.time, "sleep", sleep)

    manager._reserve_null_block()

    assert manager.null_block == [0]
    assert sleep.call_count == 1
    assert manager._alloc.call_count == 2
    manager._alloc.assert_called_with(1, _skip_wait=True)
    assert (
        "reason=alloc_returned_none_after_capacity_check"
        in log.warning.call_args.args[0]
    )


def test_null_block_wait_log_is_rate_limited(monkeypatch, patches):
    manager_module = importlib.import_module("kvcached.kv_cache_manager")
    log = types.SimpleNamespace(warning=mock.Mock(), info=mock.Mock())
    monkeypatch.setattr(manager_module, "logger", log)
    monkeypatch.setattr(
        manager_module.time,
        "monotonic",
        mock.Mock(side_effect=[100.0, 100.0, 105.0, 111.0, 112.0]),
    )
    monkeypatch.setattr(manager_module.time, "sleep", mock.Mock())

    manager = object.__new__(manager_module.KVCacheManager)
    manager.reserve_null_block = True
    manager.null_block = None
    manager._shutdown_requested = threading.Event()
    manager.available_size = mock.Mock(side_effect=[0, 0, 0, 1])
    manager._alloc = mock.Mock(return_value=[0])

    manager._reserve_null_block()

    assert log.warning.call_count == 2
    assert "elapsed=0.0s" in log.warning.call_args_list[0].args[0]
    assert "elapsed=11.0s" in log.warning.call_args_list[1].args[0]


def test_null_block_reservation_keeps_wrong_id_fail_loud(monkeypatch, patches):
    manager_module = importlib.import_module("kvcached.kv_cache_manager")
    manager = object.__new__(manager_module.KVCacheManager)
    manager.reserve_null_block = True
    manager.null_block = None
    manager._shutdown_requested = threading.Event()
    manager.available_size = mock.Mock(return_value=1)
    manager._alloc = mock.Mock(return_value=[1])

    with pytest.raises(RuntimeError, match="null block at index 0"):
        manager._reserve_null_block()


def test_kvcached_disabled_keeps_original_memory_paths(monkeypatch, patches):
    init_device = mock.Mock(return_value=None)
    determine = mock.Mock(return_value=123)

    class Worker:
        def __init__(self):
            self.cache_config = _worker_config()

        def init_device(self):
            return init_device()

        def determine_available_memory(self):
            return determine()

    PatchedWorker = _patch_worker(patches, monkeypatch, Worker, enabled=False)
    worker = PatchedWorker()

    assert worker.init_device() is None
    assert worker.determine_available_memory() == 123
    init_device.assert_called_once()
    determine.assert_called_once()


def test_selective_kv_release_rejects_before_native_discard(patches, monkeypatch):
    native = mock.Mock(return_value="native release")

    class EngineCore:
        def release_kv_cache_memory(self, **kwargs):
            return native(**kwargs)

    hook = patches.EngineCorePatch()
    hook.detected_version = "0.31.0"
    assert hook.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore))
    engine = object.__new__(EngineCore)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    with pytest.raises(patches.KVCachedConfigError, match="Selective KV memory release"):
        engine.release_kv_cache_memory()
    native.assert_not_called()
    monkeypatch.setattr(patches, "enable_kvcached", lambda: False)
    assert engine.release_kv_cache_memory(reset_connector=False) == "native release"
    native.assert_called_once_with(reset_connector=False)


def test_checkpoint_prepare_rejects_before_native_pause(patches, monkeypatch):
    native = mock.Mock()

    class EngineCore:
        pass

    class EngineCoreProc(EngineCore):
        def checkpoint_prepare(self, mode):
            return native(mode)

    hook = patches.EngineCorePatch()
    hook.detected_version = "0.34.0"
    assert hook.patch_engine_init(types.SimpleNamespace(EngineCore=EngineCore, EngineCoreProc=EngineCoreProc))
    engine = object.__new__(EngineCoreProc)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    assert "not supported" in engine.checkpoint_prepare("wait")
    native.assert_not_called()
    monkeypatch.setattr(patches, "enable_kvcached", lambda: False)
    engine.checkpoint_prepare("wait")
    native.assert_called_once_with("wait")
