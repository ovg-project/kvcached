# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import math
import sys
import types
from typing import Any, Optional

import pytest

from kvcached.integration.sglang.patches import (
    SGLangLegacyVirtualKVCapacityPatch,
    SGLangVirtualKVCapacityPatch,
)


def _make_kv_cache_configurator_module():
    class FakeKVCacheConfigurator:
        device = "cuda"
        gpu_id = 0
        server_args = types.SimpleNamespace(mem_fraction_static=0.75)
        mambaish_config = None
        post_capture_kv_active = False

        def _profile_available_bytes(self, pre_model_load_memory: int) -> int:
            return pre_model_load_memory

    module: Any = types.ModuleType("sglang.srt.mem_cache.kv_cache_configurator")
    module.KVCacheConfigurator = FakeKVCacheConfigurator
    return module


def _make_model_runner_module():
    class FakeModelRunner:
        device = "cuda"
        gpu_id = 0
        mem_fraction_static = 0.75
        mambaish_config = None

        def _profile_available_bytes(self, pre_model_load_memory: int) -> int:
            return pre_model_load_memory

    module: Any = types.ModuleType("sglang.srt.model_executor.model_runner")
    module.ModelRunner = FakeModelRunner
    return module


def _install_fake_torch(
    monkeypatch,
    total_memory: int,
    reserved_memory: int = 0,
    *,
    device_capacity_mb: Optional[float] = None,
    world_size: int = 1,
    reduced_capacity: Optional[int] = None,
):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    def all_reduce(tensor, *, op, group):
        assert op == "min"
        assert group == "cpu-group"
        if reduced_capacity is not None:
            tensor.value = min(tensor.value, reduced_capacity)

    torch: Any = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        get_device_properties=lambda _device: types.SimpleNamespace(
            total_memory=total_memory
        ),
        memory_reserved=lambda _device: reserved_memory,
    )
    torch.int64 = "int64"
    torch.tensor = lambda value, dtype: FakeTensor(value)
    torch.distributed = types.SimpleNamespace(
        ReduceOp=types.SimpleNamespace(MIN="min"),
        all_reduce=all_reduce,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    world_group = types.SimpleNamespace(
        world_size=world_size,
        cpu_group="cpu-group",
    )
    if device_capacity_mb is None:
        device_capacity_mb = total_memory / 1024**2
    modules: dict[str, dict[str, Any]] = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.distributed": {},
        "sglang.srt.distributed.parallel_state": {
            "get_world_group": lambda: world_group,
        },
        "sglang.srt.utils": {},
        "sglang.srt.utils.common": {
            "get_device_memory_capacity": lambda _device: device_capacity_mb,
        },
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)


def test_virtual_capacity_deducts_process_local_reserved_memory(
    monkeypatch,
):
    total_memory = 16 * 1024**3
    reserved_memory = 3 * 1024**3
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    expected = (
        math.ceil(total_memory * configurator.server_args.mem_fraction_static)
        - reserved_memory
    )
    assert configurator._profile_available_bytes(14) == expected
    assert configurator._profile_available_bytes(7) == expected


def test_virtual_capacity_preserves_mamba_reservation(monkeypatch):
    total_memory = 16 * 1024**3
    reserved_memory = 2 * 1024**3
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    configurator.mambaish_config = object()
    configurator._handle_max_mamba_cache = lambda capacity_gib: capacity_gib - 1

    expected = (
        math.ceil(total_memory * configurator.server_args.mem_fraction_static)
        - reserved_memory
        - 1024**3
    )
    assert configurator._profile_available_bytes(3) == expected


@pytest.mark.parametrize("version", ["0.5.13", "0.5.18", "0.5.20"])
@pytest.mark.parametrize("mode", ["prefill", "decode", "null"])
def test_native_pd_mamba_uses_physical_headroom_on_shared_gpu(monkeypatch, version, mode):
    mib = 1024**2
    gib = 1024 * mib
    total, peer, reserved = 24 * gib, 12 * gib, 8 * gib
    fraction = 0.9
    _install_fake_torch(monkeypatch, total, reserved)
    monkeypatch.setattr(sys.modules["torch"].cuda, "mem_get_info",
                        lambda device: (total - peer - reserved, total), raising=False)

    legacy = version == "0.5.13"
    expected_transport = "cuda_vmm" if version == "0.5.20" else "cuda_ipc"
    transport_reads: list[str] = []

    def mm_reservation(*, is_multimodal: bool, mm_feature_transport: str) -> float:
        assert not is_multimodal
        transport_reads.append(mm_feature_transport)
        return 0.0

    patch: SGLangLegacyVirtualKVCapacityPatch | SGLangVirtualKVCapacityPatch
    if legacy:
        monkeypatch.delitem(sys.modules, "sglang.srt.runtime_context", raising=False)
        config = types.ModuleType("sglang.srt.server_args")
        setattr(config, "get_global_server_args",
                lambda: types.SimpleNamespace(disaggregation_mode=mode))
        monkeypatch.setitem(sys.modules, config.__name__, config)
        module = _make_model_runner_module()
        owner = module.ModelRunner()
        owner.mem_fraction_static = fraction
        patch = SGLangLegacyVirtualKVCapacityPatch()
    else:
        _install_fake_runtime_context(monkeypatch, fraction)
        context = sys.modules["sglang.srt.runtime_context"]
        setattr(context, "get_disagg", lambda: types.SimpleNamespace(disaggregation_mode=mode))
        module = _make_kv_cache_configurator_module()
        owner = module.KVCacheConfigurator()
        module.mm_runtime_reservation_gb = mm_reservation
        owner.model_config = types.SimpleNamespace(is_multimodal=False)
        owner.server_args = types.SimpleNamespace(mm_feature_transport="cuda_ipc")
        if version == "0.5.20":
            module.get_mm = lambda: types.SimpleNamespace(mm_feature_transport="cuda_vmm")
        patch = SGLangVirtualKVCapacityPatch()

    owner.mambaish_config = object()
    allocated_mib: list[int] = []

    def size_mamba(available_gib):
        slots = math.floor(available_gib * (gib // mib) * 0.9 / 1.9)
        allocated_mib.append(slots)
        return available_gib - slots * mib / gib

    if legacy:
        owner.handle_max_mamba_cache = size_mamba
    else:
        owner._handle_max_mamba_cache = size_mamba

    if version == "0.5.18":
        def native_profile(owner, pre_model_load_memory: int) -> int:
            physical_gib = (total - peer - reserved) / gib
            headroom_gib = physical_gib - pre_model_load_memory * (1 - fraction)
            return int(size_mamba(headroom_gib) * gib)

        module.KVCacheConfigurator._profile_available_bytes = native_profile

    assert patch.patch_profile_available_bytes(module)
    attention_bytes = owner._profile_available_bytes(12)

    expected_mamba_mib = 6596 if mode == "null" else 1358
    assert allocated_mib == [expected_mamba_mib]
    assert attention_bytes == math.ceil(total * fraction) - reserved - expected_mamba_mib * mib
    assert transport_reads == ([expected_transport] if not legacy and mode != "null" else [])


def test_virtual_capacity_rejects_post_capture_sizing(monkeypatch):
    total_memory = 80 * 1024**3
    reserved_memory = 10 * 1024**3
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    configurator.post_capture_kv_active = True

    with pytest.raises(RuntimeError, match="post-capture KV sizing"):
        configurator._profile_available_bytes(3)


def test_virtual_capacity_uses_world_group_minimum(monkeypatch):
    total_memory = 16 * 1024**3
    reserved_memory = 2 * 1024**3
    peer_capacity = 7 * 1024**3
    _install_fake_torch(
        monkeypatch,
        total_memory,
        reserved_memory,
        world_size=2,
        reduced_capacity=peer_capacity,
    )
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    assert configurator._profile_available_bytes(3) == peer_capacity


def test_virtual_capacity_falls_back_when_peer_query_fails(monkeypatch):
    total_memory = 16 * 1024**3
    _install_fake_torch(
        monkeypatch,
        total_memory,
        world_size=2,
        reduced_capacity=-(1 << 63),
    )
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    assert configurator._profile_available_bytes(1234) == 1234


def test_virtual_capacity_falls_back_when_reserved_memory_query_fails(
    monkeypatch,
):
    total_memory = 16 * 1024**3
    _install_fake_torch(monkeypatch, total_memory)
    torch = sys.modules["torch"]

    def _raise_memory_query_error(_device):
        raise RuntimeError("memory query failed")

    torch.cuda.memory_reserved = _raise_memory_query_error
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    assert configurator._profile_available_bytes(1234) == 1234


def test_virtual_capacity_falls_back_for_non_gpu_device(monkeypatch):
    _install_fake_torch(monkeypatch, 16 * 1024**3)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    configurator.device = "cpu"
    assert configurator._profile_available_bytes(1234) == 1234


def test_virtual_capacity_patch_is_idempotent(monkeypatch):
    _install_fake_torch(monkeypatch, 16 * 1024**3)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True
    first = module.KVCacheConfigurator._profile_available_bytes
    assert patch.patch_profile_available_bytes(module) is True
    assert module.KVCacheConfigurator._profile_available_bytes is first


def test_legacy_virtual_capacity_still_patches_model_runner(monkeypatch):
    """SGLang 0.5.13-0.5.15 still profiles capacity on ModelRunner."""
    total_memory = 16 * 1024**3
    reserved_memory = 3 * 1024**3
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    module = _make_model_runner_module()

    patch = SGLangLegacyVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    runner = module.ModelRunner()
    expected = math.ceil(total_memory * runner.mem_fraction_static) - reserved_memory
    assert runner._profile_available_bytes(14) == expected


def _install_fake_runtime_context(monkeypatch, resolved_mem_fraction):
    """SGLang 0.5.17+ shape: the resolved value lives in the schedule bag.

    From 0.5.17 the resolution pipeline declares computed values into a
    side store that ``runtime_context.get_schedule()`` projects, and
    ``KVCacheConfigurator``'s own sizing reads
    ``get_schedule().mem_fraction_static``. ``server_args`` keeps the raw
    CLI value: ``None`` when ``--mem-fraction-static`` is not passed.
    """
    module = types.ModuleType("sglang.srt.runtime_context")
    schedule = types.SimpleNamespace(mem_fraction_static=resolved_mem_fraction)
    setattr(module, "get_schedule", lambda: schedule)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", module)


def test_virtual_capacity_engages_via_schedule_bag(monkeypatch):
    """0.5.17..0.5.20 default shape: server_args carries None, the
    schedule bag carries the resolved fraction. The hook must engage with
    the resolved value instead of falling back to native profiling (the
    #509 validation found every 0.5.20 serve taking the fallback)."""
    total_memory = 16 * 1024**3
    reserved_memory = 3 * 1024**3
    resolved = 0.78
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    _install_fake_runtime_context(monkeypatch, resolved)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    configurator.server_args = types.SimpleNamespace(mem_fraction_static=None)

    expected = math.ceil(total_memory * resolved) - reserved_memory
    assert configurator._profile_available_bytes(14) == expected


def test_virtual_capacity_prefers_resolved_over_raw_cli(monkeypatch):
    """0.5.17+ resolution may rescale an explicitly passed fraction (the
    attention-backend hook declares mem_fraction_static * 0.85 for long
    contexts) without writing server_args back. The hook must use the
    value the configurator's own sizing uses."""
    total_memory = 16 * 1024**3
    raw_cli = 0.9
    resolved = raw_cli * 0.85
    _install_fake_torch(monkeypatch, total_memory)
    _install_fake_runtime_context(monkeypatch, resolved)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    configurator.server_args = types.SimpleNamespace(
        mem_fraction_static=raw_cli)

    expected = math.ceil(total_memory * resolved)
    assert configurator._profile_available_bytes(14) == expected


def test_virtual_capacity_reads_server_args_without_runtime_context(
        monkeypatch):
    """0.5.16 shape: no runtime_context module exists and the resolved
    fraction sits on server_args. The presence probe must leave this
    arm on the server_args read."""
    total_memory = 16 * 1024**3
    reserved_memory = 1 * 1024**3
    _install_fake_torch(monkeypatch, total_memory, reserved_memory)
    monkeypatch.delitem(
        sys.modules, "sglang.srt.runtime_context", raising=False)
    module = _make_kv_cache_configurator_module()

    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_profile_available_bytes(module) is True

    configurator = module.KVCacheConfigurator()
    with pytest.raises(ImportError):
        import sglang.srt.runtime_context  # noqa: F401
    expected = (
        math.ceil(total_memory * configurator.server_args.mem_fraction_static)
        - reserved_memory
    )
    assert configurator._profile_available_bytes(14) == expected


@pytest.mark.parametrize("runtime_context", [False, True])
@pytest.mark.parametrize("precomputed_budget", [False, True])
def test_configure_rejects_unified_memory_before_pool_creation(
    monkeypatch, runtime_context, precomputed_budget,
):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    module = _make_kv_cache_configurator_module()
    calls = []

    def configure(owner, *, pre_model_load_memory):
        if not owner.memory_pool_config:
            calls.append("profile")
        calls.append("allocate")

    module.KVCacheConfigurator.configure = configure
    if runtime_context:
        module.get_memory = lambda: types.SimpleNamespace(enable_unified_memory=True)
    owner = module.KVCacheConfigurator()
    owner.server_args = types.SimpleNamespace(enable_unified_memory=not runtime_context)
    owner.memory_pool_config = object() if precomputed_budget else None
    patch = SGLangVirtualKVCapacityPatch()
    monkeypatch.setattr(patch, "initialize_version_info", lambda: True)
    assert patch.apply(module)
    with pytest.raises(RuntimeError, match="unified memory"):
        owner.configure(pre_model_load_memory=7)
    assert calls == []


@pytest.mark.parametrize("enabled,device", [(False, "cuda"), (True, "cpu")])
def test_configure_guard_preserves_disabled_and_cpu_paths(monkeypatch, enabled, device):
    monkeypatch.setenv("ENABLE_KVCACHED", str(enabled).lower())
    module = _make_kv_cache_configurator_module()
    sentinel = object()
    module.KVCacheConfigurator.configure = lambda owner, **kwargs: sentinel
    module.get_memory = lambda: pytest.fail("disabled path queried runtime context")
    owner = module.KVCacheConfigurator()
    owner.device = device
    assert SGLangVirtualKVCapacityPatch().patch_configure(module)
    assert owner.configure(pre_model_load_memory=7) is sentinel


def test_configure_guard_preserves_supported_call_and_is_idempotent(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    module = _make_kv_cache_configurator_module()
    module.get_memory = lambda: types.SimpleNamespace(enable_unified_memory=False)
    module.KVCacheConfigurator.configure = lambda owner, **kwargs: kwargs
    patch = SGLangVirtualKVCapacityPatch()
    assert patch.patch_configure(module)
    first = module.KVCacheConfigurator.configure
    assert patch.patch_configure(module)
    assert first is module.KVCacheConfigurator.configure
    assert module.KVCacheConfigurator().configure(pre_model_load_memory=7) == {
        "pre_model_load_memory": 7,
    }


def test_configure_rejects_post_capture_with_precomputed_budget(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    module = _make_kv_cache_configurator_module()
    module.KVCacheConfigurator.configure = lambda owner, **kwargs: pytest.fail("allocated")
    owner = module.KVCacheConfigurator()
    owner.post_capture_kv_active = True
    owner.memory_pool_config = object()
    assert SGLangVirtualKVCapacityPatch().patch_configure(module)
    with pytest.raises(RuntimeError, match="post-capture"):
        owner.configure(pre_model_load_memory=7)


def test_configure_guard_reports_missing_native_entrypoint():
    assert not SGLangVirtualKVCapacityPatch().patch_configure(
        _make_kv_cache_configurator_module()
    )


def test_configure_guard_does_not_hide_runtime_context_failure(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    module = _make_kv_cache_configurator_module()
    module.KVCacheConfigurator.configure = lambda owner, **kwargs: pytest.fail("allocated")

    def get_memory():
        raise RuntimeError("runtime context not initialized")

    module.get_memory = get_memory
    assert SGLangVirtualKVCapacityPatch().patch_configure(module)
    with pytest.raises(RuntimeError, match="runtime context not initialized"):
        module.KVCacheConfigurator().configure(pre_model_load_memory=7)


class _ForeignPagedAllocator:
    pass


def _platform(hook):
    return type("VendorPlatform", (), {"get_paged_allocator_cls": hook})()


def _raise_not_implemented(self):
    raise NotImplementedError


def _native_allocator_cls():
    from kvcached.integration.sglang.native_allocator import (
        build_native_paged_allocator_cls,
    )

    return build_native_paged_allocator_cls(
        _ForeignPagedAllocator, lambda: _ForeignPagedAllocator, lambda size, kvcache: True)


def _guarded_configure(monkeypatch, platform):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    module = _make_kv_cache_configurator_module()
    module.get_memory = lambda: types.SimpleNamespace(enable_unified_memory=False)
    module.KVCacheConfigurator.configure = lambda owner, **kwargs: "configured"
    if platform is not None:
        module.current_platform = platform
    assert SGLangVirtualKVCapacityPatch().patch_configure(module)
    return module.KVCacheConfigurator()


def test_configure_rejects_a_platform_paged_allocator(monkeypatch):
    # SGLang would build this class instead of the elastic allocator, over a
    # pool that maps pages on demand.
    owner = _guarded_configure(
        monkeypatch, _platform(lambda self: _ForeignPagedAllocator))
    with pytest.raises(RuntimeError, match="VendorPlatform.*_ForeignPagedAllocator"):
        owner.configure(pre_model_load_memory=7)


@pytest.mark.parametrize("platform", [
    None,                                          # SGLang without platforms
    _platform(lambda self: None),                  # 1.0.0 in-tree default
    _platform(_raise_not_implemented),             # 0.5.20 base hook
    _platform(lambda self: _native_allocator_cls()),  # kvcached's own platform
])
def test_configure_accepts_allocators_kvcached_backs(monkeypatch, platform):
    owner = _guarded_configure(monkeypatch, platform)
    assert owner.configure(pre_model_load_memory=7) == "configured"


def test_configure_leaves_a_platform_allocator_alone_without_kvcached(monkeypatch):
    owner = _guarded_configure(
        monkeypatch, _platform(lambda self: _ForeignPagedAllocator))
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert owner.configure(pre_model_load_memory=7) == "configured"
