# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType

import pytest


def _registered(monkeypatch, version):
    from kvcached.integration.sglang import autopatch

    manager = autopatch.PatchManager("sglang")
    monkeypatch.setenv("KVCACHED_AUTOPATCH", "1")
    monkeypatch.setattr(manager.version_manager, "detect_version", lambda _: version)
    monkeypatch.setattr(autopatch, "PatchManager", lambda _: manager)
    monkeypatch.setattr(autopatch, "enable_kvcached", lambda: False)
    monkeypatch.setattr(manager, "apply_all_patches", lambda: {})
    autopatch._patch_sglang(ModuleType("sglang"))
    return {type(patch).__name__: spec for patch, spec in manager.patches}


@pytest.mark.parametrize("version,enabled", [
    ("0.5.20", True), ("0.5.21", False), ("0.5.23", False),
    ("0.5.24.dev1+gcd1dc28", True),
    ("1.0.0", True), ("1.0.0+cu130", True), ("1.0.1", True), ("1.0.1+cu130", True),
])
def test_qsa_is_separate_from_engine_support(monkeypatch, version, enabled):
    patches = _registered(monkeypatch, version)
    assert "ElasticAllocatorPatch" in patches
    assert ("QSAIndexPatch" in patches) is enabled


def test_unrecognized_qsa_preview_registers_no_patches(monkeypatch):
    assert not _registered(monkeypatch, "0.5.24.dev1+g123")


@pytest.mark.parametrize("version", ["1.0.1rc1", "1.0.2"])
def test_qsa_does_not_expand_the_release_window(monkeypatch, version):
    assert not _registered(monkeypatch, version)


def test_virtual_capacity_patch_runs_after_memory_pool_aliases(monkeypatch):
    patch_versions = _registered(monkeypatch, "1.0.0")
    patch_names = list(patch_versions)

    assert patch_versions["DeepSeekV4PoolStatsPatch"] == ">=0.5.20"
    assert patch_versions["DeepSeekV4FullPoolCheckPatch"] == patch_versions["DeepSeekV4PoolStatsPatch"]
    assert patch_names.index("DeepSeekV4PoolStatsPatch") > patch_names.index("DeepSeekV4SWAAllocatorPatch")

    legacy_virtual_index = patch_names.index(
        "SGLangLegacyVirtualKVCapacityPatch"
    )
    virtual_index = patch_names.index("SGLangVirtualKVCapacityPatch")
    assert patch_names.index("ElasticHybridLinearKVPoolPatch") < patch_names.index("QSAIndexPatch") < virtual_index
    assert patch_names.index("ElasticAllocatorPatch") < patch_names.index(
        "ElasticSWAAllocatorPatch"
    )
    assert patch_versions["ElasticSWAAllocatorPatch"] == ">=0.5.13"
    assert patch_names.index("ElasticSWAAllocatorPatch") < patch_names.index(
        "DeepSeekV4SWAAllocatorPatch"
    )
    for pool_patch in (
        "ElasticMemoryPoolPatch",
        "ElasticMLAMemoryPoolPatch",
        "ElasticMambaPoolPatch",
        "ElasticHybridLinearKVPoolPatch",
        "DeepSeekV4RuntimeReservationPatch",
        "DeepSeekV4KVPoolPatch",
        "DeepSeekV4SWAAllocatorPatch",
        "DeepSeekV4RunnerOwnershipPatch",
        "DeepSeekV4RequestStatePatch",
    ):
        assert patch_names.index(pool_patch) < legacy_virtual_index
        assert patch_names.index(pool_patch) < virtual_index

    assert patch_versions["DeepSeekV4KVPoolPatch"] == ">=0.5.20"
    assert patch_versions["DeepSeekV4SWAAllocatorPatch"] == ">=0.5.13"
    assert patch_versions["DeepSeekV4RunnerOwnershipPatch"] == ">=0.5.13"
    assert patch_versions["DeepSeekV4RequestStatePatch"] == ">=0.5.20"
    assert patch_versions["DeepSeekV4RequestAdmissionPatch"] == ">=0.5.20"
    assert patch_names.index("DeepSeekV4RequestAdmissionPatch") > virtual_index
    assert patch_names.index("DeepSeekV4RunnerOwnershipPatch") > patch_names.index(
        "DeepSeekV4KVPoolPatch"
    )
    assert (
        patch_versions["SGLangLegacyVirtualKVCapacityPatch"]
        == ">=0.5.13,<0.5.16"
    )
    assert patch_versions["SGLangVirtualKVCapacityPatch"] == ">=0.5.16"
    assert patch_names.index("ResidentDSAPoolPatch") > virtual_index

    # PureSWA's completion hook uses the policy installed on its base class.
    assert patch_versions["PureSWARadixCacheLimitPatch"] == ">=0.5.15,<0.5.21.dev0"
    assert patch_names.index("RadixCacheLimitPatch") < patch_names.index("PureSWARadixCacheLimitPatch")

    # The capacity-miss wrappers read the 0.5.20 batch and request shapes
    # and must run after the pool aliases they rely on.
    for miss_patch in ("ScheduleBatchCapacityMissPatch", "SchedulerCapacityMissPatch"):
        assert patch_versions[miss_patch] == ">=0.5.20"
        assert patch_names.index(miss_patch) > patch_names.index(
            "ElasticHybridLinearKVPoolPatch"
        )
    # The shared budget reads the pools the miss wrappers roll back, and its
    # reduce precedes theirs in a round, so it registers right after them.
    assert patch_versions["SchedulerSharedBudgetPatch"] == ">=0.5.13"
    assert patch_names.index("SchedulerSharedBudgetPatch") == (
        patch_names.index("SchedulerCapacityMissPatch") + 1
    )
