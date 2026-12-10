# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path


def test_virtual_capacity_patch_runs_after_memory_pool_aliases():
    autopatch_path = (
        Path(__file__).parents[1]
        / "kvcached"
        / "integration"
        / "sglang"
        / "autopatch.py"
    )
    tree = ast.parse(autopatch_path.read_text(encoding="utf-8"))

    patch_sglang = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_patch_sglang"
    )
    registration_calls = [
        node
        for node in ast.walk(patch_sglang)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "register_patches_with_versions"
    ]
    assert len(registration_calls) == 1

    registration = registration_calls[0]
    assert len(registration.args) == 1
    patch_list = registration.args[0]
    assert isinstance(patch_list, ast.List)

    patch_names = []
    patch_versions = {}
    for entry in patch_list.elts:
        assert isinstance(entry, ast.Tuple) and len(entry.elts) == 2
        constructor = entry.elts[0]
        assert isinstance(constructor, ast.Call)
        assert isinstance(constructor.func, ast.Name)
        patch_name = constructor.func.id
        patch_names.append(patch_name)

        version = entry.elts[1]
        if isinstance(version, ast.Constant):
            patch_versions[patch_name] = version.value

    assert patch_versions["DeepSeekV4PoolStatsPatch"] == ">=0.5.20"
    assert patch_versions["DeepSeekV4FullPoolCheckPatch"] == patch_versions["DeepSeekV4PoolStatsPatch"]
    assert patch_names.index("DeepSeekV4PoolStatsPatch") > patch_names.index("DeepSeekV4SWAAllocatorPatch")

    legacy_virtual_index = patch_names.index(
        "SGLangLegacyVirtualKVCapacityPatch"
    )
    virtual_index = patch_names.index("SGLangVirtualKVCapacityPatch")
    assert patch_versions["QSAIndexPatch"] == "==0.5.20 || 0.5.24.dev1+gcd1dc28 || 1.0.0"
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

    assert patch_versions["DeepSeekV4KVPoolPatch"] == ">=0.5.13"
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
