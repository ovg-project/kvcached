# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in AscendCL rollback tests on an idle, explicitly selected device."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.getenv("KVCACHED_RUN_ASCEND_TESTS") != "1",
                    reason="requires KVCACHED_RUN_ASCEND_TESTS=1")
def test_ascend_vmm_failure(tmp_path):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    assert all(d.isdigit() for d in visible), "Select an idle Ascend device"
    home = os.getenv("ASCEND_HOME_PATH") or os.environ["ASCEND_HOME"]
    shim = tmp_path / "ascend_vmm_faults.so"
    source = Path(__file__).parent / "native" / "ascend_vmm_faults.cpp"
    subprocess.run([
        os.getenv("CXX", "c++"), "-std=c++17", "-shared", "-fPIC", "-O2", "-I",
        str(Path(home) / "include"), str(source), "-ldl", "-o", str(shim)
    ], check=True)
    env = dict(os.environ, LD_PRELOAD=str(shim),
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path),
               KVCACHED_IPC_NAME=f"ascend-fault-{os.getpid()}",
               ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Ascend rollback passed" in result.stdout
    assert "skipping final pool cleanup" in result.stderr


def _exercise():
    # Do not propagate the preload library to any subprocesses of torch_npu.
    os.environ.pop("LD_PRELOAD", None)
    driver = ctypes.CDLL(None)
    driver.kvcached_ascend_sampled_free.restype = ctypes.c_size_t
    arm = driver.kvcached_ascend_arm
    arm.argtypes = [ctypes.c_int] * 3
    for fail in (driver.kvcached_ascend_fail_unmap, driver.kvcached_ascend_fail_release,
                 driver.kvcached_ascend_fail_device):
        fail.argtypes = [ctypes.c_int]
        fail.restype = None

    import torch
    import torch_npu  # noqa: F401

    from kvcached import vmm_ops as vmm

    page = 2 * 1024 * 1024
    device = "npu:0"
    torch.npu.set_device(0)

    def create():
        return vmm.create_kv_tensors(4 * page, 1, device, 1, 1)[0]

    # Rollback must release the handle and resample global headroom. HBM
    # available to the driver can change independently of this process.
    vmm.init_kvcached(device, page, False)
    try:
        initial_budget = vmm.physical_budget_state()["budget_bytes"]
        initial_free = driver.kvcached_ascend_sampled_free()
        assert initial_free > 0
        for size in (page, 2 * page):
            arm(0, 3, 0)
            with pytest.raises(RuntimeError, match="physical page map"):
                vmm.create_kv_tensors(8 * page, 1, device, 1, 1, page_size=size)
            assert driver.kvcached_ascend_hits() == 1
            assert driver.kvcached_ascend_unmaps() == 2
            assert driver.kvcached_ascend_releases() == 1
            assert not vmm.kv_tensors_created()
            assert driver.kvcached_ascend_allocations() == driver.kvcached_ascend_frees() == 1
            state = vmm.physical_budget_state()
            sampled = driver.kvcached_ascend_sampled_free()
            assert sampled > 0 and state["instance_charged_bytes"] == 0
            assert state["budget_bytes"] - initial_budget == sampled - initial_free
        arm(0, 0, 0)
        assert create().device.index == 0
        assert vmm.kv_tensors_created()
        assert vmm.kv_mapping_page_size() == page
    finally:
        arm(0, 0, 0)
        vmm.shutdown_kvcached()

    # Fail in the second layer, then fail once while rolling back the
    # incomplete layer or the one already built. Shutdown must resume cleanup
    # without issuing a second unmap for any successfully retired page.
    for fail_at in (1, 3, 5):
        vmm.init_kvcached(device, page, False)
        try:
            initial_budget = vmm.physical_budget_state()["budget_bytes"]
            arm(0, 7, 0)
            driver.kvcached_ascend_fail_unmap(fail_at)
            with pytest.raises(RuntimeError, match="rollback failed"):
                vmm.create_kv_tensors(4 * page, 1, device, 2, 1)
            assert driver.kvcached_ascend_hits() == 2
            assert not vmm.kv_tensors_created()
            assert vmm.physical_budget_state()["budget_bytes"] == initial_budget - page
            with pytest.raises(RuntimeError, match="rollback failed"):
                create()
        finally:
            vmm.shutdown_kvcached()
        assert driver.kvcached_ascend_allocations() == driver.kvcached_ascend_frees() == 1
        assert driver.kvcached_ascend_attempts() == 7
        assert driver.kvcached_ascend_unmaps() == 6
        assert driver.kvcached_ascend_releases() == 2
        arm(0, 0, 0)

    # A failed physical release must keep the reservation charged and prevent
    # reusing this pool. Shutdown can retry release after the injected failure.
    vmm.init_kvcached(device, page, False)
    try:
        initial_budget = vmm.physical_budget_state()["budget_bytes"]
        arm(0, 3, 0)
        driver.kvcached_ascend_fail_release(1)
        with pytest.raises(RuntimeError, match="physical page release"):
            create()
        assert driver.kvcached_ascend_hits() == 2
        assert not vmm.kv_tensors_created()
        assert vmm.physical_budget_state()["budget_bytes"] == initial_budget - page
        with pytest.raises(RuntimeError, match="rollback failed"):
            create()
    finally:
        arm(0, 0, 0)
        vmm.shutdown_kvcached()

    # Rebuild the pool and exercise both private-page failure sites. Only
    # explicit OOM may be reported as a retryable bounded-capacity miss.
    vmm.init_kvcached(device, page, False)
    try:
        tensor = create()
        assert vmm.map_to_kv_tensors([0])
        live = tensor[:32]
        live.fill_(37)
        torch.npu.synchronize()

        def charged():
            return vmm.physical_budget_state()["instance_charged_bytes"]

        before = charged()
        assert before == page
        offsets = [page, 2 * page]
        for alloc_at, map_at in [(2, 0), (0, 2)]:
            for oom in [False, True]:
                status = arm(alloc_at, map_at, oom)
                with pytest.raises(RuntimeError) as exc:
                    vmm.map_to_kv_tensors_with_result(offsets, bounded=True)
                assert driver.kvcached_ascend_hits() == 1
                assert f"AscendCL error {status}" in str(exc.value)
                assert ("capacity_exhausted:" in str(exc.value)) == oom
                assert charged() == before
                assert live.cpu().tolist() == [37] * 32
                arm(0, 0, 0)
                assert vmm.map_to_kv_tensors_with_result(
                    offsets, bounded=True) == (True, offsets)
                assert charged() == before + 2 * page
                assert vmm.unmap_from_kv_tensors(offsets)
                assert charged() == before

        # A failed prepare must undo earlier pages, including their data.
        assert vmm.map_to_kv_tensors(offsets)
        for offset, value in zip(offsets, (53, 71)):
            tensor[offset:offset + 32].fill_(value)
        torch.npu.synchronize()
        for stage in ("unmap", "remap"):
            arm(0, 2 if stage == "remap" else 0, 0)
            if stage == "unmap":
                driver.kvcached_ascend_fail_unmap(2)
            with pytest.raises(RuntimeError, match="physical page unmap"):
                vmm.prepare_unmap_from_kv_tensors(offsets, "fail-" + stage)
            assert driver.kvcached_ascend_hits() == 1
            assert charged() == before + 2 * page
            for offset, value in zip(offsets, (53, 71)):
                assert tensor[offset:offset + 32].cpu().tolist() == [value] * 32
            assert live.cpu().tolist() == [37] * 32

        # Abort is rejected once commit starts, even if only one handle was released.
        arm(0, 0, 0)
        tx = "partial-commit"
        assert vmm.prepare_unmap_from_kv_tensors(offsets, tx)
        driver.kvcached_ascend_fail_release(2)
        with pytest.raises(RuntimeError, match="physical page release"):
            vmm.commit_unmap_from_kv_tensors(tx)
        assert driver.kvcached_ascend_hits() == 1
        assert charged() == before + page
        with pytest.raises(RuntimeError, match="cannot abort"):
            vmm.abort_unmap_from_kv_tensors(tx)
        assert vmm.commit_unmap_from_kv_tensors(tx)
        assert vmm.commit_unmap_from_kv_tensors(tx)
        assert charged() == before
        assert live.cpu().tolist() == [37] * 32
        assert vmm.unmap_from_kv_tensors([0])
        assert charged() == 0
    finally:
        arm(0, 0, 0)
        torch.npu.synchronize()
        vmm.shutdown_kvcached()

    # Binding must fail before even the first group is destroyed. Confirm
    # both data and accounting survive, then retry the identical operation.
    for reinit in (False, True):
        arm(0, 0, 0)
        vmm.init_kvcached(device, page, False)
        tensor = create()
        vmm.create_kv_tensors(4 * page, 1, device, 1, 1, group_id=1)
        assert vmm.map_to_kv_tensors([0])
        tensor[:32].fill_(41)
        torch.npu.synchronize()

        def close(reinit=reinit):
            if reinit:
                vmm.init_kvcached(device, page, False)
            else:
                vmm.shutdown_kvcached()

        # Installing the private page already unmapped its placeholder.
        attempts = driver.kvcached_ascend_attempts()
        driver.kvcached_ascend_fail_device(1)
        try:
            with pytest.raises(RuntimeError, match="aclrtGetDevice"):
                close()
        finally:
            driver.kvcached_ascend_fail_device(0)
        assert driver.kvcached_ascend_hits() == 1
        assert driver.kvcached_ascend_attempts() == attempts
        assert driver.kvcached_ascend_frees() == 0
        assert vmm.kv_tensors_created(0) and vmm.kv_tensors_created(1)
        assert vmm.physical_budget_state()["instance_charged_bytes"] == page
        assert tensor[:32].cpu().tolist() == [41] * 32
        close()
        assert driver.kvcached_ascend_frees() == driver.kvcached_ascend_allocations() == 3
        if reinit:
            vmm.shutdown_kvcached()

    # Fail the allocator's device query at exit with a live group.
    # The parent checks that cleanup was skipped and the process exited cleanly.
    vmm.init_kvcached(device, page, False)
    create()
    driver.kvcached_ascend_fail_device(1)


if __name__ == "__main__":
    _exercise()
    print("Ascend rollback passed")
