# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Ascend VMM integration tests. Use an idle device, without pytest-xdist.

ASCEND_RT_VISIBLE_DEVICES=0 KVCACHED_RUN_ASCEND_TESTS=1 \
    python -m pytest -qs tests/test_ascend_vmm.py

For the multi-device tests, select at least two devices and additionally set
KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS=1. No model or inference engine is needed.
"""

import ctypes
import gc
import json
import multiprocessing
import os
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import pytest

_MIB = 1 << 20
_PAGE = 2 * _MIB

pytestmark = pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_TESTS") != "1",
    reason="Ascend hardware tests require KVCACHED_RUN_ASCEND_TESTS=1",
)


@pytest.fixture(autouse=True)
def isolated_device(tmp_path, monkeypatch):
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    assert all(dev.isdigit() for dev in visible), "Select an idle ASCEND_RT_VISIBLE_DEVICES list"
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    return visible


@pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS") != "1",
    reason="requires an explicitly selected multi-device visibility list",
)
def test_physical_keys_are_distinct_and_visibility_stable(isolated_device):
    visible = isolated_device
    assert len(visible) >= 2
    script = """
import json, torch, torch_npu
from kvcached import _C
keys = []
for device in range(torch.npu.device_count()):
    torch.npu.set_device(device)
    keys.append(_C.current_device_pci_bus_id())
print('PHYSICAL_KEYS=' + json.dumps(keys), flush=True)
"""

    def query(selection):
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(selection),
                   PYTHONPATH=os.pathsep.join(sys.path))
        output = subprocess.check_output([sys.executable, "-c", script], env=env,
                                         text=True, timeout=120)
        return json.loads(next(line.split("=", 1)[1] for line in output.splitlines()
                               if line.startswith("PHYSICAL_KEYS=")))

    keys = query(visible)
    assert len(keys) == len(visible) and len(set(keys)) == len(keys)
    for index in sorted({0, 1, len(visible) - 1}):
        assert query([visible[index]]) == [keys[index]]
    assert query(visible[-2:]) == keys[-2:]


@pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS") != "1",
    reason="requires a second visible NPU",
)
@pytest.mark.parametrize("pool,caller", [(0, 1), (1, 0)])
def test_first_kv_tensor_uses_pool_device(isolated_device, pool, caller):
    import torch
    import torch_npu  # noqa: F401

    from kvcached import vmm_ops as vmm

    assert len(isolated_device) >= 2
    original = torch.npu.current_device()
    device = f"npu:{pool}"
    vmm.init_kvcached(device, _PAGE, False)
    try:
        assert not vmm.kv_tensors_created()
        pool_key = vmm.current_device_pci_bus_id()
        # Initialization selects the pool device. Switch only after it returns.
        torch.npu.set_device(caller)
        caller_key = vmm.current_device_pci_bus_id()
        assert caller_key != pool_key
        assert torch.npu.current_device() == caller

        tensor = vmm.create_kv_tensors(4 * _PAGE, 1, device, 1, 1)[0]

        assert vmm.current_device_pci_bus_id() == caller_key
        assert torch.npu.current_device() == caller
        assert tensor.device == torch.device(device)
    finally:
        vmm.shutdown_kvcached()
        torch.npu.set_device(original)


@pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS") != "1",
    reason="requires a second visible NPU",
)
def test_pool_binding_restores_callers_device(isolated_device):
    import torch
    import torch_npu  # noqa: F401

    from kvcached import vmm_ops as vmm

    assert len(isolated_device) >= 2
    torch.npu.set_device(0)
    caller = vmm.current_device_pci_bus_id()
    vmm.init_kvcached("npu:1", _PAGE, False)
    try:
        tensor = vmm.create_kv_tensors(4 * _PAGE, 1, "npu:1", 1, 1)[0]
        assert vmm.map_to_kv_tensors([0])
        tensor[:32].fill_(17)
        torch.npu.synchronize()

        def transact(offset):
            before = vmm.current_device_pci_bus_id()
            assert vmm.map_to_kv_tensors([offset])
            assert vmm.current_device_pci_bus_id() == before
            assert vmm.unmap_from_kv_tensors([offset])
            assert vmm.current_device_pci_bus_id() == before

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(transact, _PAGE).result(timeout=20)
        torch.npu.set_device(0)
        transact(2 * _PAGE)
        assert vmm.current_device_pci_bus_id() == caller
        assert vmm.physical_budget_state()["instance_charged_bytes"] == _PAGE
        torch.npu.set_device(1)
        assert tensor[:32].cpu().tolist() == [17] * 32
        assert vmm.unmap_from_kv_tensors([0])
        assert vmm.physical_budget_state()["instance_charged_bytes"] == 0
    finally:
        torch.npu.set_device(1)
        torch.npu.synchronize()
        torch.npu.set_device(0)
        vmm.shutdown_kvcached()
        assert vmm.current_device_pci_bus_id() == caller


@pytest.fixture
def native():
    import torch
    import torch_npu  # noqa: F401

    from kvcached import vmm_ops

    assert torch.npu.is_available()
    torch.npu.set_device(0)
    try:
        yield torch, vmm_ops
    finally:
        torch.npu.synchronize()
        vmm_ops.shutdown_kvcached()


def test_native_nd_fp8_views_survive_partial_retirement(native):
    """Raw storage and dtype views must both use ACL_FORMAT_ND."""
    import torch_npu

    torch, vmm = native
    vmm.init_kvcached("npu:0", _PAGE, False)
    tensor = vmm.create_kv_tensors(4 * _PAGE, 1, "npu:0", 1, 1, unified_pool=True)[0]
    address = tensor.data_ptr()
    assert torch_npu.get_npu_format(tensor) == 2
    fp8 = tensor.view(torch.float8_e4m3fn)
    assert torch_npu.get_npu_format(fp8) == 2
    alias = tensor.view(torch.uint8)
    del tensor
    gc.collect()
    assert fp8.data_ptr() == alias.data_ptr() == address
    assert vmm.map_to_kv_tensors([0, _PAGE])
    alias[:32].fill_(23)
    alias[_PAGE:_PAGE + 32].fill_(37)
    torch.npu.synchronize()
    assert vmm.unmap_from_kv_tensors([0])
    assert alias[_PAGE:_PAGE + 32].cpu().tolist() == [37] * 32
    assert vmm.map_to_kv_tensors([0])
    alias[:32].fill_(41)
    assert alias[:32].cpu().tolist() == [41] * 32
    assert fp8.data_ptr() == alias.data_ptr() == address
    torch.npu.synchronize()
    assert vmm.unmap_from_kv_tensors([0, _PAGE])


@pytest.mark.parametrize("contiguous,buffers", [(False, 1), (False, 2), (True, 1), (True, 2)])
def test_partial_reclaim_preserves_live_pages_and_virtual_addresses(native, contiguous, buffers):
    torch, vmm = native
    layers = 2
    vmm.init_kvcached("npu:0", _PAGE, contiguous)
    tensors = vmm.create_kv_tensors(8 * _PAGE, 2, "npu:0", layers, buffers, page_size=_PAGE)
    assert len(tensors) == (1 if contiguous else layers)
    addresses = [tensor.data_ptr() for tensor in tensors]
    charge = _PAGE * layers * buffers
    stride = charge if contiguous else _PAGE
    assert vmm.kv_mapping_page_size() == stride

    def charged():
        return vmm.physical_budget_state()["instance_charged_bytes"]

    # Byte views keep VMM offsets independent of the original element width.
    # Contiguous mappings bundle every layer and plane. Per-layer K and V
    # occupy opposite halves of each tensor when buffers == 2.
    starts = range(0, charge, _PAGE) if contiguous else range(0, 8 * _PAGE, 8 * _PAGE // buffers)
    views = [tensor.view(torch.uint8) for tensor in tensors]
    slices = [(view[start:start + 32], view[start + stride:start + stride + 32])
              for view in views for start in starts]
    initial = charged()
    assert vmm.map_to_kv_tensors([0, stride])
    assert charged() == initial + 2 * charge
    for i, (cold, live) in enumerate(slices):
        cold.fill_(17 + i)
        live.fill_(23 + i)
    torch.npu.synchronize()
    assert vmm.unmap_from_kv_tensors([0])
    assert charged() == initial + charge
    for i, (_, live) in enumerate(slices):
        assert live.cpu().tolist() == [23 + i] * 32
    assert vmm.map_to_kv_tensors([0])
    assert [tensor.data_ptr() for tensor in tensors] == addresses
    for i, (cold, _) in enumerate(slices):
        cold.fill_(31 + i)
    torch.npu.synchronize()
    assert vmm.prepare_unmap_from_kv_tensors([stride], "ascend-abort")
    assert vmm.abort_unmap_from_kv_tensors("ascend-abort")
    assert charged() == initial + 2 * charge
    for i, (cold, live) in enumerate(slices):
        assert cold.cpu().tolist() == [31 + i] * 32
        assert live.cpu().tolist() == [23 + i] * 32
    torch.npu.synchronize()
    assert vmm.unmap_from_kv_tensors([0, stride])
    assert charged() == initial


def test_graph_replay_after_retire_and_rebind(native):
    """One capture must read the new mapping, without corrupting the live page."""
    torch, vmm = native
    vmm.init_kvcached("npu:0", _PAGE, False)
    raw = vmm.create_kv_tensors(3 * _PAGE, 1, "npu:0", 1, 1)[0]
    assert vmm.map_to_kv_tensors([0, _PAGE])
    live, slot, other = [raw[i * _PAGE:i * _PAGE + 512].view(torch.float32)
                         for i in range(3)]
    ptr = slot.data_ptr()
    live.fill_(17)
    slot.fill_(11)
    output = torch.empty_like(live)
    torch.add(live, slot, out=output)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        torch.add(live, slot, out=output)

    def replay(value):
        assert slot.data_ptr() == ptr
        output.fill_(-1)
        graph.replay()
        torch.npu.synchronize()
        assert output.cpu().tolist() == [17 + value] * 128
        assert live.cpu().tolist() == [17] * 128

    try:
        replay(11)
        assert vmm.prepare_unmap_from_kv_tensors([_PAGE], "abort-replay")
        assert vmm.abort_unmap_from_kv_tensors("abort-replay")
        replay(11)
        for value in (31, 41, 51):
            # No graph or kernel may access slot between unmap and rebind.
            torch.npu.synchronize()
            assert vmm.unmap_from_kv_tensors([_PAGE])
            assert vmm.physical_budget_state()["instance_charged_bytes"] == _PAGE
            assert vmm.map_to_kv_tensors([2 * _PAGE])
            other.fill_(73)
            assert vmm.map_to_kv_tensors([_PAGE])
            slot.fill_(value)
            replay(value)
            assert other.cpu().tolist() == [73] * 128
            torch.npu.synchronize()
            assert vmm.unmap_from_kv_tensors([2 * _PAGE])
    finally:
        torch.npu.synchronize()
        graph.reset()
    assert vmm.unmap_from_kv_tensors([0, _PAGE])
    assert vmm.physical_budget_state()["instance_charged_bytes"] == 0


def test_physical_release_and_remap_driver_hbm(native):
    """Measure device-wide free HBM independently of the kvcached ledger."""
    torch, vmm = native
    amount, tolerance = 256 * _MIB, 8 * _MIB
    query = ctypes.CDLL("libascendcl.so").aclrtGetMemInfo
    query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),
                      ctypes.POINTER(ctypes.c_size_t)]
    query.restype = ctypes.c_int

    def free_hbm(label):
        torch.npu.synchronize()
        samples = []
        for _ in range(5):
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            status = query(1, ctypes.byref(free), ctypes.byref(total))  # ACL_HBM_MEM
            assert status == 0, f"aclrtGetMemInfo failed: {status}"
            assert 0 < free.value <= total.value
            samples.append(free.value)
            time.sleep(0.02)
        print(f"aclrtGetMemInfo free bytes ({label}): {samples}", flush=True)
        assert max(samples) - min(samples) <= tolerance, "Unstable device-wide HBM"
        return statistics.median(samples)

    vmm.init_kvcached("npu:0", _PAGE, False)
    raw = vmm.create_kv_tensors(amount + _PAGE, 2, "npu:0", 1, 1)[0]
    tensor = raw.view(torch.bfloat16)
    address = tensor.data_ptr()
    offsets = list(range(_PAGE, amount + _PAGE, _PAGE))
    payload = tensor[_PAGE // tensor.element_size():]
    assert payload.numel() * payload.element_size() == amount
    assert vmm.map_to_kv_tensors([0])
    tensor[:32].fill_(17)
    assert tensor[:32].cpu().tolist() == [17] * 32
    baseline = free_hbm("live guard only")
    assert vmm.map_to_kv_tensors(offsets)
    payload.fill_(23)
    mapped = free_hbm("mapped")
    assert abs(baseline - mapped - amount) <= tolerance
    # prepare detaches the mappings but retains the handles for rollback.
    assert vmm.prepare_unmap_from_kv_tensors(offsets, "release")
    prepared = free_hbm("prepared")
    assert abs(prepared - mapped) <= tolerance
    assert vmm.commit_unmap_from_kv_tensors("release")
    released = free_hbm("committed")
    assert abs(released - mapped - amount) <= tolerance
    assert tensor[:32].cpu().tolist() == [17] * 32
    assert vmm.map_to_kv_tensors(offsets)
    payload.fill_(31)
    remapped = free_hbm("remapped")
    assert abs(released - remapped - amount) <= tolerance
    assert raw.data_ptr() == tensor.data_ptr() == address
    assert payload[:32].cpu().tolist() == payload[-32:].cpu().tolist() == [31] * 32
    assert tensor[:32].cpu().tolist() == [17] * 32
    torch.npu.synchronize()
    assert vmm.unmap_from_kv_tensors([0, *offsets])


def test_worker_thread_uses_pool_device(native):
    """Query the budget and exercise page mapping from fresh threads."""
    torch, vmm = native
    vmm.init_kvcached("npu", _PAGE, False)
    # Even the initial capacity sample can run before a worker has a context.
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(vmm.physical_budget_state).result(timeout=20)["budget_bytes"] > 0
    tensor = vmm.create_kv_tensors(4 * _PAGE, 1, "npu:0", 1, 1)[0]
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(vmm.map_to_kv_tensors, [0]).result(timeout=20)
        tensor[:32].fill_(42)
        assert tensor[:32].cpu().tolist() == [42] * 32
        assert executor.submit(vmm.unmap_from_kv_tensors, [0]).result(timeout=20)
    assert vmm.physical_budget_state()["instance_charged_bytes"] == 0


def test_background_reserve_and_trim(native):
    """Exercise the actual C++ preallocator thread, not a mocked Python callback."""
    torch, vmm = native
    vmm.init_kvcached("npu:0", _PAGE, False)
    vmm.create_kv_tensors(4 * _PAGE, 1, "npu:0", 1, 1)
    pool = vmm.PageAllocator(1, 4 * _PAGE, _PAGE, num_kv_buffers=1,
                             contiguous_layout=False, enable_page_prealloc=True,
                             ipc_name=f"ascend-prealloc-{os.getpid()}")
    try:
        pool.start_prealloc_thread()
        deadline = time.monotonic() + 10
        while pool.get_num_reserved_pages() == 0 and time.monotonic() < deadline:
            assert pool.get_transaction_state()["state"] == "HEALTHY"
            time.sleep(0.01)
        assert pool.get_num_reserved_pages() > 0
    finally:
        pool.stop_prealloc_thread()
        pool.trim()
        pool.release_shared_segment()
    assert vmm.physical_budget_state()["instance_charged_bytes"] == 0


def _capacity_worker(connection):
    """Use the same device and budget ledger in a separate address space."""
    try:
        import torch
        import torch_npu  # noqa: F401

        from kvcached import vmm_ops as vmm

        torch.npu.set_device(0)
        vmm.init_kvcached("npu:0", _PAGE, False, instance_name="recipient")
        try:
            tensor = vmm.create_kv_tensors(4 * _PAGE, 2, "npu:0", 1, 1)[0]
            assert vmm.set_instance_budget_limit(0, 1) == "applied"
            with pytest.raises(RuntimeError, match="capacity_exhausted"):
                vmm.map_to_kv_tensors([0])
            state = vmm.physical_budget_state()
            assert state["instance_charged_bytes"] == 0
            assert state["charged_bytes"] == 2 * _PAGE
            connection.send(vmm.current_device_pci_bus_id())
            assert connection.recv() == "grow"
            assert vmm.set_instance_budget_limit(_PAGE, 2) == "applied"
            assert vmm.map_to_kv_tensors([0])
            tensor[:32].fill_(71)
            assert tensor[:32].cpu().tolist() == [71] * 32
            assert vmm.physical_budget_state()["charged_bytes"] == 2 * _PAGE
            connection.send("mapped")
            assert connection.recv() == "release"
            torch.npu.synchronize()
            assert vmm.unmap_from_kv_tensors([0])
            connection.send("released")
        finally:
            torch.npu.synchronize()
            vmm.shutdown_kvcached()
    except BaseException:
        connection.send({"error": traceback.format_exc()})
        raise
    finally:
        connection.close()


def test_two_processes_rebalance_capacity_without_rewriting_live_kv(native):
    """Shift one page of quota between instances by updating their limits separately."""
    torch, vmm = native
    vmm.init_kvcached("npu:0", _PAGE, False, instance_name="donor")
    tensor = vmm.create_kv_tensors(4 * _PAGE, 2, "npu:0", 1, 1)[0]
    assert vmm.set_instance_budget_limit(2 * _PAGE, 1) == "applied"
    assert vmm.map_to_kv_tensors([0, _PAGE])
    start = _PAGE // tensor.element_size()
    tensor[start:start + 32].fill_(53)
    torch.npu.synchronize()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_capacity_worker, args=(child,))

    def expect(message):
        assert parent.poll(120), "NPU worker did not respond"
        assert parent.recv() == message

    worker.start()
    child.close()
    try:
        expect(vmm.current_device_pci_bus_id())
        assert vmm.unmap_from_kv_tensors([0])
        assert vmm.set_instance_budget_limit(_PAGE, 2) == "applied"
        parent.send("grow")
        expect("mapped")
        assert vmm.physical_budget_state()["charged_bytes"] == 2 * _PAGE
        assert tensor[start:start + 32].cpu().tolist() == [53] * 32
        parent.send("release")
        expect("released")
        assert vmm.physical_budget_state()["charged_bytes"] == _PAGE
        torch.npu.synchronize()
        assert vmm.unmap_from_kv_tensors([_PAGE])
        assert vmm.physical_budget_state()["charged_bytes"] == 0
        worker.join(30)
        assert worker.exitcode == 0
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join(10)
