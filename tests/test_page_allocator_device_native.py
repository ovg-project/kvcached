# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Native budget integration and device queries, including two-GPU cases."""

import os
import subprocess
import sys

import pytest


def test_native_standalone_allocator_without_a_tensor_backend(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    result = subprocess.run([sys.executable, "-c", _STANDALONE, str(tmp_path / "pool")],
                            env=dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0"),
                            capture_output=True, text=True, check=False, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mode", ["query", "prealloc"])
@pytest.mark.parametrize("implicit,group", [(False, 0), (True, 0), (False, 7), (True, 7)])
def test_native_pool_uses_its_gpu(tmp_path, mode, implicit, group):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("two visible CUDA devices required")
    if torch.version.hip:
        pytest.skip("CUDA runtime regression")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0",
               KVCACHED_GPU_UTILIZATION="0.08", KVCACHED_MIN_RESERVED_PAGES="4",
               KVCACHED_MAX_RESERVED_PAGES="4",
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", _SCENARIO, mode, str(int(implicit)),
                             str(group), str(tmp_path / "pool")], env=env,
                            capture_output=True, text=True, check=False, timeout=45)
    if result.returncode == 77:
        pytest.skip("requires idle GPUs with room for the controlled pressure allocation")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS owner-device" in result.stdout


@pytest.mark.parametrize("implicit,group", [(False, 0), (True, 0), (False, 7), (True, 7)])
def test_native_capacity_honors_instance_budget(tmp_path, implicit, group):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0",
               KVCACHED_GPU_UTILIZATION="0.95",
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", _BUDGET, str(int(implicit)),
                             str(group), str(tmp_path / "pool")], env=env,
                            capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("claim", ["reserved", "fresh"])
def test_exact_claim_leaves_shared_headroom_for_sibling(tmp_path, claim):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0", PYTHONOPTIMIZE="0",
               KVCACHED_MIN_RESERVED_PAGES="3", KVCACHED_MAX_RESERVED_PAGES="3",
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path))
    subprocess.run([sys.executable, "-c", _EXACT_SIBLINGS, claim, str(tmp_path / "pool")],
                   env=env, check=True, timeout=60)


_EXACT_SIBLINGS = r'''
import sys
import time
import uuid
from kvcached import vmm_ops as native

page = 2 * 1024**2
ipc = "exact-siblings-" + uuid.uuid4().hex
native.init_kvcached("cuda:0", page, True, ipc)
pools, tensors, held = [], [], []
try:
    for group in (0, 1):
        tensors.extend(native.create_kv_tensors(8 * page, 1, "cuda:0", 1, 1, group, False, page))
        pools.append(native.PageAllocator(1, 8 * page, page, contiguous_layout=True,
                                          num_kv_buffers=1, group_id=group, ipc_name=f"{sys.argv[2]}-{group}"))
    kv, indexer = pools
    native.set_instance_budget_limit(native.physical_budget_state(0)["instance_charged_bytes"] + 3 * page, 1, 0)
    kv.start_prealloc_thread()
    deadline = time.monotonic() + 5
    while kv.get_num_reserved_pages() < 3 and time.monotonic() < deadline:
        time.sleep(.01)
    assert kv.get_num_reserved_pages() == 3 and indexer.get_avail_physical_pages() == 0
    _, idle, _ = kv.exact_recovery_quote([])
    reserved = sys.argv[1] == "reserved"
    to_trim = 1 if reserved else 2
    assert kv.trim_selected(idle[-to_trim:]) == to_trim
    claim = kv.try_alloc_page_at(idle[0] if reserved else 7)
    assert claim is not None
    held.append(claim.page_id)
    # Give the running KV worker a chance to consume the indexer's last page.
    deadline = time.monotonic() + 1
    while indexer.get_avail_physical_pages() and time.monotonic() < deadline:
        time.sleep(.01)
    lease = indexer.try_alloc_page_at(7)
    assert lease is not None, "KV reserve refill consumed the sibling's last page"
    indexer.free_page(lease.page_id)
    assert indexer.trim() == 1
    assert kv.get_num_reserved_pages() == 1
    held.append(kv.alloc_page().page_id)
    # An ordinary claim still wakes this same worker and uses the returned budget.
    deadline = time.monotonic() + 5
    while kv.get_num_reserved_pages() == 0 and time.monotonic() < deadline:
        time.sleep(.01)
    assert kv.get_num_reserved_pages() == 1
finally:
    for pool in pools:
        pool.stop_prealloc_thread()
    if held:
        pools[0].free_pages(held)
    for pool in pools:
        pool.trim()
        pool.release_shared_segment()
    tensors.clear()
    native.shutdown_kvcached()
'''


def test_ordinary_alloc_waiting_for_trimmed_page(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0", PYTHONOPTIMIZE="0",
               KVCACHED_MIN_RESERVED_PAGES="1", KVCACHED_MAX_RESERVED_PAGES="1",
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path))
    subprocess.run([sys.executable, "-c", _TRIM_WAITER, str(tmp_path / "pool")],
                   env=env, check=True, timeout=30)


def test_hip_background_map_triton_pointer_access(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() or not torch.version.hip or torch.cuda.device_count() < 2:
        pytest.skip("two visible ROCm HIP devices and Triton required")
    script = tmp_path / "hip_bg_triton.py"
    script.write_text(_HIP_BG_TRITON, encoding="utf-8")
    env = dict(os.environ, ENABLE_KVCACHED="false", KVCACHED_AUTOPATCH="0",
               KVCACHED_MIN_RESERVED_PAGES="1", KVCACHED_MAX_RESERVED_PAGES="1",
               KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, str(script), str(tmp_path / "pool")],
                            env=env, capture_output=True, text=True, check=False, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


_HIP_BG_TRITON = r'''
import sys
import threading
import time
import torch
import triton
import triton.language as tl
from kvcached import vmm_ops as native


@triton.jit
def _add_one_kernel(ptr):
    val = tl.load(ptr)
    tl.store(ptr, val + 1.0)


ipc = sys.argv[1]
page = 2 * 1024**2
dev_idx = torch.cuda.device_count() - 1
device = f"cuda:{dev_idx}"
torch.cuda.set_device(dev_idx)
native.init_kvcached(device, page, True, ipc)
pool = None
tensors = []
extra_tensors = []
try:
    # Switch the caller thread to device 0 after init_kvcached and verify that
    # primary and lazy secondary group creation preserve the caller's device.
    torch.cuda.set_device(0)
    tensors = native.create_kv_tensors(
        4 * page, 2, device, 2, 2, 0, False, page, True
    )
    assert torch.cuda.current_device() == 0
    assert tensors[0].device == torch.device(device)
    extra_tensors = native.create_kv_tensors(
        2 * page, 2, device, 1, 2, 1, False, page, True
    )
    assert torch.cuda.current_device() == 0
    assert extra_tensors[0].device == torch.device(device)
    torch.cuda.set_device(dev_idx)
    # Map page 0 from a fresh thread whose default HIP device is 0, and verify
    # PageAllocator's C++ prealloc worker on page 1 as well.
    bg_dev = []

    def bg_map():
        before = torch.cuda.current_device()
        ok = native.map_to_kv_tensors([0], 0)
        after = torch.cuda.current_device()
        bg_dev.append((ok, before, after))

    th = threading.Thread(target=bg_map)
    th.start()
    th.join(timeout=10)
    assert not th.is_alive() and bg_dev == [(True, 0, 0)], bg_dev

    pool = native.PageAllocator(
        2, 2 * page, page, contiguous_layout=False,
        enable_page_prealloc=True, num_kv_buffers=2, group_id=0, ipc_name=ipc,
    )
    pool.start_prealloc_thread()
    deadline = time.monotonic() + 5
    while pool.get_num_reserved_pages() < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pool.get_num_reserved_pages() >= 1

    view = tensors[0].view(torch.float32)
    view[:16].fill_(41.0)
    _add_one_kernel[(1,)](view)
    page1_ele = page // 4
    view[page1_ele:page1_ele + 16].fill_(99.0)
    _add_one_kernel[(1,)](view[page1_ele:])
    torch.cuda.synchronize(dev_idx)
    assert view[0].item() == 42.0
    assert view[page1_ele].item() == 100.0
finally:
    if pool is not None:
        pool.stop_prealloc_thread()
        pool.trim()
        pool.release_shared_segment()
        pool = None
    torch.cuda.synchronize(dev_idx)
    tensors.clear()
    extra_tensors.clear()
    native.shutdown_kvcached()
'''


_TRIM_WAITER = r'''
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event
import pytest
from kvcached import vmm_ops as native

page = 2 * 1024**2
pool = native.PageAllocator(1, page, page, num_kv_buffers=1, ipc_name=sys.argv[1])
pool.set_use_worker_ipc(True)
pool.set_broadcast_map_callback(lambda world, offsets: None)
unmapping, finish, allocating = Event(), Event(), Event()

def unmap(world, offsets):
    unmapping.set()
    assert finish.wait(5)

def allocate():
    allocating.set()
    return pool.alloc_page().page_id

pool.set_broadcast_unmap_callback(unmap)
try:
    pool.free_page(pool.alloc_page().page_id)
    with ThreadPoolExecutor(2) as executor:
        trim = executor.submit(pool.trim)
        assert unmapping.wait(5)
        waiting = executor.submit(allocate)
        try:
            assert allocating.wait(5)
            with pytest.raises(TimeoutError):
                waiting.result(timeout=.1)
            finish.set()
            assert trim.result(timeout=5) == 1
            assert waiting.result(timeout=5) == 0
        finally:
            finish.set()
            if not waiting.done():
                pool.start_prealloc_thread()  # Wake the waiter on a failed assertion.
finally:
    pool.stop_prealloc_thread()
    pool.release_shared_segment()
'''


_SCENARIO = r'''
import sys
import threading
import time
import torch
from kvcached import vmm_ops as native

mode, implicit, group, ipc = sys.argv[1:]
group = int(group)
page = 2 * 1024**2
pool = None
tensors = []
pressure = None
for device in (0, 1):
    torch.cuda.set_device(device)
    torch.cuda.synchronize(device)
free0, total0 = torch.cuda.mem_get_info(0)
pressure_bytes = int(total0 * .12)
if free0 < pressure_bytes + 64 * 1024**2:
    sys.exit(77)
try:
    pressure = torch.empty(pressure_bytes, dtype=torch.uint8, device="cuda:0")
    torch.cuda.set_device(1)
    native.init_kvcached("cuda" if implicit == "1" else "cuda:1", page, True, ipc)
    # A lazy nonzero group must retain the initialized GPU after this switch.
    if group:
        torch.cuda.set_device(0)
    tensors = native.create_kv_tensors(32 * page, 1, "cuda:1", 1, 1, group, False, page)
    assert tensors[0].device.index == 1
    torch.cuda.set_device(0)
    free1, total1 = torch.cuda.mem_get_info(1)
    headroom0, headroom1 = int(total0 * .92), int(total1 * .92)
    free0, _ = torch.cuda.mem_get_info(0)
    if free0 >= headroom0 or free1 < headroom1 + 8 * page:
        sys.exit(77)
    pool = native.PageAllocator(1, 32 * page, page, contiguous_layout=True,
                                enable_page_prealloc=mode == "prealloc",
                                num_kv_buffers=1, group_id=group, ipc_name=ipc)
    if mode == "query":
        observed = []
        def query():
            before = torch.cuda.current_device()
            pages = pool.get_avail_physical_pages()
            observed.append((before, torch.cuda.current_device(), pages))
        worker = threading.Thread(target=query)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive() and len(observed) == 1
        free_after, _ = torch.cuda.mem_get_info(1)
        low, high = sorted(max(0, free - headroom1) // page for free in (free1, free_after))
        before, after, pages = observed[0]
        assert before == after == 0
        assert low <= pages <= high, (pages, low, high)
    else:
        pool.start_prealloc_thread()
        deadline = time.monotonic() + 3
        while pool.get_num_reserved_pages() != 4 and time.monotonic() < deadline:
            time.sleep(.01)
        pool.stop_prealloc_thread()
        assert pool.get_num_reserved_pages() == 4
        torch.cuda.set_device(1)
        allocated = pool.alloc_page()
        view = tensors[0].view(-1)[allocated.page_id * page:allocated.page_id * page + 16]
        view.fill_(37)
        torch.cuda.synchronize(1)
        assert torch.all(view == 37).item()
        pool.free_page(allocated.page_id)
        del allocated, view
    print("PASS owner-device", flush=True)
finally:
    torch.cuda.set_device(1)
    if pool is not None:
        pool.stop_prealloc_thread()
        pool.trim()
        pool.release_shared_segment()
        pool = None
    torch.cuda.synchronize(1)
    tensors.clear()
    native.shutdown_kvcached()
    pressure = None
    torch.cuda.empty_cache()
'''

_STANDALONE = r'''
import sys
import torch
from kvcached import vmm_ops as native
torch.cuda.set_device(0)
pool = native.PageAllocator(1, 8 * 1024**2, 2 * 1024**2,
                            enable_page_prealloc=False, ipc_name=sys.argv[1])
try:
    assert pool.get_avail_physical_pages() >= 0
    assert torch.cuda.current_device() == 0
finally:
    pool.release_shared_segment()
'''

_BUDGET = r'''
import sys
import threading
import torch
from kvcached import vmm_ops as native

implicit, group, ipc = sys.argv[1:]
group = int(group)
page = 2 * 1024**2
torch.cuda.set_device(0)
native.init_kvcached("cuda" if implicit == "1" else "cuda:0", page, True, ipc)
pool = None
tensors = []
try:
    tensors = native.create_kv_tensors(8 * page, 1, "cuda:0", 1, 1, group, False, page)
    pool = native.PageAllocator(1, 8 * page, page, contiguous_layout=True,
                                enable_page_prealloc=False, num_kv_buffers=1,
                                group_id=group, ipc_name=ipc)
    state = native.physical_budget_state(group)
    native.set_instance_budget_limit(state["instance_charged_bytes"] + 3 * page, 1, group)
    assert pool.get_avail_physical_pages() == 3
    native.set_instance_budget_limit(state["instance_charged_bytes"], 2, group)
    observed = []
    def query():
        observed.append((pool.get_avail_physical_pages(), torch.cuda.current_device()))
    worker = threading.Thread(target=query)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive() and observed == [(0, 0)]
finally:
    if pool is not None:
        pool.release_shared_segment()
        pool = None
    tensors.clear()
    native.shutdown_kvcached()
'''
