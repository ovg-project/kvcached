# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""The worker-IPC KV-tensor broadcast must round-trip through the real Unix
socket, not just the mocked callbacks.

Regression guard for #471 (MLA models on vLLM 0.24): KVCacheManager
post-initialization broadcasts "kv_tensors_created" to the worker IPC
listeners whenever use_worker_ipc is engaged. If the worker listener is not
running, the broadcast raises

    RuntimeError: Worker pp0/rank0 failed to check KV tensors created:
    [Errno 2] No such file or directory

and the engine never becomes ready. The tests below exercise the real
socket path on CPU: start a live listener, then broadcast through it.

CPU-only: the compiled extension is stubbed if absent.
"""

import os
import shutil
import sys
import tempfile
import threading
import types
from typing import Any

import pytest


def _install_fake_vmm_ops():
    """Only when the compiled extension is unavailable (CPU-only CI)."""
    fake = types.ModuleType("kvcached.vmm_ops")
    fake.kv_tensors_created = lambda *a, **kw: True  # type: ignore[attr-defined]
    fake.map_to_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake.unmap_from_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake.PageAllocator = object  # type: ignore[attr-defined]
    fake.InternalPage = object  # type: ignore[attr-defined]
    sys.modules["kvcached.vmm_ops"] = fake


try:
    import kvcached.vmm_ops  # noqa: F401
except Exception:  # noqa: BLE001 - any import failure means no GPU build
    _install_fake_vmm_ops()

import kvcached.utils  # noqa: E402
from kvcached import tp_ipc_util  # noqa: E402
from kvcached.utils import get_tp_socket_dir  # noqa: E402

IPC_NAME = "worker-broadcast-test"


@pytest.fixture
def socket_root(monkeypatch):
    root = tempfile.mkdtemp(prefix="kvcached-test-",
                            dir="/tmp" if os.path.isdir("/tmp") else None)
    monkeypatch.setattr(kvcached.utils, "TP_SOCKET_DIR_ROOT", root)
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", get_tp_socket_dir(IPC_NAME))
    tp_ipc_util._listeners.clear()
    yield root
    tp_ipc_util.stop_worker_listener_threads()
    shutil.rmtree(root, ignore_errors=True)


def test_broadcast_kv_tensors_created_round_trips_through_live_listener(socket_root):
    """A manager-side broadcast reaches the worker listener over the real
    Unix socket and receives the created status."""
    tp_ipc_util.start_worker_listener_thread(0, 0)
    assert os.path.exists(tp_ipc_util.get_worker_socket_path(0, 0))
    assert tp_ipc_util.broadcast_kv_tensors_created(1, 0, 0) is True


def test_broadcast_without_listener_raises_the_471_errno_2_error(socket_root):
    """With no listener, the broadcast fails exactly like #471: RuntimeError
    naming the worker and the [Errno 2] socket path."""
    with pytest.raises(RuntimeError, match="Worker pp0/rank0 failed to check "
                                           "KV tensors created"):
        tp_ipc_util.broadcast_kv_tensors_created(1, 0, 0)


def test_manager_post_init_broadcasts_to_live_worker_listener(socket_root, monkeypatch):
    """KVCacheManager._post_init with use_worker_ipc=True completes against a
    live worker listener (the #471 scenario at the manager level)."""
    tp_ipc_util.start_worker_listener_thread(0, 0)

    interfaces: Any = types.ModuleType(
        "kvcached.integration.vllm.interfaces"
    )
    interfaces.should_use_worker_ipc = lambda: True
    monkeypatch.setitem(
        sys.modules, "kvcached.integration.vllm.interfaces", interfaces
    )

    from kvcached import kv_cache_manager

    manager = kv_cache_manager.KVCacheManager.__new__(
        kv_cache_manager.KVCacheManager)
    manager.null_block = None
    manager.world_size = 1
    manager.pp_rank = 0
    manager.group_id = 0
    manager._post_init_done = threading.Event()
    manager._lifecycle = kv_cache_manager.LifecycleState("worker-ipc-post-init")
    manager._shutdown_requested = threading.Event()
    manager._defer_initial_preallocation = False
    manager._defer_prealloc_until_bound = False
    manager._reserve_null_block = lambda: None
    manager.page_allocator = types.SimpleNamespace(
        start_prealloc_thread=lambda: None)

    manager._post_init()
    assert manager._post_init_done.is_set()
    assert manager.lifecycle_phase is kv_cache_manager.LifecyclePhase.READY


def test_manager_post_init_without_listener_reports_the_471_errno_2_error(
        socket_root, monkeypatch):
    """The exact #471 failure at the manager level: use_worker_ipc=True but no
    worker listener, so the broadcast cannot reach a socket and _post_init
    times out with the [Errno 2] error as the last observed error."""
    interfaces: Any = types.ModuleType(
        "kvcached.integration.vllm.interfaces"
    )
    interfaces.should_use_worker_ipc = lambda: True
    monkeypatch.setitem(
        sys.modules, "kvcached.integration.vllm.interfaces", interfaces
    )

    from kvcached import kv_cache_manager

    manager = kv_cache_manager.KVCacheManager.__new__(
        kv_cache_manager.KVCacheManager)
    manager.null_block = None
    manager.world_size = 1
    manager.pp_rank = 0
    manager.group_id = 0
    manager._post_init_done = threading.Event()
    manager._lifecycle = kv_cache_manager.LifecycleState("worker-ipc-post-init")
    manager._shutdown_requested = threading.Event()
    monkeypatch.setattr(kv_cache_manager, "KV_TENSOR_WAIT_TIMEOUT", 0.01)
    monkeypatch.setattr(kv_cache_manager.time, "sleep", lambda _: None)

    with pytest.raises(TimeoutError) as excinfo:
        manager._post_init()

    message = str(excinfo.value)
    assert "Worker pp0/rank0 failed to check KV tensors created" in message
    assert "[Errno 2]" in message
    assert manager._post_init_done.is_set()
    assert manager.lifecycle_phase is kv_cache_manager.LifecyclePhase.FAILED
