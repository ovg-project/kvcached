# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""TP worker socket directories must not outlive the worker (issue #476).

Every engine launch created /tmp/kvcached-tp-<ipc>-<hash>/w<rank>.sock, at
TP=1 too, and nothing removed it: the listener served the socket until the
process died and kvctl delete only knew about /dev/shm. These tests pin down
the fix from three sides: stopping the listener unlinks the socket and the
directory, vLLM's Worker.shutdown() stops it, and kvctl delete preserves the
separately owned socket directory.

The parent-side fallback for workers killed before that runs (issue #510)
is WorkerSocketCleanup in kvcached.utils; its tests are at the end.

CPU-only: the compiled extension is stubbed if absent.
"""

import importlib.util
import io
import os
import pickle
import shutil
import socket
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

import pytest


def _install_fake_vmm_ops():
    """Only when the compiled extension is unavailable (CPU-only CI): stub the
    names tp_ipc_util imports for its worker side."""
    fake = types.ModuleType("kvcached.vmm_ops")
    fake.kv_tensors_created = lambda *a, **kw: True  # type: ignore[attr-defined]
    fake.map_to_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake.unmap_from_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    sys.modules["kvcached.vmm_ops"] = fake


try:
    import kvcached.vmm_ops  # noqa: F401
except Exception:  # noqa: BLE001 - any import failure means no GPU build
    _install_fake_vmm_ops()

import kvcached.utils  # noqa: E402
from kvcached import tp_ipc_util  # noqa: E402
from kvcached.cli import utils as cli_utils  # noqa: E402
from kvcached.utils import get_tp_socket_dir  # noqa: E402

IPC_NAME = "t"


@pytest.fixture
def socket_root(monkeypatch):
    """A throwaway stand-in for /tmp. Deliberately not tmp_path: unix socket
    paths are limited to ~104 characters on macOS."""
    root = tempfile.mkdtemp(prefix="kvcached-test-",
                            dir="/tmp" if os.path.isdir("/tmp") else None)
    monkeypatch.setattr(kvcached.utils, "TP_SOCKET_DIR_ROOT", root)
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", get_tp_socket_dir(IPC_NAME))
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(tp_ipc_util, "current_device_pci_bus_id", lambda: "0000:00:00.0")
    # Other test files start listeners through faked sockets and threads and
    # never stop them; drop those so stop() here only meets this file's own.
    tp_ipc_util._listeners.clear()
    yield root
    tp_ipc_util.stop_worker_listener_threads()
    shutil.rmtree(root, ignore_errors=True)


def _ask(socket_path, msg):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5)
        s.connect(socket_path)
        tp_ipc_util.send_msg(s, msg)
        return tp_ipc_util.recv_msg(s)


def test_socket_dir_is_derived_from_the_ipc_name(monkeypatch):
    monkeypatch.setattr(kvcached.utils, "TP_SOCKET_DIR_ROOT", "/tmp")
    first = get_tp_socket_dir("kvcached_vLLM_1234")
    assert first.startswith("/tmp/kvcached-tp-kvcached_vLLM_1234-")
    assert len(os.path.basename(first)) == len("kvcached-tp-kvcached_vLLM_1234-") + 8
    assert get_tp_socket_dir("kvcached_vLLM_1234") == first
    assert get_tp_socket_dir("kvcached_vLLM_1235") != first


def test_stop_unlinks_socket_and_removes_directory(socket_root):
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    assert os.path.exists(path)
    assert _ask(path, {"cmd": "kv_tensors_created"})["status"] == "success"

    tp_ipc_util.stop_worker_listener_threads()

    assert listener.thread is not None and not listener.thread.is_alive()
    assert not os.path.exists(path)
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)
    assert os.listdir(socket_root) == []


def test_stop_removes_pp_stage_subdirectory(socket_root):
    tp_ipc_util.start_worker_listener_thread(0, pp_rank=1)
    path = tp_ipc_util.get_worker_socket_path(0, 1)
    assert os.path.dirname(path) == os.path.join(tp_ipc_util.SOCKET_DIR, "pp1")
    assert os.path.exists(path)

    tp_ipc_util.stop_worker_listener_threads()

    assert not os.path.exists(os.path.dirname(path))
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)


def test_stop_keeps_directory_while_another_worker_socket_remains(socket_root):
    tp_ipc_util.start_worker_listener_thread(0)
    other = tp_ipc_util.get_worker_socket_path(1)
    open(other, "w").close()  # rank 1 lives in another process

    tp_ipc_util.stop_worker_listener_threads()

    assert not os.path.exists(tp_ipc_util.get_worker_socket_path(0))
    assert os.path.exists(other)
    assert os.path.isdir(tp_ipc_util.SOCKET_DIR)


def test_restart_replaces_the_previous_listener(socket_root):
    tp_ipc_util.start_worker_listener_thread(0)
    first = tp_ipc_util._listeners[(0, 0)]
    tp_ipc_util.start_worker_listener_thread(0)
    second = tp_ipc_util._listeners[(0, 0)]

    assert second is not first
    assert first.thread is not None and not first.thread.is_alive()
    assert _ask(tp_ipc_util.get_worker_socket_path(0),
                {"cmd": "kv_tensors_created"})["status"] == "success"


def test_stop_is_safe_without_listeners(socket_root):
    tp_ipc_util.stop_worker_listener_threads()
    tp_ipc_util.stop_worker_listener_threads()
    assert os.listdir(socket_root) == []


def _delayed_map_request():
    """A map_to_kv_tensors request split into its length header and body."""
    body = pickle.dumps({"cmd": "prepare_map_to_kv_tensors", "transaction_id": "cleanup-test", "offsets": [],
                         "group_id": 0})
    return len(body).to_bytes(4, "big"), body


def test_stop_cancels_a_read_stalled_in_recv_msg(socket_root, monkeypatch):
    """A connection accepted before stop() must not dispatch afterwards.

    Repro from review: send the length header, withhold the body, call
    stop_worker_listener_threads() while the listener sits in recv_msg().
    The timed join expired, only the listening socket was closed, and
    delivering the body then ran map_to_kv_tensors() after stop had
    returned. Stop must instead cancel the read and reap the thread.
    """
    mapped = threading.Event()

    def fake_map(*a, **kw):
        mapped.set()
        return {"success": True}

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", fake_map)
    in_recv = threading.Event()
    real_recv = tp_ipc_util.recv_msg

    def recv_and_signal(sock):
        in_recv.set()
        return real_recv(sock)

    monkeypatch.setattr(tp_ipc_util, "recv_msg", recv_and_signal)

    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    header, body = _delayed_map_request()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(path)
        client.sendall(header)  # recv_msg() now blocks waiting for the body
        assert in_recv.wait(5)

        tp_ipc_util.stop_worker_listener_threads()

        try:
            client.sendall(body)
        except OSError:
            pass  # stop already shut this connection down
        thread = listener.thread
        assert thread is not None
        thread.join(2)
        assert not mapped.is_set(), \
            "map_to_kv_tensors dispatched after stop returned"
        assert not thread.is_alive(), \
            "stop returned while the listener was still alive"
    assert not os.path.exists(path)
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)


def test_stop_drains_a_handler_executing_a_backend_operation(
        socket_root, monkeypatch):
    """stop() must not return while a handler is inside a VMM operation.

    The old stop joined for one second and then tore down unconditionally,
    so an operation slower than that was still touching the allocator when
    the integrations moved on to _shutdown_kvcached_impl().
    """
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_map(*a, **kw):
        entered.set()
        release.wait(10)
        finished.set()
        return {"success": True}

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", slow_map)

    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    header, body = _delayed_map_request()
    outcome = {}

    def call_stop():
        tp_ipc_util.stop_worker_listener_threads()
        outcome["map_finished_first"] = finished.is_set()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(path)
        client.sendall(header + body)
        assert entered.wait(5)

        stopper = threading.Thread(target=call_stop)
        stopper.start()
        # Longer than the old 1.0 s join timeout: the old stop had already
        # returned by now, the draining stop is still waiting.
        stopper.join(1.5)
        assert stopper.is_alive(), \
            "stop returned while a handler was still executing"

        release.set()
        stopper.join(5)
        assert not stopper.is_alive()
        assert outcome["map_finished_first"] is True
    assert not os.path.exists(path)
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)


def test_incomplete_stop_retains_the_listener_and_a_retry_finishes(
        socket_root, monkeypatch):
    """If draining times out, stop must keep the listener state for a retry
    instead of unlinking the socket under a still-running handler."""
    entered = threading.Event()
    release = threading.Event()

    def stuck_map(*a, **kw):
        entered.set()
        release.wait(10)
        return {"success": True}

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", stuck_map)

    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    header, body = _delayed_map_request()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(path)
        client.sendall(header + body)
        assert entered.wait(5)

        assert tp_ipc_util.stop_worker_listener_threads(
            drain_timeout_s=0.1) is False
        assert tp_ipc_util._listeners[(0, 0)] is listener
        assert os.path.exists(path)  # no teardown under a live handler

        release.set()
        assert tp_ipc_util.stop_worker_listener_threads() is True
    assert listener.thread is not None and not listener.thread.is_alive()
    assert not os.path.exists(path)
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)
    assert tp_ipc_util._listeners == {}


def _load_shutdown_interfaces(monkeypatch, integration):
    manager_module = types.ModuleType("kvcached.kv_cache_manager")
    setattr(manager_module, "KVCacheManager", object)
    backend = types.ModuleType("kvcached.vmm_ops")
    for name in ("create_kv_tensors", "init_kvcached", "shutdown_kvcached"):
        setattr(backend, name, mock.Mock())
    monkeypatch.setitem(sys.modules, "kvcached.kv_cache_manager", manager_module)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", backend)
    monkeypatch.setitem(sys.modules, "kvcached.tp_ipc_util", tp_ipc_util)
    path = Path(__file__).parents[1] / "kvcached/integration" / integration / "interfaces.py"
    spec = importlib.util.spec_from_file_location(f"_cleanup_{integration}", path)
    assert spec is not None and spec.loader is not None
    interfaces = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(interfaces)
    return interfaces


@pytest.mark.parametrize("integration", ["vllm", "sglang"])
def test_integration_shutdown_defers_allocator_teardown_until_drained(
        socket_root, monkeypatch, integration):
    interfaces = _load_shutdown_interfaces(monkeypatch, integration)
    for name, value in (("_kvcached_initialized", True), ("_kvcached_device", "cuda:0"),
                        ("_async_sched", True), ("_is_worker", True)):
        setattr(interfaces, name, value)
    clear = mock.Mock()
    monkeypatch.setattr(interfaces, "clear_registered_kv_cache_pools", clear)
    monkeypatch.setattr(interfaces, "stop_worker_listener_threads",
                        lambda: tp_ipc_util.stop_worker_listener_threads(0.05))
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def parked_map(*a, **kw):
        entered.set()
        release.wait(10)
        finished.set()
        return {"success": True}

    teardown = mock.Mock(side_effect=lambda: finished.is_set())
    monkeypatch.setattr(interfaces, "_shutdown_kvcached_impl", teardown)
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", parked_map)
    tp_ipc_util.start_worker_listener_thread(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    header, body = _delayed_map_request()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(listener.socket_path)
            client.sendall(header + body)
            assert entered.wait(5)
            assert interfaces.shutdown_kvcached() is False
            teardown.assert_not_called()
            clear.assert_not_called()
            assert interfaces._kvcached_initialized is True
            assert interfaces._kvcached_device == "cuda:0"
            assert interfaces._async_sched is True
            assert interfaces._is_worker is True
            assert tp_ipc_util._listeners[(0, 0)] is listener
            assert listener.thread is not None and listener.thread.is_alive()
            release.set()
            listener.thread.join(5)
            assert not listener.thread.is_alive()
            assert interfaces.shutdown_kvcached() is True
            teardown.assert_called_once_with()
            clear.assert_called_once_with(integration=integration)
            assert interfaces._kvcached_initialized is False
            assert interfaces._kvcached_device is None
            assert interfaces._async_sched is False
            if integration == "vllm":
                assert interfaces._is_worker is False
            assert not os.path.exists(listener.socket_path)
            assert interfaces.shutdown_kvcached() is True
            teardown.assert_called_once_with()
    finally:
        release.set()


def test_cleanup_exception_keeps_listener_registered_for_retry(socket_root, monkeypatch):
    tp_ipc_util.start_worker_listener_thread(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    with monkeypatch.context() as patch:
        patch.setattr(listener, "stop", mock.Mock(side_effect=OSError("cleanup failed")))
        assert tp_ipc_util.stop_worker_listener_threads() is False
        assert tp_ipc_util._listeners[(0, 0)] is listener
        assert os.path.exists(listener.socket_path)
    assert tp_ipc_util.stop_worker_listener_threads() is True
    assert tp_ipc_util._listeners == {}


@pytest.mark.parametrize("cleanup_error", [False, True])
def test_restart_preserves_listener_when_stop_cannot_finish(
        socket_root, monkeypatch, cleanup_error):
    tp_ipc_util.start_worker_listener_thread(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    inode = os.stat(listener.socket_path).st_ino
    with monkeypatch.context() as patch:
        stop = mock.Mock(return_value=False)
        if cleanup_error:
            stop.side_effect = OSError("cleanup failed")
        patch.setattr(listener, "stop", stop)
        with pytest.raises((RuntimeError, OSError)):
            tp_ipc_util.start_worker_listener_thread(0)
        assert tp_ipc_util._listeners[(0, 0)] is listener
        assert os.stat(listener.socket_path).st_ino == inode
        assert listener.thread is not None and listener.thread.is_alive()
    tp_ipc_util.start_worker_listener_thread(0)
    assert tp_ipc_util._listeners[(0, 0)] is not listener
    assert not listener.thread.is_alive()


def test_concurrent_stop_does_not_report_success_while_another_is_draining(
        socket_root, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def parked_map(*a, **kw):
        entered.set()
        release.wait(10)
        return {"success": True}

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", parked_map)
    tp_ipc_util.start_worker_listener_thread(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    header, body = _delayed_map_request()
    results = []
    first = threading.Thread(target=lambda: results.append(
        tp_ipc_util.stop_worker_listener_threads()))
    second = threading.Thread(target=lambda: results.append(
        tp_ipc_util.stop_worker_listener_threads()))
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(listener.socket_path)
            client.sendall(header + body)
            assert entered.wait(5)
            first.start()
            assert listener.stop_event.wait(5)
            second.start()
            second.join(0.1)
            assert second.is_alive()
            assert results == []
    finally:
        release.set()
        if first.ident is not None:
            first.join(5)
        if second.ident is not None:
            second.join(5)
    assert results == [True, True]
    assert not first.is_alive() and not second.is_alive()


@pytest.mark.parametrize("phase", ["prepare", "commit"])
def test_combined_unmap_preserves_typed_error_and_phase(socket_root, monkeypatch, phase):
    from kvcached.errors import StateConsistencyError

    monkeypatch.setattr(tp_ipc_util, "_sync_before_unmap", lambda device: None)
    prepare = mock.Mock(return_value=True)
    commit = mock.Mock(return_value=True)
    failing = prepare if phase == "prepare" else commit
    failing.side_effect = StateConsistencyError("injected transaction failure")
    monkeypatch.setattr(tp_ipc_util, "prepare_unmap_from_kv_tensors", prepare)
    monkeypatch.setattr(tp_ipc_util, "commit_unmap_from_kv_tensors", commit)
    monkeypatch.setattr(tp_ipc_util, "kv_tensors_created", lambda **kw: True)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)

    response = _ask(path, {
        "cmd": "prepare_unmap_from_kv_tensors", "offsets": [0],
        "transaction_id": "cleanup-test", "commit": True,
    })

    assert response["status"] == "error"
    assert response["error_type"] == "state_consistency"
    assert response["phase"] == phase
    if phase == "prepare":
        commit.assert_not_called()
    assert _ask(path, {"cmd": "kv_tensors_created"})["status"] == "success"
    assert tp_ipc_util.stop_worker_listener_threads() is True


@pytest.mark.parametrize("header", [b"", b"\x00", bytes(4), None])
def test_listener_handles_next_request_after_bad_message(socket_root, monkeypatch, header):
    receive = tp_ipc_util.recv_msg

    def receive_first_bad(sock):
        message = receive(sock)
        if message == {"cmd": "get_physical_device_id", "inject_bad_read": True}:
            if header is None:
                return []
            return receive(mock.Mock(recv=io.BytesIO(header).read))
        return message

    monkeypatch.setattr(tp_ipc_util, "recv_msg", receive_first_bad)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    error = _ask(path, {"cmd": "get_physical_device_id", "inject_bad_read": True})
    assert error["status"] == "error" and "transaction_state" not in error
    assert _ask(path, {"cmd": "get_physical_device_id"}) == {
        "status": "success", "physical_device_id": "0000:00:00.0"}


def test_disconnected_error_reply_does_not_kill_listener(socket_root, monkeypatch):
    from kvcached.errors import MapQuarantinedError

    failed = mock.Mock(side_effect=MapQuarantinedError("injected map failure"))
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", failed)
    monkeypatch.setattr(tp_ipc_util, "kv_tensors_created", lambda **kw: True)
    real_send = tp_ipc_util.send_msg
    errors = []

    def send_with_disconnected_error(sock, message):
        if message.get("status") == "error":
            errors.append(message)
            raise BrokenPipeError("injected disconnected peer")
        real_send(sock, message)

    monkeypatch.setattr(tp_ipc_util, "send_msg", send_with_disconnected_error)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    with pytest.raises(ConnectionError):
        _ask(path, {"cmd": "prepare_map_to_kv_tensors", "transaction_id": "cleanup-test", "offsets": [0]})

    assert len(errors) == 1
    assert errors[0]["error_type"] == "map_quarantined"
    assert _ask(path, {"cmd": "kv_tensors_created"})["status"] == "success"
    assert tp_ipc_util.stop_worker_listener_threads() is True


@pytest.mark.parametrize("phase", ["prepare", "commit"])
def test_pending_native_cleanup_remains_fatal_during_state_query(socket_root, monkeypatch, phase):
    pending = False

    def fail(*args, **kwargs):
        nonlocal pending
        pending = True
        raise RuntimeError("injected handle release failure")

    monkeypatch.setattr(tp_ipc_util.vmm_ops, "has_prepared_map", lambda *a, **kw: pending, raising=False)
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", fail if phase == "prepare" else lambda *a, **kw: {"success": True})
    monkeypatch.setattr(tp_ipc_util, "commit_prepared_map", fail)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    message = {"transaction_id": "failed-cleanup", "offsets": [0]}
    response = _ask(path, dict(message, cmd="prepare_map_to_kv_tensors"))
    if phase == "commit":
        assert response["transaction_state"] == "reserved"
        response = _ask(path, dict(message, cmd="commit_prepared_map"))
    assert response["error_type"] == "state_consistency"
    query = _ask(path, dict(message, cmd="get_map_transaction_state"))
    assert query["status"] == "error"
    assert query["error_type"] == "state_consistency"
    assert ("cleanup is pending" if phase == "prepare" else "outcome is unconfirmed") in query["message"]
    assert "transaction_state" not in query


@pytest.mark.parametrize("phase, expected_state", [
    ("prepare_map_to_kv_tensors", "reserved"),
    ("commit_prepared_map", "prepared"),
    ("abort_prepared_map", "aborted"),
])
def test_lost_map_reply_preserves_completed_phase(socket_root, monkeypatch, phase, expected_state):
    prepare = mock.Mock(return_value={"success": True})
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", prepare)
    monkeypatch.setattr(tp_ipc_util, "commit_prepared_map", lambda *a, **kw: {"success": True})
    monkeypatch.setattr(tp_ipc_util, "abort_prepared_map", lambda *a, **kw: True)
    monkeypatch.setattr(tp_ipc_util, "_sync_after_map", lambda *a: None)
    monkeypatch.setattr(tp_ipc_util.vmm_ops, "has_prepared_map", lambda *a, **kw: True, raising=False)
    real_send = tp_ipc_util.send_msg
    dropped = False

    def lose_first_reply(sock, message):
        nonlocal dropped
        if message.get("transaction_state") == expected_state and not dropped:
            dropped = True
            raise BrokenPipeError("lost response")
        real_send(sock, message)

    monkeypatch.setattr(tp_ipc_util, "send_msg", lose_first_reply)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    message = {"transaction_id": "lost-prepare", "offsets": [0]}
    _ask(path, dict(message, cmd="prepare_map_to_kv_tensors"))
    if phase != "prepare_map_to_kv_tensors":
        _ask(path, dict(message, cmd=phase))
    query = _ask(path, dict(message, cmd="get_map_transaction_state"))
    assert dropped
    assert query["status"] == "success"
    assert query["transaction_state"] == expected_state
    prepare.assert_called_once()
    if expected_state == "aborted":
        assert tp_ipc_util.stop_worker_listener_threads()
        tp_ipc_util.start_worker_listener_thread(0)
        assert _ask(path, {"cmd": "kv_tensors_created"})["status"] == "success"



@pytest.mark.parametrize("stop_first", [False, True])
def test_listener_cannot_forget_a_native_reservation(socket_root, monkeypatch, stop_first):
    from kvcached.errors import StateConsistencyError

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", lambda *a, **kw: {"success": True})
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    message = {"transaction_id": "pending-replacement", "offsets": [0]}
    assert _ask(path, dict(message, cmd="prepare_map_to_kv_tensors"))["transaction_state"] == "reserved"
    if stop_first:
        assert tp_ipc_util.stop_worker_listener_threads()
    with pytest.raises(StateConsistencyError, match="IPC listener"):
        tp_ipc_util.start_worker_listener_thread(0)
    if not stop_first:
        # Rejected replacement leaves the original owner available to reconcile.
        assert _ask(path, dict(message, cmd="get_map_transaction_state"))["transaction_state"] == "reserved"


def test_prepare_cleanup_failure_during_stop_blocks_replacement(socket_root, monkeypatch):
    from kvcached.errors import StateConsistencyError

    entered, release = threading.Event(), threading.Event()
    errors = []

    def prepare(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        raise StateConsistencyError("native reservation cleanup failed")

    def replace():
        try:
            tp_ipc_util.start_worker_listener_thread(0)
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", prepare)
    tp_ipc_util.start_worker_listener_thread(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    replacement = threading.Thread(target=replace)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(listener.socket_path)
            header, body = _delayed_map_request()
            client.sendall(header + body)
            assert entered.wait(5)
            replacement.start()
            assert listener.stop_event.wait(5)
            release.set()
            replacement.join(5)
            assert not replacement.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], StateConsistencyError)
        with pytest.raises(StateConsistencyError, match="restart"):
            tp_ipc_util.start_worker_listener_thread(0)
    finally:
        release.set()
        if replacement.ident is not None:
            replacement.join(5)


@pytest.mark.parametrize("implementation", ["seq", "thread", "async"])
def test_benchmark_transports_use_the_transaction_protocol(socket_root, monkeypatch, implementation):
    prepare = mock.Mock(return_value={"success": True})
    commit = mock.Mock(return_value={"success": True})
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", prepare)
    monkeypatch.setattr(tp_ipc_util, "commit_prepared_map", commit)
    monkeypatch.setattr(tp_ipc_util, "_sync_after_map", lambda *args: None)
    tp_ipc_util.start_worker_listener_thread(0)
    path = Path(__file__).parents[1] / "benchmarks/bench_tp_ipc/kvcached_tp_ipc_benchmark.py"
    spec = importlib.util.spec_from_file_location("_ipc_benchmark", path)
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    original = tp_ipc_util._send_and_receive_message
    benchmark.get_broadcast_impl(implementation)(1, [0])
    assert tp_ipc_util._send_and_receive_message is original
    prepare.assert_called_once()
    commit.assert_called_once()
    assert not tp_ipc_util._listeners[(0, 0)].has_pending_maps()


@pytest.mark.parametrize("failure", ["rollback", "adopted_mapping_lost", "result_conversion"])
def test_native_commit_exception_does_not_claim_retained_mapping(socket_root, monkeypatch, failure):
    monkeypatch.setattr(tp_ipc_util.vmm_ops, "has_prepared_map", lambda *a, **kw: False, raising=False)
    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", lambda *a, **kw: {"success": True})
    messages = {
        "rollback": "one target map failed; fresh mappings rolled back",
        "adopted_mapping_lost": "Adopted KV page is no longer mapped",
        "result_conversion": "result conversion failed after native success",
    }
    commit = mock.Mock(side_effect=RuntimeError(messages[failure]))
    abort = mock.Mock()
    sync = mock.Mock()
    monkeypatch.setattr(tp_ipc_util, "commit_prepared_map", commit)
    monkeypatch.setattr(tp_ipc_util, "abort_prepared_map", abort)
    monkeypatch.setattr(tp_ipc_util, "_sync_after_map", sync)
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    message = {"transaction_id": "partial-commit", "offsets": [0]}
    assert _ask(path, dict(message, cmd="prepare_map_to_kv_tensors"))["transaction_state"] == "reserved"
    response = _ask(path, dict(message, cmd="commit_prepared_map"))
    assert response["status"] == "error"
    assert response["error_type"] == "state_consistency"
    for command in ("get_map_transaction_state", "commit_prepared_map", "orphan_map_transaction"):
        result = _ask(path, dict(message, cmd=command))
        assert result["status"] == "error"
        assert result["error_type"] == "state_consistency"
    commit.assert_called_once()
    sync.assert_not_called()
    abort.assert_not_called()


def test_worker_shutdown_stops_the_listener(monkeypatch):
    from kvcached.integration.vllm import patches

    monkeypatch.setitem(sys.modules, "kvcached.tp_ipc_util", tp_ipc_util)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    stop = mock.Mock()
    monkeypatch.setattr(tp_ipc_util, "stop_worker_listener_threads", stop)
    calls = []

    class Worker:
        def shutdown(self):
            stop.assert_not_called()  # vLLM's own teardown runs first
            calls.append("shutdown")

    gpu_worker_mod = types.ModuleType("mock_gpu_worker")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_shutdown(gpu_worker_mod)
    assert patches.GPUWorkerPatch().patch_worker_shutdown(gpu_worker_mod)  # idempotent

    Worker().shutdown()

    assert calls == ["shutdown"]
    stop.assert_called_once_with()


def test_worker_shutdown_stops_the_listener_even_if_vllm_teardown_raises(monkeypatch):
    from kvcached.integration.vllm import patches

    monkeypatch.setitem(sys.modules, "kvcached.tp_ipc_util", tp_ipc_util)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: True)
    stop = mock.Mock()
    monkeypatch.setattr(tp_ipc_util, "stop_worker_listener_threads", stop)

    class Worker:
        def shutdown(self):
            raise RuntimeError("kv transfer teardown failed")

    gpu_worker_mod = types.ModuleType("mock_gpu_worker")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_shutdown(gpu_worker_mod)

    with pytest.raises(RuntimeError, match="kv transfer"):
        Worker().shutdown()
    stop.assert_called_once_with()


def test_worker_shutdown_patch_is_inert_when_kvcached_is_disabled(monkeypatch):
    from kvcached.integration.vllm import patches

    monkeypatch.setitem(sys.modules, "kvcached.tp_ipc_util", tp_ipc_util)
    monkeypatch.setattr(patches, "enable_kvcached", lambda: False)
    stop = mock.Mock()
    monkeypatch.setattr(tp_ipc_util, "stop_worker_listener_threads", stop)

    class Worker:
        def shutdown(self):
            pass

    gpu_worker_mod = types.ModuleType("mock_gpu_worker")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_shutdown(gpu_worker_mod)

    Worker().shutdown()
    stop.assert_not_called()


def test_worker_without_shutdown_is_left_alone():
    from kvcached.integration.vllm import patches

    class Worker:
        pass

    gpu_worker_mod = types.ModuleType("mock_gpu_worker")
    setattr(gpu_worker_mod, "Worker", Worker)
    assert patches.GPUWorkerPatch().patch_worker_shutdown(gpu_worker_mod)
    assert not hasattr(Worker, "shutdown")


def test_delete_tp_socket_dir_removes_the_directory_by_ipc_name(socket_root):
    socket_dir = get_tp_socket_dir(IPC_NAME)
    os.makedirs(os.path.join(socket_dir, "pp1"))
    open(os.path.join(socket_dir, "w0.sock"), "w").close()
    open(os.path.join(socket_dir, "pp1", "w0.sock"), "w").close()

    assert cli_utils.delete_tp_socket_dir(IPC_NAME) is True
    assert not os.path.exists(socket_dir)
    assert cli_utils.delete_tp_socket_dir(IPC_NAME) is False


def test_delete_tp_socket_dir_accepts_a_shm_path(socket_root):
    socket_dir = get_tp_socket_dir(IPC_NAME)
    os.makedirs(socket_dir)

    assert cli_utils.delete_tp_socket_dir(f"/dev/shm/{IPC_NAME}") is True
    assert not os.path.exists(socket_dir)


def test_kvctl_control_delete_preserves_the_socket_dir(socket_root, monkeypatch, capsys):
    from kvcached.cli import kvctl

    monkeypatch.setattr(cli_utils, "delete_kv_cache_segment", lambda name: False)
    os.makedirs(get_tp_socket_dir(IPC_NAME))

    kvctl.cmd_delete(IPC_NAME)

    out = capsys.readouterr()
    assert "Removed worker socket dir" not in out.out
    assert "not found" in out.err
    assert os.path.exists(get_tp_socket_dir(IPC_NAME))


def test_kvctl_delete_reports_not_found_when_nothing_exists(socket_root, monkeypatch, capsys):
    from kvcached.cli import kvctl

    monkeypatch.setattr(cli_utils, "delete_kv_cache_segment", lambda name: False)

    kvctl.cmd_delete(IPC_NAME)

    assert "not found" in capsys.readouterr().err


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="shutdown() wakes a blocked accept() only on Linux")
def test_stop_of_idle_listener_keeps_replacement_socket(socket_root):
    """An idle old listener whose path now belongs to a replacement must stop
    without connecting to, or unlinking, the replacement's socket."""
    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    os.unlink(path)
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    replacement.bind(path)
    replacement.listen()
    replacement.settimeout(0.5)
    try:
        assert tp_ipc_util.stop_worker_listener_threads(drain_timeout_s=2.0)
        assert listener.thread is not None and not listener.thread.is_alive()
        with pytest.raises(socket.timeout):
            replacement.accept()  # stop() must not have connected to it
        assert os.path.exists(path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
            other.settimeout(5)
            other.connect(path)
    finally:
        replacement.close()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def test_delayed_stop_keeps_replacement_generation_socket(socket_root, monkeypatch):
    """Same-name restart during a delayed cleanup (issue #510): the first stop
    times out behind a busy handler, a replacement then binds the same path,
    and the retry after the handler finishes must not unlink the
    replacement's socket."""
    entered = threading.Event()
    release = threading.Event()

    def slow_map(*a, **kw):
        entered.set()
        release.wait(10)
        return {"success": True}

    monkeypatch.setattr(tp_ipc_util, "prepare_map_to_kv_tensors", slow_map)

    tp_ipc_util.start_worker_listener_thread(0)
    path = tp_ipc_util.get_worker_socket_path(0)
    listener = tp_ipc_util._listeners[(0, 0)]
    header, body = _delayed_map_request()
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(path)
            client.sendall(header + body)
            assert entered.wait(5)
            assert not tp_ipc_util.stop_worker_listener_threads(drain_timeout_s=0.2)

            os.unlink(path)  # what the replacement's start does
            replacement.bind(path)
            replacement.listen()

            release.set()
            assert listener.thread is not None
            listener.thread.join(5)
            assert not listener.thread.is_alive()

        assert tp_ipc_util.stop_worker_listener_threads()
        assert os.path.exists(path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
            other.settimeout(5)
            other.connect(path)
    finally:
        release.set()
        replacement.close()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _bind_worker_socket(path):
    """A listening socket at *path*, as a live worker binds it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()
    return server


def _accepts_connection(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(5)
        try:
            probe.connect(path)
        except ConnectionRefusedError:
            return False
    return True


def test_worker_socket_paths_follow_the_listener_rule(socket_root):
    for rank, pp_rank in ((0, 0), (1, 0), (0, 1), (3, 2)):
        assert kvcached.utils.get_tp_worker_socket_path(
            tp_ipc_util.SOCKET_DIR, rank, pp_rank
        ) == tp_ipc_util.get_worker_socket_path(rank, pp_rank)


def test_parent_cleanup_removes_sockets_killed_workers_left(socket_root):
    """The leftover of a process-group SIGTERM (issue #510): every node of
    the deployment stays, nobody listens, Worker.shutdown() never ran."""
    paths = [tp_ipc_util.get_worker_socket_path(rank, pp_rank)
             for pp_rank in range(2) for rank in range(2)]
    for path in paths:
        _bind_worker_socket(path).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=2, pp_size=2)

    assert cleanup.unlink() is True

    for path in paths:
        assert not os.path.exists(path)
    assert not os.path.exists(os.path.join(tp_ipc_util.SOCKET_DIR, "pp1"))
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)
    assert cleanup.unlink() is True


def test_parent_cleanup_keeps_a_socket_a_live_worker_still_serves(socket_root):
    paths = [tp_ipc_util.get_worker_socket_path(rank) for rank in range(2)]
    workers = [_bind_worker_socket(path) for path in paths]
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=2, pp_size=1)
    workers[1].close()
    try:
        assert cleanup.unlink() is False
        assert os.path.exists(paths[0])
        assert _accepts_connection(paths[0])
        assert not os.path.exists(paths[1])
        assert os.path.isdir(tp_ipc_util.SOCKET_DIR)
    finally:
        workers[0].close()
    assert cleanup.unlink() is True
    assert not os.path.exists(paths[0])
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)


@pytest.mark.parametrize("replacement_alive", [True, False])
def test_parent_cleanup_keeps_a_replacement_generation_socket(socket_root, replacement_alive):
    """A same-name restart binds a new node at the same path. The old
    deployment's cleanup must not touch it, served or already dead."""
    path = tp_ipc_util.get_worker_socket_path(0)
    _bind_worker_socket(path).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=1, pp_size=1)
    # Created beside the old node so it cannot reuse the old inode number,
    # then renamed into place like the restart's unlink and bind.
    replacement = _bind_worker_socket(path + ".new")
    os.rename(path + ".new", path)
    try:
        if not replacement_alive:
            replacement.close()
        assert cleanup.unlink() is True
        assert os.path.exists(path)
        assert _accepts_connection(path) is replacement_alive
        assert os.path.isdir(tp_ipc_util.SOCKET_DIR)
    finally:
        replacement.close()


def test_parent_cleanup_remembers_only_nodes_present_at_capture(socket_root):
    paths = [tp_ipc_util.get_worker_socket_path(rank) for rank in range(2)]
    _bind_worker_socket(paths[0]).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=2, pp_size=1)
    _bind_worker_socket(paths[1]).close()  # another generation's node

    assert cleanup.unlink() is True

    assert not os.path.exists(paths[0])
    assert os.path.exists(paths[1])
    assert os.path.isdir(tp_ipc_util.SOCKET_DIR)


def test_parent_cleanup_leaves_a_foreign_rank_and_its_directory(socket_root):
    """Only the deployment's own ranks are remembered: a w7.sock from some
    earlier TP=8 generation is not this deployment's to remove."""
    own = tp_ipc_util.get_worker_socket_path(0)
    foreign = tp_ipc_util.get_worker_socket_path(7)
    _bind_worker_socket(own).close()
    _bind_worker_socket(foreign).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=1, pp_size=1)

    assert cleanup.unlink() is True

    assert not os.path.exists(own)
    assert os.path.exists(foreign)
    assert os.path.isdir(tp_ipc_util.SOCKET_DIR)


def test_parent_cleanup_keeps_a_socket_it_cannot_probe(socket_root, monkeypatch):
    path = tp_ipc_util.get_worker_socket_path(0)
    _bind_worker_socket(path).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=1, pp_size=1)

    class Probe(socket.socket):
        def connect(self, address):
            raise PermissionError("injected probe failure")

    with monkeypatch.context() as patch:
        patch.setattr(kvcached.utils.socket, "socket", Probe)
        assert cleanup.unlink() is False
    assert os.path.exists(path)
    assert cleanup.unlink() is True
    assert not os.path.exists(path)


@pytest.mark.parametrize("pp_rank", [0, 1])
def test_completed_parent_cleanup_leaves_a_replacement_directory(socket_root, pp_rank):
    """vLLM calls the owner's shutdown more than once per teardown. After
    the first call removed everything, a same-name replacement paused
    between its makedirs() and bind() must keep the directory it created,
    so its bind cannot fail with ENOENT."""
    path = tp_ipc_util.get_worker_socket_path(0, pp_rank)
    _bind_worker_socket(path).close()
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=1, pp_size=2)
    assert cleanup.unlink() is True
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)

    os.makedirs(os.path.dirname(path))  # the replacement, before its bind
    assert cleanup.unlink() is True

    assert os.path.isdir(os.path.dirname(path))
    _bind_worker_socket(path).close()  # the replacement's bind succeeds


def test_parent_cleanup_retry_that_removes_nothing_leaves_directories_alone(socket_root):
    """A retry kept for a live worker removes no directory once that
    worker's own stop has removed its socket: the empty directory it finds
    then belongs to whoever created it again."""
    paths = [tp_ipc_util.get_worker_socket_path(rank) for rank in range(2)]
    workers = [_bind_worker_socket(path) for path in paths]
    cleanup = kvcached.utils.WorkerSocketCleanup(tp_ipc_util.SOCKET_DIR, tp_size=2, pp_size=1)
    workers[0].close()
    assert cleanup.unlink() is False  # w1 is still served
    assert os.path.exists(paths[1])

    workers[1].close()  # the worker's own stop: unlink, then rmdir
    os.unlink(paths[1])
    os.rmdir(tp_ipc_util.SOCKET_DIR)
    os.makedirs(tp_ipc_util.SOCKET_DIR)  # a replacement, before its bind
    assert cleanup.unlink() is True

    assert os.path.isdir(tp_ipc_util.SOCKET_DIR)
    _bind_worker_socket(paths[1]).close()


def test_socket_dir_of_a_path_inverts_the_listener_rule(socket_root):
    for rank, pp_rank in ((0, 0), (1, 0), (0, 1), (3, 2)):
        path = tp_ipc_util.get_worker_socket_path(rank, pp_rank)
        assert kvcached.utils.get_tp_socket_dir_of(path) == tp_ipc_util.SOCKET_DIR


def test_parent_cleanup_from_reported_paths_removes_them_and_their_directories(socket_root):
    """The SGLang schedulers report the sockets their listeners bound (issue
    #548); the deployment root and a pp stage directory go once empty, as
    the worker's own stop removes them."""
    paths = [tp_ipc_util.get_worker_socket_path(rank, pp_rank)
             for pp_rank in range(2) for rank in range(2)]
    for path in paths:
        _bind_worker_socket(path).close()
    absent = tp_ipc_util.get_worker_socket_path(2)
    cleanup = kvcached.utils.WorkerSocketCleanup.for_paths([*paths, absent])

    assert cleanup.unlink() is True

    for path in paths:
        assert not os.path.exists(path)
    assert not os.path.exists(os.path.join(tp_ipc_util.SOCKET_DIR, "pp1"))
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)
    _bind_worker_socket(absent).close()  # a node created after the capture
    assert cleanup.unlink() is True
    assert os.path.exists(absent)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
