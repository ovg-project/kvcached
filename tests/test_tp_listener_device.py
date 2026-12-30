# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from unittest import mock

import pytest


def _mock_torch(monkeypatch, current_device=0):
    torch = mock.MagicMock()
    torch.__version__ = "2.6.0"
    torch.__spec__ = ModuleSpec("torch", loader=None)
    torch.cuda.current_device.return_value = current_device

    def parse_device(device):
        value = str(device)
        index = int(value.split(":", 1)[1]) if ":" in value else None
        return SimpleNamespace(index=index)

    torch.device.side_effect = parse_device
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


@pytest.mark.parametrize("integration", ["vllm", "sglang"])
@pytest.mark.parametrize("device", [None, "cuda", "hip"])
def test_interface_resolves_device_before_listener(monkeypatch, integration, device):
    torch = _mock_torch(monkeypatch, current_device=3)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())
    module_name = f"kvcached.integration.{integration}.interfaces"
    interfaces = _fresh_interfaces(monkeypatch, module_name)
    listener = mock.Mock()
    monkeypatch.setattr(interfaces, "start_worker_listener_thread", listener)
    kwargs = {"tp_rank": 2, "world_size": 4, "device": device}
    if integration == "vllm":
        kwargs["is_worker"] = True
    interfaces.init_kvcached(**kwargs)
    listener.assert_called_once_with(2, 0, device_index=3)
    torch.cuda.current_device.assert_called_once()


def _fresh_interfaces(monkeypatch, name):
    # Restore even a formerly absent module and its parent attribute. Loading
    # under a torch mock must not affect subsequent tests using real tensors.
    parent, _, attr = name.rpartition(".")
    package = importlib.import_module(parent)
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    monkeypatch.setattr(package, attr, None, raising=False)
    return importlib.import_module(name)


@pytest.mark.parametrize("backend", ["cuda", "npu"])
def test_listener_device_binding(monkeypatch, tmp_path, backend):
    torch = _mock_torch(monkeypatch)
    torch.version = SimpleNamespace(cuda="12.0" if backend == "cuda" else None, hip=None)
    set_device = getattr(torch, backend).set_device
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())

    import kvcached.tp_ipc_util as tp_ipc_util

    root = tmp_path / "ipc"
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", str(root))
    monkeypatch.setattr(tp_ipc_util, "_listeners", {})
    set_device.side_effect = RuntimeError("device binding failed")
    with pytest.raises(RuntimeError, match="device binding failed"):
        tp_ipc_util.start_worker_listener_thread(2, device_index=3)
    assert not tp_ipc_util.listener_running(2)
    assert not root.exists()

    # Retry the same rank and verify which thread called set_device.
    bound = []
    set_device.side_effect = lambda index: bound.append((threading.current_thread(), index))
    try:
        tp_ipc_util.start_worker_listener_thread(2, device_index=3)
        listener = tp_ipc_util._listeners[(2, 0)]
        assert bound == [(listener.thread, 3)]
        assert listener.thread is not None and listener.thread.is_alive()
    finally:
        assert tp_ipc_util.stop_worker_listener_threads()
    assert not root.exists()


def test_listener_timeout_keeps_busy_thread_for_shutdown(monkeypatch, tmp_path):
    torch = _mock_torch(monkeypatch)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())
    import kvcached.tp_ipc_util as ipc

    root = tmp_path / "ipc"
    monkeypatch.setattr(ipc, "SOCKET_DIR", str(root))
    monkeypatch.setattr(ipc, "_listeners", {})
    monkeypatch.setattr(ipc, "IPC_TIMEOUT_S", 0.05)
    release = threading.Event()
    torch.cuda.set_device.side_effect = lambda _: release.wait(10)
    stop = ipc._WorkerListener.stop
    monkeypatch.setattr(ipc._WorkerListener, "stop", lambda self, timeout=0: stop(self, timeout))
    try:
        with pytest.raises(FutureTimeoutError):
            ipc.start_worker_listener_thread(2, device_index=3)
        assert ipc.listener_running(2)
        assert ipc._listeners[(2, 0)].stop_event.is_set()
    finally:
        release.set()
        assert ipc.stop_worker_listener_threads()
    assert not root.exists()


@pytest.mark.parametrize("device_index", [None, 1])
def test_listener_start_failure_releases_bound_socket(monkeypatch, tmp_path, device_index):
    _mock_torch(monkeypatch)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())

    import kvcached.tp_ipc_util as ipc

    root = tmp_path / "ipc"
    monkeypatch.setattr(ipc, "SOCKET_DIR", str(root))
    monkeypatch.setattr(ipc, "_listeners", {})
    with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("cannot start thread")):
        with pytest.raises(RuntimeError, match="cannot start thread"):
            ipc.start_worker_listener_thread(0, pp_rank=1, device_index=device_index)
    assert not ipc.listener_running(0, pp_rank=1)
    assert not root.exists()

    try:
        ipc.start_worker_listener_thread(0, pp_rank=1, device_index=device_index)
        assert ipc.listener_running(0, pp_rank=1)
    finally:
        assert ipc.stop_worker_listener_threads()
    assert not root.exists()


@pytest.mark.parametrize("integration", ["vllm", "sglang"])
@pytest.mark.parametrize("device", ["cuda:3", "hip:3"])
def test_worker_listener_uses_explicit_device(monkeypatch, integration, device):
    _mock_torch(monkeypatch, current_device=0)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())

    module_name = f"kvcached.integration.{integration}.interfaces"
    interfaces = _fresh_interfaces(monkeypatch, module_name)
    listener = mock.Mock()
    monkeypatch.setattr(interfaces, "start_worker_listener_thread", listener)

    kwargs = {
        "tp_rank": 2,
        "world_size": 4,
        "pp_rank": 1,
        "device": device,
    }
    if integration == "vllm":
        kwargs["is_worker"] = True
    interfaces.init_kvcached(**kwargs)

    listener.assert_called_once_with(2, 1, device_index=3)


def test_vllm_worker_promotion_keeps_initial_npu(monkeypatch):
    torch = _mock_torch(monkeypatch)
    torch.version = SimpleNamespace(cuda=None, hip=None)
    torch.npu.current_device.return_value = 0
    native = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", native)
    api = _fresh_interfaces(monkeypatch, "kvcached.integration.vllm.interfaces")
    listener = mock.Mock()
    monkeypatch.setattr(api, "start_worker_listener_thread", listener)

    api.init_kvcached(device="npu")
    assert native.init_kvcached.call_args.args[0] == "npu:0"
    torch.npu.current_device.return_value = 1
    api.init_kvcached(is_worker=True, device="npu:1")
    listener.assert_called_once_with(0, 0, device_index=0)


def test_vllm_reinit_listener_uses_initialized_device(monkeypatch):
    _mock_torch(monkeypatch, current_device=0)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", mock.MagicMock())

    module_name = "kvcached.integration.vllm.interfaces"
    interfaces = _fresh_interfaces(monkeypatch, module_name)
    listener = mock.Mock()
    monkeypatch.setattr(interfaces, "start_worker_listener_thread", listener)
    monkeypatch.setattr(interfaces, "_kvcached_initialized", True)
    monkeypatch.setattr(interfaces, "_kvcached_device", "cuda:3")
    monkeypatch.setattr(interfaces, "_is_worker", False)

    interfaces.init_kvcached(
        tp_rank=2,
        world_size=4,
        pp_rank=1,
        is_worker=True,
        device="cuda:1",
    )

    listener.assert_called_once_with(2, 1, device_index=3)


@pytest.mark.parametrize("promote", [False, True])
def test_vllm_retry_worker_binding(monkeypatch, promote):
    """A failed device bind must not make a later worker init a no-op."""
    _mock_torch(monkeypatch)
    native = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", native)
    name = "kvcached.integration.vllm.interfaces"
    api = _fresh_interfaces(monkeypatch, name)
    listener = mock.Mock(side_effect=[RuntimeError("bind failed"), None])
    monkeypatch.setattr(api, "start_worker_listener_thread", listener)
    monkeypatch.setattr(api, "stop_worker_listener_threads", lambda: True)

    if promote:
        api.init_kvcached(device="cuda:3")
    with pytest.raises(RuntimeError, match="bind failed"):
        api.init_kvcached(is_worker=True, device="cuda:3")
    assert not api._is_worker
    assert api._kvcached_initialized is promote
    assert api.should_use_worker_ipc() is promote
    assert native.shutdown_kvcached.call_count == int(not promote)

    api.init_kvcached(is_worker=True, device="cuda:3")
    api.init_kvcached(is_worker=True, device="cuda:3")
    assert listener.call_args_list == [mock.call(0, 0, device_index=3)] * 2
    assert native.init_kvcached.call_count == (1 if promote else 2)
    assert not api.should_use_worker_ipc()
    assert api.shutdown_kvcached()


def test_vllm_worker_cleanup_must_finish_before_retry(monkeypatch):
    _mock_torch(monkeypatch)
    native = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", native)
    name = "kvcached.integration.vllm.interfaces"
    api = _fresh_interfaces(monkeypatch, name)
    listener = mock.Mock(side_effect=[RuntimeError("bind failed"), None])
    monkeypatch.setattr(api, "start_worker_listener_thread", listener)
    monkeypatch.setattr(api, "stop_worker_listener_threads", mock.Mock(side_effect=[False, True, True]))

    with pytest.raises(RuntimeError, match="bind failed"):
        api.init_kvcached(is_worker=True, device="cuda:3")
    assert not api.should_use_worker_ipc()
    with pytest.raises(RuntimeError, match="not initialized"):
        api.get_world_size()
    with pytest.raises(RuntimeError, match="shutdown_kvcached"):
        api.init_kvcached(is_worker=True, device="cuda:3")
    native.shutdown_kvcached.assert_not_called()
    assert listener.call_count == 1
    assert api.shutdown_kvcached()
    native.shutdown_kvcached.assert_called_once_with()
    api.init_kvcached(is_worker=True, device="cuda:3")
    assert listener.call_count == 2
    assert api.get_world_size() == 1
    assert api.shutdown_kvcached()
