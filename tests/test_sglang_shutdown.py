# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Readiness keeps child/signal ownership and sockets, never control-file metadata."""

import os
import sys
import types
from typing import Callable
from unittest.mock import Mock

import pytest

from kvcached.integration.sglang import shutdown


@pytest.mark.parametrize("explicit", [None, "named"])
def test_dp_controller_propagates_one_base_to_all_workers(monkeypatch, explicit):
    from kvcached import utils

    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "auto")
    if explicit:
        monkeypatch.setenv("KVCACHED_IPC_NAME", explicit)
    else:
        monkeypatch.delenv("KVCACHED_IPC_NAME", raising=False)

    def launch(pipe_writer):
        assert os.environ["KVCACHED_IPC_NAME"] == (explicit or "auto")
        raise RuntimeError("spawn failed")

    controller = types.SimpleNamespace(mp=types.SimpleNamespace(), run_data_parallel_controller_process=launch)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", types.SimpleNamespace(
        data_parallel_controller=controller))
    with pytest.raises(RuntimeError, match="spawn failed"):
        shutdown._run_data_parallel_controller_process(pipe_writer=Mock())
    assert os.environ.get("KVCACHED_IPC_NAME") == explicit


@pytest.mark.parametrize("source", ["runner", "ps", "runtime"])
@pytest.mark.parametrize("dp,attention,rank,expected", [
    (2, 1, 1, "engine_dp1"), (2, 1, 0, "engine"),
    (1, 2, 1, "engine"), (2, 2, 1, "engine"), (1, 1, None, "engine"),
])
def test_only_independent_replicas_split_worker_ipc(monkeypatch, source, dp, attention, rank, expected):
    from test_sglang_dsv4_kv_pool_patch import _load_modules

    interfaces, patches, _ = _load_modules(monkeypatch)
    from kvcached import tp_ipc_util, utils

    parallel = types.SimpleNamespace(dp_size=dp, attn_dp_size=attention, dp_rank=rank)
    context = types.SimpleNamespace(get_parallel=Mock(side_effect=ValueError("not published")))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context)
    assert interfaces.independent_replica() == 0
    context.get_parallel.assert_not_called()
    context.get_parallel = lambda: parallel if source == "runtime" else types.SimpleNamespace()

    class Runner(types.SimpleNamespace):
        is_draft_worker = False
        token_to_kv_pool_allocator = None

        def _init_pools(self):
            interfaces.init_kvcached(device="cuda:0", world_size=2)

    runner = Runner()
    if source == "runner":
        runner.dp_rank = rank
        runner.server_args = types.SimpleNamespace(dp_size=dp, enable_dp_attention=attention > 1)
    elif source == "ps":
        runner.ps = parallel
    patch = patches.DeepSeekV4RunnerOwnershipPatch()
    assert patch.patch_pool_initialization(types.SimpleNamespace(ModelRunner=Runner))
    monkeypatch.setenv("KVCACHED_IPC_NAME", "engine")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "engine")
    directory = utils.get_tp_socket_dir()
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", directory)

    def check(*args, **kwargs):
        assert os.environ["KVCACHED_IPC_NAME"] == utils.DEFAULT_IPC_NAME == expected
        assert tp_ipc_util.SOCKET_DIR == utils.get_tp_socket_dir(expected)

    interfaces._init_kvcached_impl = Mock(side_effect=RuntimeError("VMM"))
    interfaces.start_worker_listener_thread = Mock(side_effect=check)
    interfaces.stop_worker_listener_threads = Mock(side_effect=[False, True])
    with pytest.raises(RuntimeError, match="VMM"):
        runner._init_pools()
    assert interfaces.independent_replica() == 0
    assert os.environ["KVCACHED_IPC_NAME"] == utils.DEFAULT_IPC_NAME == "engine"
    assert tp_ipc_util.SOCKET_DIR == directory
    interfaces._init_kvcached_impl = Mock(side_effect=check)
    runner._init_pools()
    runner._init_pools()
    interfaces.start_worker_listener_thread.assert_called_once()
    assert not interfaces.shutdown_kvcached()
    check()
    assert interfaces.shutdown_kvcached()
    assert os.environ["KVCACHED_IPC_NAME"] == utils.DEFAULT_IPC_NAME == "engine"
    assert tp_ipc_util.SOCKET_DIR == directory


@pytest.mark.parametrize("deferred", [False, True])
def test_failed_listener_start_restores_replica_after_cleanup(monkeypatch, deferred):
    from test_sglang_dsv4_kv_pool_patch import _load_modules

    interfaces, _, _ = _load_modules(monkeypatch)
    from kvcached import tp_ipc_util, utils

    monkeypatch.delenv("KVCACHED_IPC_NAME", raising=False)
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "engine")
    directory = utils.get_tp_socket_dir()
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", directory)
    interfaces.independent_replica = lambda: 1
    interfaces._init_kvcached_impl = Mock()
    interfaces._shutdown_kvcached_impl = Mock()
    interfaces.start_worker_listener_thread = Mock(side_effect=[OSError("bind failed"), None])
    interfaces.stop_worker_listener_threads = Mock(side_effect=[False, True, True] if deferred else [True, True])

    with pytest.raises(OSError, match="bind failed"):
        interfaces.init_kvcached(device="cuda:0", world_size=2)
    assert not interfaces._kvcached_initialized
    if deferred:
        interfaces._shutdown_kvcached_impl.assert_not_called()
        assert os.environ["KVCACHED_IPC_NAME"] == utils.DEFAULT_IPC_NAME == "engine_dp1"
        assert tp_ipc_util.SOCKET_DIR == utils.get_tp_socket_dir("engine_dp1")
        with pytest.raises(RuntimeError, match="cleanup"):
            interfaces.init_kvcached(device="cuda:0", world_size=2)
        assert interfaces.shutdown_kvcached()

    interfaces._shutdown_kvcached_impl.assert_called_once()
    assert "KVCACHED_IPC_NAME" not in os.environ
    assert utils.DEFAULT_IPC_NAME == "engine"
    assert tp_ipc_util.SOCKET_DIR == directory
    interfaces.init_kvcached(device="cuda:0", world_size=2)
    assert interfaces.start_worker_listener_thread.call_count == 2
    assert os.environ["KVCACHED_IPC_NAME"] == "engine_dp1"
    assert interfaces.shutdown_kvcached()


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("children", [True, False])
def test_readiness_keeps_native_payload_and_registers_only_owned_children(
    monkeypatch, enabled, children
):
    monkeypatch.setenv("ENABLE_KVCACHED", str(enabled).lower())
    callbacks: list[Callable[[], None]] = []
    monkeypatch.setattr(shutdown, "register_owner_sigterm_cleanup", callbacks.append)
    payload = {"status": "ready", "max_req_input_len": 512}

    class Scheduler:
        def get_init_info(self):
            return payload

    class InitResult:
        def __init__(self):
            self.scheduler_infos = [payload]
            self.all_child_pids = [os.getpid()] if children else []
            self.wait_for_ready = lambda: "ready"

    kill_calls = Mock()

    def kill(parent_pid, include_parent=True, skip_pid=None, wait_timeout=60):
        kill_calls(parent_pid, include_parent=include_parent)

    monkeypatch.setattr(shutdown, "_bound_worker_sockets", list)
    controller = Mock()
    engine = types.SimpleNamespace(
        Engine=type("Engine", (), {}),
        SchedulerInitResult=InitResult,
        kill_process_tree=kill,
        run_data_parallel_controller_process=controller,
    )
    scheduler = types.SimpleNamespace(Scheduler=Scheduler)
    tokenizer = types.SimpleNamespace(kill_process_tree=kill)
    patch = shutdown.SGLangShutdownPatch()
    assert patch.patch_shutdown(engine, scheduler, tokenizer)
    assert patch.patch_shutdown(engine, scheduler, tokenizer)
    result = InitResult()
    assert result.wait_for_ready() == "ready"
    assert Scheduler().get_init_info() is payload
    assert result.scheduler_infos == [payload]
    assert "_kvcached_ipc_names" not in payload
    assert payload.get(shutdown._SOCKETS_KEY) == ([] if enabled else None)
    assert engine.run_data_parallel_controller_process is shutdown._run_data_parallel_controller_process
    assert len(callbacks) == int(enabled and children)
    if callbacks:
        callbacks[0]()
        kill_calls.assert_called_once_with(os.getpid(), include_parent=False)


def test_inherited_owner_never_stops_child_process_tree(monkeypatch):
    kill = Mock()
    owner = shutdown._ShutdownOwner((), kill)
    monkeypatch.setattr(shutdown.os, "getpid", lambda: owner.pid + 1)
    owner.shutdown()
    kill.assert_not_called()


def test_completed_owner_cannot_stop_later_children():
    process = Mock()
    process.is_running.return_value = False
    kill = Mock()
    owner = shutdown._ShutdownOwner((process,), kill)
    owner.shutdown()
    kill.assert_not_called()
