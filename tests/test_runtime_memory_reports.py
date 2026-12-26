# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import json
import multiprocessing
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from kvcached import runtime_memory_reports as reports, utils
from kvcached.integration.sglang import memory_reports, shutdown
from kvcached.observability import SCHEMA_VERSION, RuntimeReservationSnapshot

BDF = "0000:01:00.0"
RESERVATION = RuntimeReservationSnapshot(SCHEMA_VERSION, "sglang", "cuda:0", "workspace", 42, 1)


@pytest.fixture(autouse=True)
def report_root(monkeypatch, tmp_path):
    monkeypatch.setenv("KVCACHED_RUNTIME_REPORT_ROOT", str(tmp_path))
    yield
    memory_reports.stop_worker()


def instance():
    result, = reports.discover_runtime_reports()
    return result


def test_missing_then_fresh_empty_then_shared_device(tmp_path):
    manifest = reports.Manifest.create("serve", tp_size=2, pp_size=1)
    manifest.publish()
    assert instance()["status"] == "partial"
    first, second = manifest.members
    manifest.publish_worker(first, BDF, [])
    result = instance()
    assert result["status"] == "partial"
    assert result["num_bytes"] is None
    assert [row["status"] for row in result["members"]] == ["fresh", "missing"]
    manifest.publish_worker(second, BDF, [])
    assert instance()["num_bytes"] == 0
    for member in manifest.members:
        manifest.publish_worker(member, BDF, [RESERVATION])
    result = instance()
    assert result["status"] == "complete"
    assert result["num_bytes"] == 84
    assert [row["pci_bdf"] for row in result["members"]] == [BDF, BDF]
    assert len(list(tmp_path.glob("report-*.json"))) == 2


@pytest.mark.parametrize("reason", ["expired", "dead", "reused"])
def test_stale_report_is_not_zero(reason, monkeypatch):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    manifest.publish_worker(manifest.members[0], BDF, [RESERVATION])
    if reason == "expired":
        monkeypatch.setattr(reports.time, "monotonic", lambda: manifest.created_at + 60)
    else:
        monkeypatch.setattr(reports, "_process_start", lambda pid: None if reason == "dead" else -1)
    result = instance()
    assert result["status"] == result["members"][0]["status"] == "stale"
    assert result["num_bytes"] is None
    assert "reservations" not in result["members"][0]


def test_restart_ignores_late_writes_and_cleanup_from_old_generation(monkeypatch):
    old = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    old.publish()
    old.publish_worker(old.members[0], BDF, [RESERVATION])
    monkeypatch.setattr(reports.time, "time", lambda: 1)
    current = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    current.publish()
    assert instance()["generation"] == current.generation != old.generation
    assert instance()["status"] == "partial"
    current.publish_worker(current.members[0], BDF, [])
    old.publish_worker(old.members[0], BDF, [RESERVATION])
    assert old._path(old.members[0]).exists()
    assert instance()["num_bytes"] == 0
    old.cleanup()
    assert instance()["num_bytes"] == 0
    current.cleanup()
    assert reports.discover_runtime_reports() == []


def test_failed_launch_preserves_live_predecessor(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    old = reports.Manifest.create(utils.DEFAULT_IPC_NAME, tp_size=1, pp_size=1)
    old.publish()
    old.publish_worker(old.members[0], BDF, [])
    assert instance()["status"] == "complete"

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            assert instance()["generation"] == getattr(server_args, memory_reports._KEY).generation
            raise RuntimeError("second launch failed")

    memory_reports.install_launch(SimpleNamespace(Engine=Engine))
    with pytest.raises(RuntimeError, match="second launch failed"):
        Engine._launch_scheduler_processes(SimpleNamespace(nnodes=1, tp_size=1, pp_size=1))
    assert instance()["generation"] == old.generation
    old.publish_worker(old.members[0], BDF, [RESERVATION])
    result = instance()
    assert result["status"] == "complete" and result["num_bytes"] == 42


def test_retirement_during_worker_replace(monkeypatch, tmp_path):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    replace_file = os.replace

    def retire_before_replace(src, dst):
        manifest.cleanup()
        replace_file(src, dst)

    replace_spy = Mock(side_effect=retire_before_replace)
    monkeypatch.setattr(os, "replace", replace_spy)
    manifest.publish_worker(manifest.members[0], BDF, [])
    assert not list(tmp_path.iterdir())
    manifest.publish_worker(manifest.members[0], BDF, [])
    replace_spy.assert_called_once()


def _crash_launcher():
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    manifest.publish_worker(manifest.members[0], BDF, [RESERVATION])
    os._exit(1)


def test_restart_retires_crashed_generation(tmp_path):
    context = multiprocessing.get_context("spawn")
    launcher = context.Process(target=_crash_launcher)
    launcher.start()
    launcher.join(10)
    assert launcher.exitcode == 1
    assert instance()["status"] == "stale"
    current = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    current.publish()
    current.publish_worker(current.members[0], BDF, [])
    assert instance()["num_bytes"] == 0
    current.cleanup()
    assert reports.discover_runtime_reports() == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["pid_reused", "retired_during_scan"])
def test_failed_successor_does_not_hide_live_predecessor(monkeypatch, failure):
    old = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    old.publish()
    old.publish_worker(old.members[0], BDF, [RESERVATION])
    newer = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    if failure == "pid_reused":
        replace(newer, pid_start=-1).publish()
    else:
        newer.publish()
        read = reports._read_member

        def retire_during_read(manifest, member, ttl):
            if manifest.generation == newer.generation:
                newer.cleanup()
            return read(manifest, member, ttl)

        monkeypatch.setattr(reports, "_read_member", retire_during_read)
    result = instance()
    assert result["generation"] == old.generation and result["num_bytes"] == 42


def test_future_manifest_cannot_hide_current_generation():
    current = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    current.publish()
    replace(current, created_at=current.created_at + 60, generation="f" * 32).publish()
    assert instance()["generation"] == current.generation


def test_generation_tie_and_integer_timestamps(monkeypatch):
    monkeypatch.setattr(reports.time, "monotonic", lambda: 100)
    first = reports.Manifest.create("../a/b", tp_size=1, pp_size=1)
    latest = replace(first, generation="f" * 32)
    latest.publish()
    latest.publish_worker(latest.members[0], BDF, [])
    replace(first, generation="0" * 32).publish()
    assert instance()["generation"] == latest.generation
    assert instance()["num_bytes"] == 0
    assert instance()["ipc_name"] == "../a/b"


@pytest.mark.parametrize("name,tp,pp", [("", 1, 1), (" ", 1, 1), ("x", 0, 1), ("x", 1, -1),
                                        ("x", True, 1), ("x", 1, 1.5)])
def test_invalid_launch(name, tp, pp):
    with pytest.raises(ValueError):
        reports.Manifest.create(name, tp_size=tp, pp_size=pp)


@pytest.mark.parametrize("start", [None, -1])
@pytest.mark.parametrize("worker", ["fresh", "missing"])
def test_dead_or_reused_launcher(monkeypatch, start, worker):
    manifest = replace(reports.Manifest.create("serve", tp_size=1, pp_size=1), pid=os.getpid() + 1)
    manifest.publish()
    if worker == "fresh":
        manifest.publish_worker(manifest.members[0], BDF, [RESERVATION])
    process_start = reports._process_start
    monkeypatch.setattr(reports, "_process_start",
                        lambda pid: start if pid == manifest.pid else process_start(pid))
    result = instance()
    assert result["status"] == "stale" and result["num_bytes"] is None
    assert result["members"][0]["status"] == worker


def test_stale_takes_precedence_over_missing(monkeypatch):
    now = time.monotonic()
    manifest = replace(reports.Manifest.create("serve", tp_size=3, pp_size=1), created_at=now - 60)
    manifest.publish()
    with monkeypatch.context() as patch:
        patch.setattr(reports.time, "monotonic", lambda: now - 30)
        manifest.publish_worker(manifest.members[2], BDF, [RESERVATION])
    manifest.publish_worker(manifest.members[0], BDF, [])
    result = instance()
    assert [row["status"] for row in result["members"]] == ["fresh", "missing", "stale"]
    assert result["status"] == "stale" and result["num_bytes"] is None


def test_proc_start_with_parentheses_and_spaces(monkeypatch):
    stat = b"123 (rank ) one) S " + b"0 " * 18 + b"456 789"
    monkeypatch.setattr(Path, "read_bytes", lambda path: stat)
    assert reports._process_start(123) == 456


@pytest.mark.parametrize("unsafe", ["symlink", "public", "wrong-owner"])
def test_default_root_must_be_private(tmp_path, monkeypatch, unsafe):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    monkeypatch.delenv("KVCACHED_RUNTIME_REPORT_ROOT")
    root = tmp_path
    if unsafe == "symlink":
        root = tmp_path / "link"
        root.symlink_to(tmp_path, target_is_directory=True)
    elif unsafe == "public":
        root.chmod(0o777)
    else:
        monkeypatch.setattr(os, "getuid", lambda: -1)
    monkeypatch.setattr(reports, "_DEFAULT_ROOT", root)
    assert reports.discover_runtime_reports() == []
    with pytest.raises(PermissionError):
        manifest.publish()
    manifest.cleanup()
    assert manifest._path().exists()


def test_discovery_skips_non_regular_files(tmp_path):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    manifest.publish_worker(manifest.members[0], BDF, [])
    for member in (manifest.members[0], None):
        path = manifest._path(member)
        target = path.rename(tmp_path / f"target-{path.name}")
        path.symlink_to(target)
        if member is not None:
            assert instance()["status"] == "partial"
        else:
            assert reports.discover_runtime_reports() == []


@pytest.mark.parametrize("change", [
    dict(tp_rank=False), dict(pp_stage=0.0),
    dict(reservations=[RESERVATION.to_dict()] * 2),
    dict(reservations=[RESERVATION.to_dict(), replace(RESERVATION, device="cuda:00").to_dict()]),
    *(dict(reservations=[dict(RESERVATION.to_dict(), **fields)]) for fields in (
        dict(device="bad"), dict(device="cuda"), dict(integration=" "), dict(pool_name=" "),
        dict(num_bytes=0), dict(num_bytes=-1))),
    *(dict(reservations=[dict(RESERVATION.to_dict(), owner_count=count)])
      for count in (0, -1, True, 1.0)),
])
def test_malformed_worker_cannot_supply_total(change):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    manifest.publish_worker(manifest.members[0], BDF, [])
    path = manifest._path(manifest.members[0])
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **change)))
    result = instance()
    assert result["status"] == "partial" and result["num_bytes"] is None


def test_corruption_and_permission_denial_are_read_only(tmp_path, monkeypatch):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    manifest.publish_worker(manifest.members[0], None, [])
    path = next(tmp_path.glob("report-*.json"))
    original = json.loads(path.read_text())
    with monkeypatch.context() as context:
        read = Path.read_text

        def denied(file, **kwargs):
            if file == path:
                raise PermissionError
            return read(file, **kwargs)

        context.setattr(Path, "read_text", denied)
        assert instance()["status"] == "partial"
    path.write_bytes(b'{"schema_version":"\xff')
    assert instance()["status"] == "partial"
    for data in ("{", "[]", json.dumps(dict(original, reservations=[{}])),
                 json.dumps(dict(original, pci_bdf={})), json.dumps(dict(original, published_at=True)),
                 json.dumps(dict(original, published_at=manifest.created_at - 1)),
                 json.dumps(dict(original, generation=0))):
        path.write_text(data)
        assert instance()["status"] == "partial"
        assert path.read_text() == data
    path = next(tmp_path.glob("manifest-*.json"))
    manifest_data = json.loads(path.read_text())
    path.rename(tmp_path / "manifest-wrong.json")
    assert reports.discover_runtime_reports() == []
    for data in ("{", json.dumps(dict(manifest_data, members=[{}])),
                 json.dumps(dict(manifest_data, created_at=float("inf"))),
                 json.dumps(dict(manifest_data, schema_version="unknown"))):
        path.write_text(data)
        assert reports.discover_runtime_reports() == []


def _patch(engine, scheduler, result):
    def stop(parent_pid, include_parent=True, skip_pid=None):
        pass

    module = SimpleNamespace(Engine=engine, SchedulerInitResult=result, kill_process_tree=stop,
                             get_parallel=lambda: SimpleNamespace(nnodes=1, dp_size=1,
                                                                  tp_size=2, pp_size=2))
    assert shutdown.SGLangShutdownPatch().patch_shutdown(
        module, SimpleNamespace(Scheduler=scheduler), SimpleNamespace())
    return module


@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 2)])
def test_launch_uses_configured_widths_before_distributed_init(monkeypatch, tp, pp):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    class Parallel:
        nnodes = dp_size = 1

        @property
        def tp_size(self):
            raise AssertionError("tensor model parallel group is not initialized")

        @property
        def pp_size(self):
            raise AssertionError("pipeline model parallel group is not initialized")

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            members = instance()["members"]
            assert [(m["pp_stage"], m["tp_rank"]) for m in members] == [
                (stage, rank) for stage in range(pp) for rank in range(tp)]
            return SimpleNamespace(), []

    runtime = SimpleNamespace(get_parallel=Parallel, configured_tp_size=lambda: tp,
                              configured_pp_size=lambda: pp)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", runtime)
    memory_reports.install_launch(SimpleNamespace(Engine=Engine, get_parallel=runtime.get_parallel))
    result, _ = Engine._launch_scheduler_processes(SimpleNamespace())
    memory_reports.finish_launch(result, owned=False)


@pytest.mark.parametrize("getter", [None, lambda: None, Mock(side_effect=RuntimeError)])
def test_legacy_launch_uses_server_args(monkeypatch, getter):
    """SGLang 0.5.13–0.5.17 has no engine.get_parallel."""
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "legacy")
    args = SimpleNamespace(nnodes=1, dp_size=1, tp_size=2, pp_size=2)

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            return SimpleNamespace(), getattr(server_args, memory_reports._KEY)

    module = SimpleNamespace(Engine=Engine)
    if getter is not None:
        module.get_parallel = getter
    memory_reports.install_launch(module)
    result, launch = Engine._launch_scheduler_processes(args)
    assert not hasattr(args, memory_reports._KEY)
    assert getattr(result, memory_reports._KEY) is launch
    memory_reports.finish_launch(result, owned=False)
    assert [(item["pp_stage"], item["tp_rank"]) for item in launch.members] == [
        (0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize("mode", ["nnodes", "dp_size", "num_dp_ranks", "scale", "legacy_scale"])
def test_launch_skips_unsupported_topologies(monkeypatch, mode):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    parallel = SimpleNamespace(nnodes=1, dp_size=1, tp_size=1, pp_size=1)
    if mode == "legacy_scale":
        parallel.ep_join_mode = "scale"
    elif mode != "scale":
        setattr(parallel, mode, 2)
    execution = SimpleNamespace(moe=SimpleNamespace(ep_join_mode="scale" if mode == "scale" else None))

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, value):
            assert not hasattr(value, memory_reports._KEY)
            return "result", []

    module = SimpleNamespace(Engine=Engine)
    if mode != "legacy_scale":
        module.get_parallel = lambda: parallel
        module.get_exec = lambda: execution
    memory_reports.install_launch(module)
    assert Engine._launch_scheduler_processes(parallel) == ("result", [])
    assert reports.discover_runtime_reports() == []


@pytest.mark.parametrize("failure", ["launch", "ready", "timeout", "no_owner", "exit"])
def test_failed_startup_retires_generation(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(shutdown, "_capture_owner", lambda *_: None)
    callbacks: list[Any] = []
    monkeypatch.setattr(memory_reports, "atexit", SimpleNamespace(
        register=callbacks.append, unregister=callbacks.remove))

    class Result:
        def __init__(self, member):
            self.scheduler_infos = [{memory_reports._KEY: member["report_id"]}]

        def wait_for_ready(self):
            if failure == "timeout":
                raise TimeoutError
            if failure == "ready":
                raise RuntimeError("ready")
            return "ready"

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            manifest = getattr(server_args, memory_reports._KEY)
            assert instance()["generation"] == manifest.generation
            manifest.publish_worker(manifest.members[0], BDF, [])
            if failure == "launch":
                raise RuntimeError("launch")
            return Result(manifest.members[0]), []

    _patch(Engine, SimpleNamespace(get_init_info=lambda: {}), Result)
    args = SimpleNamespace()
    if failure == "launch":
        with pytest.raises(RuntimeError, match="launch"):
            Engine._launch_scheduler_processes(args)
    else:
        result, _ = Engine._launch_scheduler_processes(args)
        if failure == "exit":
            callbacks.pop()()
        elif failure == "no_owner":
            assert result.wait_for_ready() == "ready"
            assert result.scheduler_infos == [{}]
        else:
            with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError):
                result.wait_for_ready()
    assert not callbacks and not vars(args)
    assert not list(tmp_path.iterdir())


def test_tokenizer_failure_retires_only_pending_launch(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "failed")
    other = reports.Manifest.create("other", tp_size=1, pp_size=1)
    error = ValueError("tokenizer setup failed")

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            manifest = getattr(server_args, memory_reports._KEY)
            manifest.publish_worker(manifest.members[0], BDF, [])
            return SimpleNamespace(wait_for_ready=Mock()), []

        @classmethod
        def _launch_subprocesses(cls, server_args, init_tokenizer_manager_func):
            result, _ = cls._launch_scheduler_processes(server_args)
            init_tokenizer_manager_func()
            result.wait_for_ready()

    def init_tokenizer():
        assert instance()["num_bytes"] == 0
        other.publish()
        other.publish_worker(other.members[0], BDF, [RESERVATION])
        raise error

    memory_reports.install_launch(SimpleNamespace(Engine=Engine))
    args = SimpleNamespace(nnodes=1, tp_size=1, pp_size=1)
    with pytest.raises(ValueError) as caught:
        Engine._launch_subprocesses(args, init_tokenizer)
    assert caught.value is error
    assert instance()["generation"] == other.generation and instance()["num_bytes"] == 42
    other.cleanup()
    assert reports.discover_runtime_reports() == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("parallel", [SimpleNamespace(), SimpleNamespace(pp_rank=0, tp_rank=-1)])
def test_invalid_worker_rank_is_nonfatal(monkeypatch, parallel):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    scheduler = SimpleNamespace(server_args=SimpleNamespace(**{memory_reports._KEY: manifest}),
                                ps=parallel)
    warning = Mock()
    monkeypatch.setattr(memory_reports.logger, "warning", warning)
    info: dict[str, Any] = {}
    memory_reports.start_worker(scheduler, info)
    warning.assert_called_once()
    assert memory_reports._worker is None
    assert memory_reports._KEY not in info


def test_runtime_context_worker_recovers_from_snapshot_error(monkeypatch):
    """SGLang 1.0 has no scheduler.ps; ranks come from runtime_context."""
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    scheduler = SimpleNamespace(server_args=SimpleNamespace(**{memory_reports._KEY: manifest}),
                                tp_size=1, pp_group=object())
    runtime = SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_rank=0, pp_rank=0))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", runtime)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", SimpleNamespace(
        current_device_pci_bus_id=Mock(side_effect=OSError)))
    failed = threading.Event()

    def snapshots(*, integration):
        if not failed.is_set():
            failed.set()
            raise LookupError("snapshot unavailable")
        return [RESERVATION]

    monkeypatch.setattr(memory_reports.runtime_reservations, "get_runtime_reservation_snapshots",
                        snapshots)
    memory_reports.start_worker(scheduler, {})
    assert failed.is_set()
    memory_reports.notify_worker()
    assert _wait_for_rank(42)["pci_bdf"] is None


def test_worker_with_two_devices_has_ambiguous_bdf(monkeypatch):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    scheduler = SimpleNamespace(server_args=SimpleNamespace(**{memory_reports._KEY: manifest}),
                                tp_rank=0, pp_rank=0)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", SimpleNamespace(
        current_device_pci_bus_id=lambda: BDF))
    rows = [RESERVATION, replace(RESERVATION, device="cuda:1")]
    monkeypatch.setattr(memory_reports.runtime_reservations, "get_runtime_reservation_snapshots",
                        lambda **kwargs: rows)
    memory_reports.start_worker(scheduler, {})
    result = instance()
    member, = result["members"]
    assert member["status"] == "ambiguous" and member["pci_bdf"] is None
    assert result["status"] == "partial" and result["num_bytes"] is None
    assert json.loads(manifest._path(manifest.members[0]).read_text())["pci_bdf"] is None


def test_shutdown_serializes_with_inflight_write(monkeypatch, tmp_path):
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    scheduler = SimpleNamespace(server_args=SimpleNamespace(**{memory_reports._KEY: manifest}),
                                ps=SimpleNamespace(tp_rank=0, pp_rank=0))
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", None)
    memory_reports.start_worker(scheduler, {})
    worker = memory_reports._worker
    assert worker is not None
    writing, release = threading.Event(), threading.Event()
    publish = reports.Manifest.publish_worker

    def blocked(*args):
        writing.set()
        assert release.wait(5)
        publish(*args)

    monkeypatch.setattr(reports.Manifest, "publish_worker", blocked)
    memory_reports.notify_worker()
    assert writing.wait(5)
    stop = threading.Thread(target=memory_reports.stop_worker)
    stop.start()
    try:
        assert worker.changed.wait(5)
        assert list(tmp_path.glob("report-*.json"))
    finally:
        release.set()
        stop.join(5)
    assert not stop.is_alive() and not worker.thread.is_alive()
    assert list(tmp_path.iterdir()) == [manifest._path()]


def _native_scheduler(server_args, pipe, rank):
    from test_sglang_dsv4_runtime_reservation_patch import _load_sglang_modules

    class Scheduler:
        ps = SimpleNamespace(tp_size=2, tp_rank=rank % 2, pp_rank=rank // 2)

        def __init__(self):
            self.server_args = server_args

        def get_init_info(self):
            return {"status": "ready"}

    with pytest.MonkeyPatch.context() as patch:
        interfaces, _, _ = _load_sglang_modules(patch)
        getattr(sys.modules["kvcached.vmm_ops"], "current_device_pci_bus_id").return_value = BDF
        patch.setattr(shutdown, "_bound_worker_sockets", list)
        patch.setattr(memory_reports, "FRESHNESS_TTL", 0.3)
        _patch(type("Engine", (), {}), Scheduler, type("Result", (), {}))
        scheduler = Scheduler()
        pipe.send("initializing")
        assert pipe.poll(30) and pipe.recv() == "start"
        pipe.send(scheduler.get_init_info())
        assert pipe.poll(30) and pipe.recv() is None
        assert interfaces.shutdown_kvcached()


def _wait_for_rank(size, after=0, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rank = instance()["members"][-1]
        if (rank.get("published_at", 0) > after
                and sum(row["num_bytes"] for row in rank["reservations"]) == size):
            return rank
        time.sleep(0.01)
    pytest.fail(f"rank did not publish {size} bytes")


def test_registration_notifies_worker_before_heartbeat(monkeypatch):
    from test_sglang_dsv4_runtime_reservation_patch import PoolOwner, _load_sglang_modules

    interfaces, _, _ = _load_sglang_modules(monkeypatch)
    monkeypatch.setattr(memory_reports, "FRESHNESS_TTL", 300)
    monkeypatch.setitem(sys.modules, "kvcached.vmm_ops", None)
    manifest = reports.Manifest.create("serve", tp_size=1, pp_size=1)
    manifest.publish()
    scheduler = SimpleNamespace(server_args=SimpleNamespace(**{memory_reports._KEY: manifest}),
                                tp_rank=0, pp_rank=0)
    memory_reports.start_worker(scheduler, {})
    assert instance()["num_bytes"] == 0
    owner = PoolOwner()
    interfaces.register_runtime_owned_reservation("cuda:0", "workspace", 42, owner=owner)
    assert _wait_for_rank(42, timeout=0.5)["reservations"] == [RESERVATION.to_dict()]
    interfaces.register_runtime_owned_reservation("cuda:0", "workspace", 0, owner=owner)
    _wait_for_rank(0, timeout=0.5)


def test_native_scheduler_handshake_and_shutdown(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(utils, "DEFAULT_IPC_NAME", "native")
    monkeypatch.setattr(shutdown, "register_owner_sigterm_cleanup", lambda callback: True)
    context = multiprocessing.get_context("spawn")
    parents, children = zip(*(context.Pipe() for _ in range(4)))

    class InitResult:
        def __init__(self, workers):
            self.scheduler_infos: list[dict[str, Any]] = []
            self.all_child_pids = [worker.pid for worker in workers]

        def wait_for_ready(self):
            for parent in parents:
                assert parent.poll(30)
                info = parent.recv()
                assert info[memory_reports._KEY]
                self.scheduler_infos.append(info)
            return "ready"

    class Engine:
        @classmethod
        def _launch_scheduler_processes(cls, server_args):
            workers = [context.Process(target=_native_scheduler, args=(server_args, child, rank))
                       for rank, child in enumerate(children)]
            for worker in workers:
                worker.start()
            return InitResult(workers), workers

    engine = _patch(Engine, SimpleNamespace(get_init_info=lambda: {}), InitResult)
    previous = reports.Manifest.create("native", tp_size=1, pp_size=1)
    previous.publish()
    args = SimpleNamespace()
    result, workers = Engine._launch_scheduler_processes(args)
    try:
        assert not vars(args)
        for parent, child in zip(parents, children):
            child.close()
            assert parent.poll(30) and parent.recv() == "initializing"
        pending = instance()
        assert pending["generation"] == getattr(result, memory_reports._KEY).generation
        assert pending["generation"] != previous.generation
        assert pending["status"] == "partial" and pending["num_bytes"] is None
        assert [item["status"] for item in pending["members"]] == ["missing"] * 4
        for count, parent in enumerate(parents, 1):
            parent.send("start")
            assert parent.poll(30)
            states = [member["status"] for member in instance()["members"]]
            assert states == ["fresh"] * count + ["missing"] * (4 - count)

        complete = instance()
        assert complete["generation"] == pending["generation"]
        assert complete["status"] == "complete" and complete["num_bytes"] == 0
        assert result.wait_for_ready() == "ready"
        assert result.scheduler_infos == [{"status": "ready"}] * 4
        assert complete["ipc_name"] == "native"
        for member, worker in zip(complete["members"], workers):
            assert member["status"] == "fresh" and member["reservations"] == []
            assert (member["pid"], member["pci_bdf"]) == (worker.pid, BDF)
        _wait_for_rank(0, after=complete["members"][-1]["published_at"])
    finally:
        for parent in parents:
            parent.send(None)
            parent.close()
        for worker in workers:
            worker.join(10)
    assert all(worker.exitcode == 0 for worker in workers)
    assert [item["status"] for item in instance()["members"]] == ["missing"] * 4
    engine.kill_process_tree(os.getpid(), include_parent=False)
    assert instance()["generation"] == previous.generation
    previous.cleanup()
    assert not list(tmp_path.iterdir())
