# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Single-node SGLang runtime reports. No KV pool or listener is required."""

import atexit
import functools
import os
import sys
import threading
from contextvars import ContextVar
from typing import Any

from kvcached import runtime_reservations, utils
from kvcached.integration.sglang.scheduler.pipeline import scheduler_parallel
from kvcached.runtime_memory_reports import FRESHNESS_TTL, Manifest

logger = utils.get_kvcached_logger()
_KEY = "_kvcached_runtime_report"


def install_launch(engine_mod):
    """ServerArgs carries private launch data across both fork and spawn."""
    from kvcached.integration.patch_base import enable_kvcached

    engine = engine_mod.Engine
    launch = getattr(engine, "_launch_scheduler_processes", None)
    if launch is None:
        return
    original = launch.__func__
    pending: ContextVar[tuple[Any, Any]] = ContextVar("sglang_launch", default=(None, None))

    @functools.wraps(original)
    def wrapped(cls, server_args, *args, **kwargs):
        if not enable_kvcached():
            return original(cls, server_args, *args, **kwargs)
        get_parallel = getattr(engine_mod, "get_parallel", None)
        try:
            parallel = get_parallel() if get_parallel is not None else None
        except (AttributeError, RuntimeError, ValueError):
            parallel = None
        if parallel is None:
            parallel = server_args
        try:
            dp_ranks = getattr(parallel, "num_dp_ranks", getattr(parallel, "dp_size", 1))
            get_exec = getattr(engine_mod, "get_exec", None)
            moe = get_exec().moe if get_exec is not None else server_args
            if (parallel.nnodes != 1 or dp_ranks != 1
                    or getattr(moe, "ep_join_mode", None) == "scale"):
                manifest = None
            else:
                # In 0.5.18 the size properties read groups that don't exist yet.
                context = sys.modules.get("sglang.srt.runtime_context")
                if (parallel is not server_args and context is not None
                        and hasattr(context, "configured_tp_size")):
                    tp, pp = context.configured_tp_size(), context.configured_pp_size()
                else:
                    tp, pp = parallel.tp_size, parallel.pp_size
                manifest = Manifest.create(utils.DEFAULT_IPC_NAME, tp_size=tp, pp_size=pp)
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            logger.warning("Cannot determine SGLang report topology: %s", error)
            manifest = None
        if manifest is None:
            return original(cls, server_args, *args, **kwargs)
        try:
            manifest.publish()
        except (OSError, ValueError) as error:
            logger.warning("Cannot publish SGLang runtime manifest: %s", error)
            return original(cls, server_args, *args, **kwargs)
        # Readiness may never be called. Keep launch cleanup until the owner takes over.
        atexit.register(manifest.cleanup_on_exit)
        try:
            setattr(server_args, _KEY, manifest)
            try:
                result, processes = original(cls, server_args, *args, **kwargs)
            finally:
                delattr(server_args, _KEY)
            setattr(result, _KEY, manifest)
            if pending.get()[0] is server_args:
                pending.set((server_args, result))
            return result, processes
        except BaseException:
            atexit.unregister(manifest.cleanup_on_exit)
            manifest.cleanup()
            raise

    engine._launch_scheduler_processes = classmethod(wrapped)

    outer = getattr(engine, "_launch_subprocesses", None)
    if outer is None:
        return

    @functools.wraps(outer.__func__)
    def launch_subprocesses(cls, server_args, *args, **kwargs):
        # Tokenizer setup can fail after the schedulers launch but before readiness.
        token = pending.set((server_args, None))
        try:
            return outer.__func__(cls, server_args, *args, **kwargs)
        except BaseException:
            # Readiness removes the manifest from the result on ownership transfer.
            finish_launch(pending.get()[1], owned=False)
            raise
        finally:
            pending.reset(token)

    engine._launch_subprocesses = classmethod(launch_subprocesses)


def finish_launch(result, *, owned: bool) -> None:
    manifest = getattr(result, _KEY, None)
    if manifest is not None:
        delattr(result, _KEY)
        atexit.unregister(manifest.cleanup_on_exit)
        if not owned:
            manifest.cleanup()


def ready_manifest(result) -> Manifest | None:
    manifest = getattr(result, _KEY, None)
    if manifest is None:
        return None
    reported = {info.pop(_KEY, None) for info in result.scheduler_infos}
    if reported != {member["report_id"] for member in manifest.members}:
        logger.warning("Incomplete SGLang runtime report handshake for %s", manifest.ipc_name)
    return manifest


class _Worker:
    def __init__(self, manifest: Manifest, member: dict[str, Any]):
        self.manifest = manifest
        self.member = member
        self.pid = os.getpid()
        self.changed = threading.Event()
        self.write_lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self.run, name="kvcached-reports", daemon=True)
        try:
            from kvcached.vmm_ops import current_device_pci_bus_id

            self.bdf = current_device_pci_bus_id()
        except (ImportError, OSError, AttributeError, RuntimeError) as error:
            logger.warning("Cannot resolve worker PCI BDF: %s", error)
            self.bdf = None

    def publish(self):
        try:
            rows = runtime_reservations.get_runtime_reservation_snapshots(integration="sglang")
            with self.write_lock:
                if not self.stopped:
                    self.manifest.publish_worker(self.member, self.bdf, rows)
        except Exception as error:
            logger.warning("Cannot publish SGLang runtime memory report: %s", error)

    def run(self):
        while not self.stopped:
            self.changed.wait(FRESHNESS_TTL / 3)
            self.changed.clear()
            if not self.stopped:
                self.publish()


_worker: _Worker | None = None


def start_worker(scheduler, info):
    global _worker
    manifest = getattr(getattr(scheduler, "server_args", None), _KEY, None)
    if manifest is None:
        return
    try:
        parallel = scheduler_parallel(scheduler)
        member = next(item for item in manifest.members
                      if item["tp_rank"] == parallel.tp_rank and item["pp_stage"] == parallel.pp_rank)
        info[_KEY] = member["report_id"]
        if _worker is not None and _worker.pid == os.getpid() and _worker.member == member:
            return
        stop_worker()
        worker = _Worker(manifest, member)
        worker.publish()
        worker.thread.start()
    except Exception as error:
        logger.warning("Cannot start SGLang runtime reporting: %s", error)
        return
    _worker = worker
    atexit.register(stop_worker)


def notify_worker():
    worker = _worker
    if worker is not None and worker.pid == os.getpid():
        worker.changed.set()


def stop_worker():
    global _worker
    worker, _worker = _worker, None
    if worker is None or worker.pid != os.getpid():
        return
    atexit.unregister(stop_worker)
    worker.stopped = True
    worker.changed.set()
    with worker.write_lock:
        worker.manifest.cleanup(worker.member)
    worker.thread.join(timeout=1)
