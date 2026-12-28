# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle readiness and failure propagation, phase 1 (issue #375, item 5).

``KVCacheManager._post_init()`` runs in a daemon thread. Before this surface
an exception there died with the thread while ``_post_init_done`` still
opened the gate, so callers walked into a pool with no null block and no
prealloc thread. These tests pin the poll-only surface: the phase machine,
the ``wait_ready()`` gate that re-raises the background error, the broadcast
rule as shipped in phase 1 (an unmap broadcast failure, a timeout included,
is an unknown cross-rank outcome => DEGRADED; a map broadcast failure never
transitions, because it may be the expected recoverable co-tenancy capacity
miss that ``_alloc()`` rolls back and reports as a scheduling miss, #453),
the ``clear()`` window, the snapshot field, and the capability flag.

CPU-only: ``kvcached.vmm_ops`` is stubbed when the compiled extension is
unavailable, and ``PageAllocator`` is swapped for a fake in the tests that
run the real ``__init__``.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import types
import weakref
from typing import Any, Callable, Dict, Iterator, List, Optional

import pytest


def _install_vmm_ops_stub() -> None:
    stub = types.ModuleType("kvcached.vmm_ops")
    stub.PageAllocator = object  # type: ignore[attr-defined]
    stub.InternalPage = object  # type: ignore[attr-defined]
    stub.kv_tensors_created = lambda group_id=0: True  # type: ignore[attr-defined]
    stub.map_to_kv_tensors = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    stub.unmap_from_kv_tensors = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["kvcached.vmm_ops"] = stub


try:
    import kvcached.vmm_ops  # noqa: F401
except ImportError:
    _install_vmm_ops_stub()

import kvcached.kv_cache_manager as kcm  # noqa: E402
from kvcached import tp_ipc_util  # noqa: E402
from kvcached.errors import StateConsistencyError  # noqa: E402
from kvcached.lifecycle import LifecyclePhase, LifecycleState  # noqa: E402
from kvcached.locks import NoOpLock  # noqa: E402
from kvcached.observability import get_capabilities  # noqa: E402


class FakePageAllocator:
    """Records what __init__ and clear() hand it; never touches a device.

    The read-only getters describe an empty pool so the observability
    snapshot can be built against it.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        self.map_callback: Optional[Callable[..., None]] = None
        self.unmap_callback: Optional[Callable[..., None]] = None
        self.calls: List[str] = []
        self.on_call: Dict[str, Callable[[], None]] = {}

    def _record(self, name: str) -> None:
        self.calls.append(name)
        hook = self.on_call.get(name)
        if hook is not None:
            hook()

    def set_use_worker_ipc(self, value: bool) -> None:
        self._record("set_use_worker_ipc")

    def set_broadcast_map_callback(self, callback: Callable[..., None]) -> None:
        self.map_callback = callback

    def set_broadcast_unmap_callback(self, callback: Callable[..., None]) -> None:
        self.unmap_callback = callback

    def start_prealloc_thread(self) -> None:
        self._record("start_prealloc_thread")

    def stop_prealloc_thread(self) -> None:
        self._record("stop_prealloc_thread")

    def release_shared_segment(self) -> bool:
        self._record("release_shared_segment")
        return True

    def free_pages(self, page_ids: List[int]) -> None:
        self._record("free_pages")

    def trim(self) -> None:
        self._record("trim")

    def reset_free_page_order(self) -> None:
        self._record("reset_free_page_order")

    def get_page_state(self) -> Dict[str, int]:
        return {"total_pages": 4, "free_pages": 4, "inuse_pages": 0,
                "reserved_pages": 0}

    def get_num_free_pages(self) -> int:
        return 4

    def get_num_reserved_pages(self) -> int:
        return 0

    def get_avail_physical_pages(self) -> int:
        return 4

    def get_resize_target(self) -> int:
        return -1


class FakeInternalPage:

    @staticmethod
    def get_num_blocks(page_size: int, block_mem_size: int) -> int:
        return page_size // block_mem_size


class FakePage:
    """Just enough of the C++ InternalPage for _alloc()'s page loop and
    free()'s ledger walk."""

    def __init__(self, page_id: int, num_blocks: int):
        self.page_id = page_id
        self._capacity = num_blocks
        self._free = [page_id * num_blocks + i for i in range(num_blocks)]

    def init(self, block_mem_size: int) -> None:
        pass

    def num_free_blocks(self) -> int:
        return len(self._free)

    def alloc(self, need: int) -> List[int]:
        taken, self._free = self._free[:need], self._free[need:]
        return taken

    def full(self) -> bool:
        return not self._free

    def free_batch(self, idxs: List[int]) -> None:
        self._free.extend(idxs)

    def empty(self) -> bool:
        return len(self._free) == self._capacity


class MapThroughPageAllocator(FakePageAllocator):
    """alloc_page() with the C++ contract (csrc/page_allocator.cpp): run the
    registered map broadcast callback and, when it raises, put the page back
    and rethrow as the RuntimeError that ``_alloc()`` classifies. Since #418
    the native side passes ``StateConsistencyError`` through typed
    (csrc/ftensor.cpp keeps the failed page and rethrows), so the fake
    does the same."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.next_page_id = 0

    def alloc_page(self) -> FakePage:
        page_id, self.next_page_id = self.next_page_id, self.next_page_id + 1
        try:
            assert self.map_callback is not None
            self.map_callback(2, [page_id], 0, 0)
        except StateConsistencyError:
            raise
        except Exception as e:
            self.next_page_id = page_id  # the page goes back on the free list
            raise RuntimeError(f"Failed to map page {page_id}: {e}")
        return FakePage(page_id, num_blocks=2)


class FailClosedPageAllocator(MapThroughPageAllocator):
    """The C++ fail-closed contract around unmap (csrc/page_allocator.cpp):
    ``unmap_pages()`` converts any callback failure into ``fail_pool()``
    plus a raised ``StateConsistencyError``, and every later native entry
    re-raises the recorded verdict (``throw_if_failed``), which is also
    what ``get_transaction_state()`` reports. This is the shape the #478
    review reproduced on real VMM: native FAILED while the Python phase
    stayed DEGRADED."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.transaction_failed = False
        self.transaction_error = ""

    def fail_pool(self, reason: str) -> None:
        self.transaction_failed = True
        self.transaction_error = reason

    def _throw_if_failed(self) -> None:
        if self.transaction_failed:
            raise StateConsistencyError(self.transaction_error)

    def get_transaction_state(self) -> Dict[str, Any]:
        return {
            "state": "FAILED" if self.transaction_failed else "HEALTHY",
            "quarantined_page_ids": [],
            "quarantined_pages": 0,
            "retained_bytes_upper_bound": 0,
            "last_error": self.transaction_error,
        }

    def group_indices_by_page(self, indices: List[int],
                              block_mem_size: int) -> Dict[int, List[int]]:
        # FakePage hands out block ids page_id * 2 + i (num_blocks=2).
        result: Dict[int, List[int]] = {}
        for idx in indices:
            result.setdefault(idx // 2, []).append(idx)
        return result

    def alloc_page(self) -> FakePage:
        self._throw_if_failed()
        return super().alloc_page()

    def get_num_free_pages(self) -> int:
        self._throw_if_failed()
        return super().get_num_free_pages()

    def free_pages(self, page_ids: List[int]) -> None:
        self._throw_if_failed()
        super().free_pages(page_ids)
        try:
            assert self.unmap_callback is not None
            self.unmap_callback(2, page_ids)
        except Exception as e:
            reason = f"KV unmap could not complete: {e}"
            self.fail_pool(reason)
            raise StateConsistencyError(reason)

    def trim(self) -> None:
        self._throw_if_failed()
        super().trim()

    def resize(self, new_mem_size: int) -> bool:
        self._throw_if_failed()
        return True


class UntypedVerdictPageAllocator(FailClosedPageAllocator):
    """The fatal verdict with an untyped exception on top: the boundary
    must consult the transaction state rather than the exception type
    alone (a confirmed-aborted unmap prepare surfaces as a plain
    RuntimeError in tp_ipc_util, and not every raiser on the free path
    is the typed converter)."""

    def free_pages(self, page_ids: List[int]) -> None:
        self.fail_pool("KV unmap prepare failed: pp0/rank1: aborted")
        raise RuntimeError(self.transaction_error)


class UntypedAllocFailurePageAllocator(FailClosedPageAllocator):
    """A plain RuntimeError out of alloc_page() while the transaction
    state records FAILED (a failure racing in from the prealloc thread):
    the recoverable-miss rollback must not swallow it."""

    def alloc_page(self) -> FakePage:
        self.fail_pool("KV map failed in the prealloc worker")
        raise RuntimeError("Failed to map page 0: worker lost")


class TransientTrimErrorPageAllocator(FailClosedPageAllocator):
    """An untyped native error with a HEALTHY transaction state: nothing
    fatal was recorded, so the boundary must not fail the pool."""

    def trim(self) -> None:
        raise RuntimeError("transient trim error, pool still healthy")


def _make_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    broadcast_map: Optional[Callable[..., None]] = None,
    broadcast_unmap: Optional[Callable[..., None]] = None,
    allocator: type = FakePageAllocator,
) -> kcm.KVCacheManager:
    """Run the real __init__ (and its _post_init thread) against fakes.

    world_size=2 registers the broadcast callbacks and routes the KV-tensor
    check through ``broadcast_kv_tensors_created``, which is patched here.
    The broadcast functions are patched on ``tp_ipc_util`` before
    construction because __init__ binds them by local import.
    """
    monkeypatch.setattr(kcm, "PageAllocator", allocator)
    monkeypatch.setattr(kcm, "InternalPage", FakeInternalPage)
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created",
                        lambda *args, **kwargs: True)
    monkeypatch.setattr(kcm, "kv_tensors_created", lambda group_id=0: True)
    if broadcast_map is not None:
        monkeypatch.setattr(tp_ipc_util, "broadcast_map_to_kv_tensors", broadcast_map)
    if broadcast_unmap is not None:
        monkeypatch.setattr(tp_ipc_util, "broadcast_unmap_from_kv_tensors", broadcast_unmap)
    return kcm.KVCacheManager(
        num_blocks=4,
        block_size=1,
        cell_size=16,
        num_layers=1,
        world_size=2,
        pool_name="unified",
    )


def _bare_manager() -> kcm.KVCacheManager:
    """A manager without __init__: only what _post_init/wait_ready read."""
    manager = object.__new__(kcm.KVCacheManager)
    manager.world_size = 2
    manager.pp_rank = 0
    manager.group_id = 0
    manager.reserve_null_block = False
    manager.null_block = None
    manager.page_allocator = FakePageAllocator()
    manager._lock = NoOpLock()
    manager._post_init_done = threading.Event()
    manager._shutdown_lock = threading.Lock()
    manager._shutdown_requested = threading.Event()
    manager._lifecycle = LifecycleState("bare")
    return manager


def _run_post_init(manager: kcm.KVCacheManager) -> threading.Thread:
    """Mirror __init__'s daemon thread. The error is swallowed here exactly
    as the thread machinery swallows it in production, minus the excepthook
    noise pytest would otherwise report."""

    def target() -> None:
        try:
            manager._post_init()
        except Exception:
            pass

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def _raise_broadcast(message: str) -> Callable[..., None]:
    def broadcast(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(message)

    return broadcast


@contextlib.contextmanager
def _silent_worker() -> Iterator[str]:
    """A unix socket standing in for a TP worker that accepts and never
    answers: alive but stuck, the KVCACHED_IPC_TIMEOUT case. The socket lives
    directly under /tmp because pytest's tmp_path can exceed the AF_UNIX path
    limit on macOS."""
    sock_dir = tempfile.mkdtemp(prefix="kvl-", dir="/tmp")
    sock_path = os.path.join(sock_dir, "w0.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(4)
    server.settimeout(0.1)
    stop = threading.Event()
    held: List[socket.socket] = []

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            held.append(conn)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield sock_path
    finally:
        stop.set()
        thread.join(timeout=2)
        for conn in held:
            conn.close()
        server.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# Post-init and the wait_ready() gate (rule 2)
# --------------------------------------------------------------------------


def test_post_init_success_reaches_ready(monkeypatch):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)
    assert manager.lifecycle_phase is LifecyclePhase.READY
    assert manager.lifecycle_error is None
    # Settled implies the legacy soft gate is already open.
    assert manager._post_init_done.is_set()
    assert "start_prealloc_thread" in manager.page_allocator.calls
    assert manager.page_allocator.map_callback is not None


@pytest.mark.parametrize("cancel_during_reservation", [False, True])
def test_cancelled_post_init_settles_readiness(monkeypatch, cancel_during_reservation):
    manager = _bare_manager()
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created",
                        lambda *args, **kwargs: True)
    if cancel_during_reservation:
        monkeypatch.setattr(manager, "_reserve_null_block",
                            manager._shutdown_requested.set)
    else:
        manager._shutdown_requested.set()

    thread = _run_post_init(manager)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert manager._post_init_done.is_set()
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    with pytest.raises(RuntimeError, match="initialization cancelled by shutdown"):
        manager.wait_ready(timeout=0)
    assert "start_prealloc_thread" not in manager.page_allocator.calls


@pytest.mark.parametrize("success", [True, False])
def test_state_pins_are_claimed_before_background_preallocation(monkeypatch, success):
    manager = _bare_manager()
    manager.permanent_block_ids = frozenset({7})
    manager._reserve_padding_together = True
    manager.reserve_null_block = True
    manager.full_pages = {}
    monkeypatch.setattr(manager, "available_size", lambda: 2)
    monkeypatch.setattr(manager.page_allocator, "trim_selected", lambda ids: len(ids), raising=False)
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created", lambda *a, **kw: True)
    claims = []

    def claim(ids, *, apply_resize, initializing_null):
        assert initializing_null and not apply_resize and "start_prealloc_thread" not in manager.page_allocator.calls
        claims.append(ids)
        return ids if len(claims) > 1 else None

    monkeypatch.setattr(manager.page_allocator, "get_transaction_state",
                        lambda: {"quarantined_page_ids": [] if success else [7]}, raising=False)

    monkeypatch.setattr(manager, "_alloc_exact_impl", claim)
    thread = _run_post_init(manager)
    thread.join(timeout=5)
    assert claims == ([[0, 7], [0, 7]] if success else [[0, 7]])
    if success:
        manager.wait_ready(timeout=0)
        assert "start_prealloc_thread" in manager.page_allocator.calls
    else:
        with pytest.raises(kcm.MapQuarantinedError, match="Required null page"):
            manager.wait_ready(timeout=0)
        assert "start_prealloc_thread" not in manager.page_allocator.calls


@pytest.mark.parametrize("quarantined", [True, False])
def test_companion_null_page_retries_only_recoverable_misses(monkeypatch, quarantined):
    manager = _bare_manager()
    manager.permanent_block_ids = frozenset({7})
    manager.reserve_null_block = True
    manager.full_pages = {}
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created", lambda *a, **kw: True)
    monkeypatch.setattr(manager, "available_size", lambda: 1)
    attempts = []

    def alloc(size, *, _skip_wait):
        attempts.append(size)
        return None if len(attempts) == 1 else [0]

    monkeypatch.setattr(manager, "_alloc", alloc)
    monkeypatch.setattr(manager, "_alloc_exact_impl", lambda ids, *, apply_resize: ids)
    monkeypatch.setattr(manager.page_allocator, "get_transaction_state",
                        lambda: {"quarantined_page_ids": [0] if quarantined else []}, raising=False)
    thread = _run_post_init(manager)
    thread.join(timeout=5)
    if quarantined:
        with pytest.raises(kcm.MapQuarantinedError, match="Required null page"):
            manager.wait_ready(timeout=0)
        assert attempts == [1]
    else:
        manager.wait_ready(timeout=0)
        assert attempts == [1, 1]


def test_companion_pin_shortfall_fails_readiness(monkeypatch):
    manager = _bare_manager()
    manager.permanent_block_ids = frozenset({7})
    manager.reserve_null_block = True
    manager.full_pages = {}
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created", lambda *a, **kw: True)
    monkeypatch.setattr(manager, "available_size", lambda: 1)
    monkeypatch.setattr(manager, "_alloc", lambda *a, **kw: [0])
    claims = []

    def claim(ids, *, apply_resize):
        claims.append(ids)
        return None

    monkeypatch.setattr(manager, "_alloc_exact_impl", claim)
    thread = _run_post_init(manager)
    try:
        with pytest.raises(RuntimeError, match="Cannot back permanent state pages"):
            manager.wait_ready(timeout=5)
        assert claims == [[7]]
        assert "start_prealloc_thread" not in manager.page_allocator.calls
    finally:
        manager._shutdown_requested.set()
        thread.join(timeout=5)


def test_post_init_failure_is_re_raised_by_wait_ready(monkeypatch):
    monkeypatch.setattr(kcm, "KV_TENSOR_WAIT_TIMEOUT", 0.02)
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created",
                        lambda *args, **kwargs: False)
    manager = _bare_manager()
    thread = _run_post_init(manager)

    with pytest.raises(TimeoutError, match="KV tensors not created") as excinfo:
        manager.wait_ready(timeout=5)
    thread.join(timeout=5)

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    # The very object raised in the background thread, traceback included.
    assert manager.lifecycle_error is not None and excinfo.value is manager.lifecycle_error
    frames = [frame.name for frame in traceback.extract_tb(excinfo.value.__traceback__)]
    assert "_post_init" in frames
    # Record-only: the soft gate still opens for the existing entry points.
    assert manager._post_init_done.is_set()
    manager._wait_post_init()
    # And the gate keeps raising for every later caller.
    with pytest.raises(TimeoutError, match="KV tensors not created"):
        manager.wait_ready()
    assert "start_prealloc_thread" not in manager.page_allocator.calls


def test_post_init_ipc_error_is_re_raised_by_wait_ready(monkeypatch):
    """Issue #471's shape: the worker IPC check itself raises.

    Since #373 the wait loop retries a raising check instead of dying on
    the first raise, so the failure surfaces as the wait TimeoutError
    naming the last IPC error, and that is what FAILED records.
    """

    def unreachable(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError(
            "Worker pp0/rank0 failed to check KV tensors created: [Errno 2] "
            "No such file or directory")

    monkeypatch.setattr(kcm, "KV_TENSOR_WAIT_TIMEOUT", 0.02)
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created", unreachable)
    manager = _bare_manager()
    thread = _run_post_init(manager)

    with pytest.raises(TimeoutError,
                       match="failed to check KV tensors created") as excinfo:
        manager.wait_ready(timeout=5)
    thread.join(timeout=5)
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert excinfo.value is manager.lifecycle_error
    assert manager._post_init_done.is_set()


def test_repeated_wait_ready_on_a_failed_pool_keeps_the_traceback_flat(monkeypatch):
    """A poller that keeps gating on a failed pool re-raises the same stored
    exception every time, and every raise used to append the caller's frames
    to its traceback (1 -> 201 frames over 100 reads), retaining those
    frames' locals for as long as FAILED holds the error. The re-raise now
    rewinds to the traceback recorded at failure time first."""
    monkeypatch.setattr(kcm, "KV_TENSOR_WAIT_TIMEOUT", 0.02)
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created",
                        lambda *args, **kwargs: False)
    manager = _bare_manager()
    thread = _run_post_init(manager)
    with pytest.raises(TimeoutError, match="KV tensors not created"):
        manager.wait_ready(timeout=5)
    thread.join(timeout=5)
    assert not thread.is_alive()

    def stored_frames() -> int:
        error = manager.lifecycle_error
        assert error is not None
        return len(traceback.extract_tb(error.__traceback__))

    # The first raise above can interleave with the init thread still
    # propagating the same exception object, so the traceback it leaves
    # behind is not deterministic (observed as 4 == 2 on Python 3.10).
    # The baseline comes from a raise performed after the thread has
    # finished, with the same shape as the loop below.
    with pytest.raises(TimeoutError) as excinfo:
        manager.wait_ready()
    assert excinfo.value is manager.lifecycle_error
    baseline = stored_frames()
    for _ in range(100):
        with pytest.raises(TimeoutError) as excinfo:
            manager.wait_ready()
        assert excinfo.value is manager.lifecycle_error
    assert stored_frames() == baseline
    # The rewound traceback still names the original failure site.
    error = manager.lifecycle_error
    assert error is not None
    names = [
        frame.name for frame in traceback.extract_tb(error.__traceback__)
    ]
    assert "_post_init" in names


def test_wait_ready_times_out_while_initializing():
    manager = _bare_manager()
    with pytest.raises(TimeoutError, match="still initializing"):
        manager.wait_ready(timeout=0.02)
    assert manager.lifecycle_phase is LifecyclePhase.INITIALIZING


def test_wait_ready_does_not_take_the_manager_lock():
    """The init thread holds the manager lock while reserving the null block,
    so a gate that took it would deadlock a caller in async-sched mode."""
    manager = _bare_manager()
    lock = threading.RLock()
    manager._lock = lock
    manager._lifecycle.mark_ready()
    passed = threading.Event()

    def gate() -> None:
        manager.wait_ready(timeout=2)
        passed.set()

    with lock:
        threading.Thread(target=gate, daemon=True).start()
        assert passed.wait(timeout=2)


# --------------------------------------------------------------------------
# Broadcast failures through the registered callbacks (rule 1)
# --------------------------------------------------------------------------


def test_map_broadcast_failure_does_not_change_lifecycle(monkeypatch):
    """A failed map broadcast records nothing in phase 1: at this layer it
    is indistinguishable from the expected recoverable capacity miss (#453),
    so classification waits for #373's per-rank results (phase 2). The error
    still reaches the C++ caller unchanged."""
    manager = _make_manager(
        monkeypatch,
        broadcast_map=_raise_broadcast("Worker 1 failed to map: did not answer"))
    manager.wait_ready(timeout=5)
    callback = manager.page_allocator.map_callback
    assert callback is not None

    with pytest.raises(RuntimeError, match="did not answer"):
        callback(2, [0], 0, 0)

    assert manager.lifecycle_phase is LifecyclePhase.READY
    assert manager.lifecycle_error is None
    manager.wait_ready()  # no sticky state


def test_capacity_miss_through_alloc_stays_ready_and_recovers(monkeypatch):
    """The #453 contract through the real _alloc() path: a colocated
    instance consuming the remaining physical pool surfaces as a worker map
    failure inside alloc_page(). _alloc() rolls back and reports a
    scheduling miss (None), the phase stays READY, and the next attempt can
    allocate once pressure clears."""
    pressure = {"on": True}

    def broadcast_map(*args: Any, **kwargs: Any) -> None:
        if pressure["on"]:
            raise RuntimeError(
                "Worker 0 failed to map: {'status': 'error', "
                "'message': 'CUDA error: out of memory'}")

    manager = _make_manager(monkeypatch, broadcast_map=broadcast_map,
                            allocator=MapThroughPageAllocator)
    manager.wait_ready(timeout=5)

    assert manager.alloc(1) is None  # rolled back, reported as a miss
    assert manager.lifecycle_phase is LifecyclePhase.READY
    assert manager.lifecycle_error is None

    pressure["on"] = False  # the colocated instance released capacity
    blocks = manager.alloc(1)
    assert blocks is not None and len(blocks) == 1
    assert manager.lifecycle_phase is LifecyclePhase.READY


def test_unmap_broadcast_failure_degrades(monkeypatch):
    manager = _make_manager(
        monkeypatch,
        broadcast_unmap=_raise_broadcast("Worker 1 failed to unmap: boom"))
    manager.wait_ready(timeout=5)
    callback = manager.page_allocator.unmap_callback
    assert callback is not None
    with pytest.raises(RuntimeError, match="boom") as excinfo:
        callback(2, [0])
    assert manager.lifecycle_phase is LifecyclePhase.DEGRADED
    assert manager.lifecycle_error is excinfo.value
    manager.wait_ready()  # still serving


def test_unmap_state_consistency_error_fails_the_pool(monkeypatch):
    """#418's transactions give the unmap broadcast one typed outcome
    stronger than unknown: StateConsistencyError means containment could
    not be established and the affected engine must stop, so the pool
    records FAILED rather than the still-serving DEGRADED."""
    error = StateConsistencyError(
        "state_consistency_unknown: KV unmap commit could not be confirmed")

    def broadcast_unmap(*args: Any, **kwargs: Any) -> None:
        raise error

    manager = _make_manager(monkeypatch, broadcast_unmap=broadcast_unmap)
    manager.wait_ready(timeout=5)
    callback = manager.page_allocator.unmap_callback
    assert callback is not None
    with pytest.raises(StateConsistencyError) as excinfo:
        callback(2, [0])
    assert excinfo.value is error
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is error
    with pytest.raises(StateConsistencyError):
        manager.wait_ready()


def test_alloc_state_consistency_error_fails_the_pool(monkeypatch):
    """Unlike the recoverable capacity miss above, StateConsistencyError
    out of alloc_page() is #418's definitive unsafe verdict. _alloc() must
    not roll it back into a scheduling miss: the pool records FAILED and
    the error stays fail-loud to the engine."""

    def broadcast_map(*args: Any, **kwargs: Any) -> None:
        raise StateConsistencyError(
            "state_consistency_unknown for workers with lost responses: "
            "pp0/rank1")

    manager = _make_manager(monkeypatch, broadcast_map=broadcast_map,
                            allocator=MapThroughPageAllocator)
    manager.wait_ready(timeout=5)

    with pytest.raises(StateConsistencyError) as excinfo:
        manager.alloc(1)
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is excinfo.value
    with pytest.raises(StateConsistencyError):
        manager.wait_ready()


def _wait_collected(ref):
    # The post-init thread may still be returning after it opened the gate.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        gc.collect()
        if ref() is None:
            return
        time.sleep(0.01)
    assert ref() is None


def test_retained_unmap_callback_does_not_own_failed_manager(monkeypatch):
    def invoke(manager):
        # Keep the manager in a frame reached by the saved error traceback.
        manager.page_allocator.unmap_callback(2, [0])

    def make_failed_manager():
        manager = _make_manager(
            monkeypatch, broadcast_unmap=_raise_broadcast("unmap lifetime fault"))
        manager.wait_ready(timeout=5)
        try:
            invoke(manager)
        except RuntimeError:
            pass
        assert manager.lifecycle_phase is LifecyclePhase.DEGRADED
        error = manager.lifecycle_error
        assert error is not None and error.__traceback__ is not None
        return (weakref.ref(manager), weakref.ref(manager._lifecycle),
                manager.page_allocator)

    manager_ref, lifecycle_ref, allocator = make_failed_manager()
    # An external callback owner models the strong reference hidden in the
    # native allocator. It must not root the lifecycle/error/manager cycle.
    _wait_collected(manager_ref)
    assert lifecycle_ref() is None
    assert allocator.unmap_callback is not None


def test_unmap_callback_still_propagates_after_lifecycle_is_gone(monkeypatch):
    calls = []

    def broadcast(*args, offset_stride):
        assert offset_stride > 0
        calls.append(args)
        if len(calls) > 1:
            raise RuntimeError("unmap after lifecycle collection")

    manager = _make_manager(monkeypatch, broadcast_unmap=broadcast)
    manager.wait_ready(timeout=5)
    callback = manager.page_allocator.unmap_callback
    manager_ref = weakref.ref(manager)
    del manager
    _wait_collected(manager_ref)

    callback(2, [0])
    with pytest.raises(RuntimeError, match="unmap after lifecycle collection"):
        callback(2, [0])
    assert calls == [(2, [0], 0, 0), (2, [0], 0, 0)]


def test_ipc_timeout_fails_unmap_but_not_map(monkeypatch):
    """The canonical rule-1 trigger, end to end: a worker that is alive but
    not answering (KVCACHED_IPC_TIMEOUT) through the real broadcast path.
    Since #418 that path is transactional, and an unmap whose outcome the
    prepare/abort/commit exchange cannot confirm surfaces as
    StateConsistencyError, the definitive stop-the-engine verdict, so the
    pool records FAILED. The unknown-outcome DEGRADED classification still
    covers untyped unmap failures (test_unmap_broadcast_failure_degrades).
    On map, the callback deliberately records nothing (indistinguishable
    from the #453 capacity miss at this layer); the typed verdict is
    classified where it is caught, in _alloc()
    (test_alloc_state_consistency_error_fails_the_pool)."""
    monkeypatch.setattr(tp_ipc_util, "IPC_TIMEOUT_S", 0.5)
    with _silent_worker() as sock_path:
        monkeypatch.setattr(tp_ipc_util, "get_worker_socket_path",
                            lambda rank, pp_rank=0: sock_path)
        manager = _make_manager(monkeypatch)
        manager.wait_ready(timeout=5)
        map_callback = manager.page_allocator.map_callback
        unmap_callback = manager.page_allocator.unmap_callback
        assert map_callback is not None and unmap_callback is not None

        with pytest.raises(RuntimeError, match="did not answer"):
            map_callback(1, [0], 0, 0)
        assert manager.lifecycle_phase is LifecyclePhase.READY

        with pytest.raises(StateConsistencyError,
                           match="did not answer") as excinfo:
            unmap_callback(1, [0])

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is excinfo.value
    with pytest.raises(StateConsistencyError):
        manager.wait_ready()


# --------------------------------------------------------------------------
# The manager/native boundary records the propagated fatal verdict (#478)
# --------------------------------------------------------------------------


def _assert_phase_matches_native(manager: kcm.KVCacheManager) -> None:
    """The poll surface and the native transaction verdict must agree on
    FAILED (the #478 review's agreement regression)."""
    native_failed = (
        manager.page_allocator.get_transaction_state()["state"] == "FAILED")
    assert (manager.lifecycle_phase is LifecyclePhase.FAILED) == native_failed


def test_dense_capacity_retains_deferred_ids_until_release(monkeypatch):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)
    manager.avail_pages = dict.fromkeys([3, 7, 8], object())
    manager._retired_pages = [(1, [3, 7])]
    manager._priority_retired_ids = {7}
    manager.reserved_blocks = [11]
    monkeypatch.setattr(manager.page_allocator, "get_num_free_pages", lambda: 4)
    monkeypatch.setattr(manager, "_get_cached_avail_physical_pages", lambda: 0)
    monkeypatch.setattr(manager.page_allocator, "get_num_reserved_pages", lambda: 0)
    fresh, retained, total = manager.dense_page_availability()
    assert (fresh, retained, total) == (0, {3, 8, 11}, 3)
    manager._claim_priority_retired_pages([3])
    assert manager.dense_page_availability()[1] is retained
    assert manager.dense_demand_pages(1) == 1
    monkeypatch.setattr(manager.page_allocator, "get_num_reserved_pages", lambda: 1)
    assert manager.dense_demand_pages(1) == 0
    monkeypatch.setattr(manager.page_allocator, "get_num_free_pages", _raise_broadcast("capacity failed"))
    monkeypatch.setattr(manager.page_allocator, "get_transaction_state", lambda: {"state": "FAILED"}, raising=False)
    with pytest.raises(RuntimeError, match="capacity failed"):
        manager.dense_page_availability()
    assert manager.lifecycle_phase is LifecyclePhase.FAILED


@pytest.mark.parametrize("defer_release", [False, True])
def test_untyped_unmap_failure_through_free_fails_the_pool(monkeypatch, defer_release):
    """The #478 review's real-VMM repro: an untyped unmap callback failure
    was recorded DEGRADED by the callback, then the native side converted
    it to fail_pool() plus StateConsistencyError after the callback
    returned, so native read FAILED while wait_ready() still passed and the
    next alloc raised without ever leaving DEGRADED. The manager now
    records the verdict where it propagates."""
    manager = _make_manager(
        monkeypatch,
        broadcast_map=lambda *args, **kwargs: None,
        broadcast_unmap=_raise_broadcast("injected native unmap failure"),
        allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    _assert_phase_matches_native(manager)  # the healthy control agrees too

    blocks = manager.alloc(1)
    assert blocks is not None and len(blocks) == 1
    manager.defer_physical_release = defer_release
    if defer_release:
        manager.free(blocks)
        assert manager.lifecycle_phase is LifecyclePhase.READY
    with pytest.raises(StateConsistencyError,
                       match="injected native unmap failure") as excinfo:
        if defer_release:
            manager.release_retired_pages_through(manager.capture_physical_release_marker())
        else:
            manager.free(blocks)

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is excinfo.value
    _assert_phase_matches_native(manager)
    with pytest.raises(StateConsistencyError):
        manager.wait_ready()
    # The next alloc raises from the capacity check and stays FAILED.
    with pytest.raises(StateConsistencyError):
        manager.alloc(1)
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    _assert_phase_matches_native(manager)


def test_capacity_check_records_a_background_native_failure(monkeypatch):
    """The prealloc thread can fail the pool with no Python frame observing
    it; the first capacity check re-raises the recorded verdict, before
    _alloc()'s own alloc_page() classification, and readiness must follow."""
    manager = _make_manager(monkeypatch, allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    manager.page_allocator.fail_pool("KV map failed in the prealloc worker")

    with pytest.raises(StateConsistencyError) as excinfo:
        manager.alloc(1)

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is excinfo.value
    _assert_phase_matches_native(manager)
    with pytest.raises(StateConsistencyError):
        manager.wait_ready()


def test_trim_records_the_native_verdict(monkeypatch):
    manager = _make_manager(monkeypatch, allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    manager.page_allocator.fail_pool("KV unmap could not complete: rank lost")

    with pytest.raises(StateConsistencyError):
        manager.trim()

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    _assert_phase_matches_native(manager)


def test_resize_records_the_native_verdict(monkeypatch):
    manager = _make_manager(monkeypatch, allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    manager.page_allocator.fail_pool("KV unmap could not complete: rank lost")

    with pytest.raises(StateConsistencyError):
        manager.resize(0)

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    _assert_phase_matches_native(manager)


@pytest.mark.parametrize("defer_release", [False, True])
def test_untyped_error_with_a_failed_native_verdict_records_failed(monkeypatch, defer_release):
    """Do not rely on the exception type alone: a plain RuntimeError whose
    native transaction state says FAILED is the fatal verdict too."""
    manager = _make_manager(
        monkeypatch,
        broadcast_map=lambda *args, **kwargs: None,
        allocator=UntypedVerdictPageAllocator)
    manager.wait_ready(timeout=5)
    blocks = manager.alloc(1)
    assert blocks is not None
    manager.defer_physical_release = defer_release
    if defer_release:
        manager.free(blocks)

    with pytest.raises(RuntimeError, match="prepare failed") as excinfo:
        if defer_release:
            manager.release_retired_pages_through(manager.capture_physical_release_marker())
        else:
            manager.free(blocks)

    assert type(excinfo.value) is RuntimeError  # untyped, not the subclass
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is excinfo.value
    _assert_phase_matches_native(manager)


def test_alloc_untyped_failure_with_a_failed_verdict_stays_loud(monkeypatch):
    """The #453 rollback-to-a-scheduling-miss only holds while the native
    pool is healthy; with the verdict FAILED the untyped alloc_page()
    error must propagate and the phase must follow."""
    manager = _make_manager(monkeypatch,
                            allocator=UntypedAllocFailurePageAllocator)
    manager.wait_ready(timeout=5)

    with pytest.raises(RuntimeError, match="worker lost"):
        manager.alloc(1)

    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    _assert_phase_matches_native(manager)


def test_untyped_error_with_a_healthy_native_verdict_records_nothing(monkeypatch):
    """The type-alone rule cuts both ways: an untyped error whose native
    verdict is still HEALTHY is not fatal, so the pool keeps serving."""
    manager = _make_manager(monkeypatch,
                            allocator=TransientTrimErrorPageAllocator)
    manager.wait_ready(timeout=5)

    with pytest.raises(RuntimeError, match="still healthy"):
        manager.trim()

    assert manager.lifecycle_phase is LifecyclePhase.READY
    assert manager.lifecycle_error is None
    manager.wait_ready()  # nothing sticky


# --------------------------------------------------------------------------
# clear() window
# --------------------------------------------------------------------------


@pytest.mark.parametrize("async_sched", [False, True])
def test_clear_waits_for_initial_readiness_publication(monkeypatch, async_sched):
    manager = _bare_manager()
    manager._lock = threading.RLock() if async_sched else NoOpLock()
    monkeypatch.setattr(kcm, "broadcast_kv_tensors_created", lambda *a, **kw: True)
    publishing = threading.Event()
    publish = threading.Event()
    clear_boundary = threading.Event()
    inside_clear = threading.Event()
    finish_clear = threading.Event()
    errors = []
    mark_ready = manager._lifecycle.mark_ready
    begin_reinit = manager._lifecycle.begin_reinit
    wait_settled = manager._lifecycle.wait_settled

    def delayed_initial_ready():
        if not publishing.is_set():
            publishing.set()
            assert publish.wait(5)
        mark_ready()

    def observed_begin_reinit():
        begin_reinit()
        clear_boundary.set()

    def observed_wait_settled(timeout=None):
        clear_boundary.set()
        return wait_settled(timeout)

    def hold_clear():
        inside_clear.set()
        assert finish_clear.wait(5)

    def clear():
        try:
            manager.clear()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(manager._lifecycle, "mark_ready", delayed_initial_ready)
    monkeypatch.setattr(manager._lifecycle, "begin_reinit", observed_begin_reinit)
    monkeypatch.setattr(manager._lifecycle, "wait_settled", observed_wait_settled)
    monkeypatch.setattr(manager, "_clear_locked", hold_clear)
    initializer = _run_post_init(manager)
    clearer = threading.Thread(target=clear, daemon=True)
    try:
        assert publishing.wait(5)
        assert manager._post_init_done.is_set()
        clearer.start()
        assert clear_boundary.wait(5)
        publish.set()
        initializer.join(5)
        assert not initializer.is_alive()
        assert inside_clear.wait(5)
        assert manager.lifecycle_phase is LifecyclePhase.INITIALIZING
        with pytest.raises(TimeoutError):
            manager.wait_ready(timeout=0.01)
    finally:
        publish.set()
        finish_clear.set()
        initializer.join(5)
        if clearer.ident is not None:
            clearer.join(5)
    assert not errors
    assert not clearer.is_alive()
    manager.wait_ready(timeout=1)
    assert manager.lifecycle_phase is LifecyclePhase.READY


def test_clear_reenters_initializing_and_returns_to_ready(monkeypatch):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)
    seen: List[LifecyclePhase] = []
    manager.page_allocator.on_call["reset_free_page_order"] = (
        lambda: seen.append(manager.lifecycle_phase))

    manager.clear()

    assert seen == [LifecyclePhase.INITIALIZING]
    assert manager.lifecycle_phase is LifecyclePhase.READY
    assert manager.page_allocator.calls[-1] == "start_prealloc_thread"


def test_clear_failure_moves_to_failed(monkeypatch):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)

    def explode() -> None:
        raise RuntimeError("prealloc thread did not start")

    manager.page_allocator.on_call["start_prealloc_thread"] = explode
    with pytest.raises(RuntimeError, match="prealloc thread did not start"):
        manager.clear()
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    with pytest.raises(RuntimeError, match="prealloc thread did not start"):
        manager.wait_ready()


@pytest.mark.parametrize("async_sched", [False, True])
@pytest.mark.parametrize("degraded", [False, True])
def test_cancelled_clear_fails_readiness_without_restarting_prealloc(
    monkeypatch, async_sched, degraded,
):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)
    manager._lock = threading.RLock() if async_sched else NoOpLock()
    if degraded:
        manager._lifecycle.mark_degraded("earlier broadcast failure")
    manager.reserve_null_block = True
    manager.null_block = [0]
    waiting_for_capacity = threading.Event()
    errors: List[Exception] = []
    starts_before = manager.page_allocator.calls.count("start_prealloc_thread")

    def no_capacity():
        waiting_for_capacity.set()
        return 0

    def clear():
        try:
            manager.clear()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(manager, "available_size", no_capacity)
    clearer = threading.Thread(target=clear, daemon=True)
    clearer.start()
    try:
        assert waiting_for_capacity.wait(5)
        assert manager.lifecycle_phase is LifecyclePhase.INITIALIZING
        assert manager.shutdown()
    finally:
        manager._shutdown_requested.set()
        clearer.join(5)

    assert not clearer.is_alive()
    assert not errors  # Preserve clear()'s record-only cancellation behavior.
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.null_block is None
    assert manager.page_allocator.calls.count("start_prealloc_thread") == starts_before
    with pytest.raises(RuntimeError, match=r"clear\(\) cancelled by shutdown"):
        manager.wait_ready(timeout=0)


def test_clear_keeps_a_degraded_pool_degraded(monkeypatch):
    """clear() on a DEGRADED pool re-enters INITIALIZING for the teardown
    window (wait_ready() must hold: the prealloc thread is stopped and
    mappings are being released), then settles back to DEGRADED with the
    original cause, not READY."""
    manager = _make_manager(
        monkeypatch, broadcast_unmap=_raise_broadcast("Worker 1 failed to unmap"))
    manager.wait_ready(timeout=5)
    callback = manager.page_allocator.unmap_callback
    assert callback is not None
    with pytest.raises(RuntimeError):
        callback(2, [0])
    assert manager.lifecycle_phase is LifecyclePhase.DEGRADED
    cause = manager.lifecycle_error
    assert cause is not None

    inside_clear = threading.Event()
    release = threading.Event()

    def hold() -> None:
        inside_clear.set()
        assert release.wait(timeout=5)

    manager.page_allocator.on_call["reset_free_page_order"] = hold
    settled: List[LifecyclePhase] = []

    def gated_consumer() -> None:
        manager.wait_ready(timeout=5)
        settled.append(manager.lifecycle_phase)

    clearer = threading.Thread(target=manager.clear, daemon=True)
    clearer.start()
    assert inside_clear.wait(timeout=5)

    # Blocked inside _clear_locked(): the readiness gate holds.
    assert manager.lifecycle_phase is LifecyclePhase.INITIALIZING
    with pytest.raises(TimeoutError):
        manager.wait_ready(timeout=0.05)
    waiter = threading.Thread(target=gated_consumer, daemon=True)
    waiter.start()
    waiter.join(timeout=0.2)
    assert waiter.is_alive()
    assert settled == []

    release.set()
    clearer.join(timeout=5)
    waiter.join(timeout=5)
    assert not clearer.is_alive() and not waiter.is_alive()

    # Settles back to DEGRADED, cause preserved.
    assert settled == [LifecyclePhase.DEGRADED]
    assert manager.lifecycle_phase is LifecyclePhase.DEGRADED
    assert manager.lifecycle_error is cause
    assert manager.page_allocator.calls[-1] == "start_prealloc_thread"


# --------------------------------------------------------------------------
# LifecycleState on its own
# --------------------------------------------------------------------------


def test_degraded_is_sticky_and_failed_wins():
    state = LifecycleState("t")
    first, second, fatal = RuntimeError("a"), RuntimeError("b"), RuntimeError("c")
    state.mark_ready()
    assert state.phase is LifecyclePhase.READY

    state.mark_degraded("first", first)
    state.mark_degraded("second", second)
    assert state.phase is LifecyclePhase.DEGRADED
    assert state.error is first
    assert state.reason == "first"

    state.mark_ready()
    assert state.phase is LifecyclePhase.DEGRADED

    state.mark_failed("fatal", fatal)
    state.mark_failed("later")
    state.mark_degraded("ignored")
    state.mark_ready()
    assert state.phase is LifecyclePhase.FAILED
    assert state.error is fatal
    with pytest.raises(RuntimeError, match="^c$"):
        state.raise_if_failed()


def test_failed_without_an_error_object_still_raises():
    state = LifecycleState("t")
    state.mark_failed("no exception recorded")
    with pytest.raises(RuntimeError, match="no exception recorded"):
        state.raise_if_failed()


def test_repeated_raise_if_failed_does_not_grow_the_stored_traceback():
    state = LifecycleState("t")
    try:
        raise RuntimeError("boom during init")
    except RuntimeError as exc:
        state.mark_failed("init failed", exc)

    def stored_frames() -> int:
        error = state.error
        assert error is not None
        return len(traceback.extract_tb(error.__traceback__))

    recorded = stored_frames()
    with pytest.raises(RuntimeError, match="boom during init"):
        state.raise_if_failed()
    after_first = stored_frames()
    # One read appends only its own raise and call frames on top of the
    # recorded failure frame; without the rewind, 100 reads grew this
    # to recorded + 200.
    assert after_first == recorded + 2
    for _ in range(100):
        with pytest.raises(RuntimeError, match="boom during init") as excinfo:
            state.raise_if_failed()
        assert excinfo.value is state.error
    assert stored_frames() == after_first


def test_record_broadcast_failure_degrades_with_the_cause():
    state = LifecycleState("t")
    state.mark_ready()
    error = RuntimeError("Worker 1 failed to unmap: did not answer")
    state.record_broadcast_failure("unmap", error)
    assert state.phase is LifecyclePhase.DEGRADED
    assert state.error is error
    assert state.reason.startswith("unmap broadcast failed")


def test_record_broadcast_failure_fails_on_state_consistency():
    state = LifecycleState("t")
    state.mark_ready()
    error = StateConsistencyError("KV unmap commit could not be confirmed")
    state.record_broadcast_failure("unmap", error)
    assert state.phase is LifecyclePhase.FAILED
    assert state.error is error
    assert state.reason.startswith("unmap transaction unsafe")
    with pytest.raises(StateConsistencyError):
        state.raise_if_failed()


def test_degradation_during_initializing_lands_when_init_completes():
    """E.g. an unmap racing into the clear() window from another thread."""
    state = LifecycleState("t")
    error = RuntimeError("Worker 0 failed to unmap: did not answer")
    state.record_broadcast_failure("unmap", error)
    assert state.phase is LifecyclePhase.INITIALIZING
    assert not state.wait_settled(timeout=0.01)

    state.mark_ready()

    assert state.phase is LifecyclePhase.DEGRADED
    assert state.error is error
    assert state.wait_settled(timeout=0.01)


def test_begin_reinit_no_ops_while_initializing_or_failed():
    state = LifecycleState("t")
    state.begin_reinit()
    assert state.phase is LifecyclePhase.INITIALIZING  # unchanged
    state.mark_ready()
    state.begin_reinit()
    assert state.phase is LifecyclePhase.INITIALIZING
    state.mark_ready()
    state.mark_failed("x")
    state.begin_reinit()
    assert state.phase is LifecyclePhase.FAILED


def test_begin_reinit_carries_a_degraded_cause_through_the_window():
    state = LifecycleState("t")
    state.mark_ready()
    first = RuntimeError("Worker 1 failed to unmap")
    state.mark_degraded("unmap broadcast failed", first)

    state.begin_reinit()

    assert state.phase is LifecyclePhase.INITIALIZING
    assert not state.wait_settled(timeout=0.01)
    # A new degradation inside the window does not displace the first cause.
    state.mark_degraded("second", RuntimeError("later"))

    state.mark_ready()

    assert state.phase is LifecyclePhase.DEGRADED
    assert state.error is first
    assert state.reason == "unmap broadcast failed"
    assert state.wait_settled(timeout=0.01)


def test_wait_settled_wakes_waiters():
    state = LifecycleState("t")
    results: List[bool] = []
    waiter = threading.Thread(
        target=lambda: results.append(state.wait_settled(timeout=5)), daemon=True)
    waiter.start()
    state.mark_ready()
    waiter.join(timeout=5)
    assert results == [True]


def test_concurrent_degradations_keep_exactly_one_cause():
    state = LifecycleState("t")
    state.mark_ready()
    errors = [RuntimeError(str(i)) for i in range(16)]
    start = threading.Barrier(len(errors))

    def degrade(error: RuntimeError) -> None:
        start.wait()
        state.mark_degraded(str(error), error)

    threads = [threading.Thread(target=degrade, args=(e,)) for e in errors]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert state.phase is LifecyclePhase.DEGRADED
    assert state.error in errors
    assert state.reason == str(state.error)


def test_phase_values_are_json_strings():
    assert json.dumps({"phase": LifecyclePhase.READY}) == '{"phase": "ready"}'
    assert LifecyclePhase("degraded") is LifecyclePhase.DEGRADED


# --------------------------------------------------------------------------
# Snapshot field and capability record
# --------------------------------------------------------------------------


def test_pool_snapshot_carries_lifecycle_phase(monkeypatch):
    manager = _make_manager(monkeypatch)
    manager.wait_ready(timeout=5)

    data = manager.observability_snapshot_dict(integration="vllm")
    assert data["lifecycle_phase"] == "ready"
    json.dumps(data)
    assert "lifecycle_phase" in get_capabilities()["pool_snapshot_fields"]

    manager._lifecycle.mark_degraded("unmap broadcast failed")
    assert manager.observability_snapshot_dict()["lifecycle_phase"] == "degraded"
    manager._lifecycle.mark_failed("post-initialization failed", RuntimeError("x"))
    assert manager.observability_snapshot_dict()["lifecycle_phase"] == "failed"


def test_pool_snapshot_still_reports_a_failed_pool(monkeypatch):
    """The #478 review's snapshot repro: after an injected unmap failure the
    phase is FAILED, and the snapshot's available_size() read re-raised the
    native verdict, so the documented polling path lost the pool exactly
    when it had to report the failure. The snapshot now reports the failed
    phase with a zero availability gauge, while the allocation-path checks
    keep raising."""
    manager = _make_manager(
        monkeypatch,
        broadcast_map=lambda *args, **kwargs: None,
        broadcast_unmap=_raise_broadcast("injected native unmap failure"),
        allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    blocks = manager.alloc(1)
    assert blocks is not None
    with pytest.raises(StateConsistencyError):
        manager.free(blocks)
    assert manager.lifecycle_phase is LifecyclePhase.FAILED

    data = manager.observability_snapshot_dict(integration="vllm")

    assert data["lifecycle_phase"] == "failed"
    assert data["available_blocks"] == 0
    assert data["available_bytes"] == 0
    json.dumps(data)
    # Unweakened: the capacity check and the alloc path still raise.
    with pytest.raises(StateConsistencyError):
        manager.available_size()
    with pytest.raises(StateConsistencyError):
        manager.alloc(1)
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    _assert_phase_matches_native(manager)


def test_pool_snapshot_records_a_background_native_failure(monkeypatch):
    """A pool the native side failed with no Python frame observing it: the
    snapshot's capacity read hits the recorded verdict first, and the
    snapshot both records the discovery and reports it, instead of raising
    at the poller."""
    manager = _make_manager(monkeypatch, allocator=FailClosedPageAllocator)
    manager.wait_ready(timeout=5)
    manager.page_allocator.fail_pool("KV map failed in the prealloc worker")

    data = manager.observability_snapshot_dict()

    assert data["lifecycle_phase"] == "failed"
    assert manager.lifecycle_phase is LifecyclePhase.FAILED
    assert manager.lifecycle_error is not None
    _assert_phase_matches_native(manager)


def test_capabilities_advertise_lifecycle_readiness():
    capabilities = get_capabilities()
    assert capabilities["schema_version"] == "kvcached.observability.v1"  # no bump
    assert capabilities["features"]["lifecycle_readiness"] is True
    json.dumps(capabilities)
