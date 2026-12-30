# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""
kvcached Memory Manager

This module implements a hierarchical memory management system for KV cache:
- Pages: Large memory chunks (e.g., 2MB) that are mapped/unmapped to physical memory
- Blocks: Smaller units within pages that are allocated to store KV cache data
"""

from __future__ import annotations

import functools
import operator
import threading
import time
import weakref
from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Protocol

from kvcached import utils
from kvcached.cross_page import CrossPageLayout, block_pages
from kvcached.errors import MapQuarantinedError, QuarantinedResizeError, StateConsistencyError
from kvcached.kv_geometry import check_page_geometry
from kvcached.lifecycle import LifecyclePhase, LifecycleState
from kvcached.locks import NoOpLock
from kvcached.tp_ipc_util import broadcast_kv_tensors_created
from kvcached.utils import (
    CONTIGUOUS_LAYOUT,
    PAGE_PREALLOC_ENABLED,
    PAGE_SIZE,
    SANITY_CHECK,
    KVCachedConfigError,
    get_kvcached_logger,
)
from kvcached.vmm_ops import kv_tensors_created

try:
    import kvcached.vmm_ops as kvcached_cpp
    PageAllocator = kvcached_cpp.PageAllocator
    InternalPage: Any = kvcached_cpp.InternalPage
except ImportError as e:
    raise ImportError(f"Failed to import kvcached.vmm_ops. Please ensure the C++ extension is built properly. err: {e}")

logger = get_kvcached_logger()

KV_TENSOR_WAIT_TIMEOUT: float = 10.0  # seconds

# TTL for the cached get_avail_physical_pages() result in available_size().
# Matches the C++ resize_watcher poll interval (csrc/page_allocator.cpp:838),
# bounding the cache to one driver read per 100 ms window *between
# invalidations*. Manager-driven mutations (alloc, free, resize, trim, clear,
# and the in_shrink completion toggle) invalidate the cache immediately, so
# they are never served stale; only sources the manager cannot invalidate —
# the C++ prealloc thread and a sibling pool in a multi-manager process — can
# be, and those are bounded by this TTL and absorbed by the alloc_page miss
# path. This window is the allocator's existing watcher cadence, not a claim
# that serving generally tolerates 100 ms of capacity staleness; see
# _get_cached_avail_physical_pages for the full accounting.
_AVAIL_PHYSICAL_PAGES_TTL_S: float = 0.1


# Only confirmed worker misses need faster ledger reads.
_MISSED_GROWTH_POLL_S = 0.010


class _WorkerGrowth:
    # Map callbacks are serialized by the native transaction lock. They must
    # neither retain the manager nor take its lock on the preallocation thread.
    missed_at: Optional[float] = None
    missed_pages: int = 1
    last_poll: float = float("-inf")
    batch_thread: Optional[int] = None


def synchronized(method):
    """
    A helper decorator to synchronize access to a method.
    """

    @functools.wraps(method)
    def synchronized_method(self, *args, **kwargs):
        group = getattr(self, "_priority_reclaim_group", None)
        with group.lock if group is not None else nullcontext():
            with self._lock:
                return method(self, *args, **kwargs)

    return synchronized_method


def _after_post_init(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wait before serialization; place outside ``@synchronized``."""

    @functools.wraps(method)
    def initialized_method(self, *args, **kwargs):
        self._wait_post_init()
        return method(self, *args, **kwargs)

    return initialized_method


def _page_capacity(page_id: int, page_size: int, block_mem_size: int,
                   *, internal_page: Any = None,
                   max_block_id: Optional[int] = None) -> int:
    """Return the number of usable blocks on a page.

    Blocks straddling a page boundary belong to neither page (see the
    comment in ``get_page_occupancy``), so a page's capacity comes from
    its own ``get_block_range`` rather than from the theoretical
    ``page_size // block_mem_size`` that ``InternalPage.get_num_blocks``
    returns. When ``block_mem_size`` does not evenly divide ``page_size``
    (e.g. HYBRID_LINEAR / Mamba GDN per-block state — the case the
    ``_alloc`` 0-usable-block parking comment at kv_cache_manager.py:335
    names), some page ids yield *zero* usable blocks while
    ``get_num_blocks`` reports one or more; counting those pages with
    ``get_num_blocks`` inflates both ``available_size`` and the
    lazy-shrink completion gate ``_get_num_alloced_blocks``.

    Module-level (rather than a staticmethod) so it is unit-testable
    without the compiled ``kvcached.vmm_ops`` extension or a GPU,
    matching the ``_get_max_cached_blocks`` / ``_make_cache_key`` idiom.
    The optional ``internal_page`` keyword lets tests inject a pure-Python
    ``InternalPage`` stand-in without depending on import-order-sensitive
    module-global rebinding.
    """
    ip = internal_page if internal_page is not None else InternalPage
    start, end = ip.get_block_range(page_id, page_size,
                                    block_mem_size)
    if max_block_id is not None:
        start = min(start, max_block_id)
        end = min(end, max_block_id)
    return end - start


class BlockBacking(Protocol):
    """Additional storage addressed by the same logical block IDs.

    The manager picks the IDs and maps its own pages first. ``acquire``
    returning False is a capacity miss and must leave the backing holding
    none of ``ids``: the manager then rolls back its own claim and may call
    ``recover_full`` and retry. An exception from ``acquire`` or ``release``
    leaves ownership uncertain and fails the manager. ``available_size`` is
    counted in manager blocks. Block zero is the manager's null block; the
    backing keeps its own padding for it.
    """

    def acquire(self, ids: Iterable[int], *, placement: List[int]) -> bool: ...
    def can_acquire(self, ids: Iterable[int]) -> bool: ...
    def release(self, ids: Iterable[int]) -> None: ...
    def available_size(self) -> int: ...
    def clear(self) -> None: ...
    def recover_full(self, count: int, ids: Optional[List[int]]) -> bool: ...
    def idle_bytes(self) -> int: ...
    def reserve_decode(self, count: int, *, packed: bool) -> bool: ...


class KVCacheManager:
    max_block_id: Optional[int] = None
    _dense_reusable_pages: Optional[frozenset[int]] = None
    # The initializer may reenter resize while reserving the null block; it
    # cannot wait for the completion event it is responsible for publishing.
    _post_init_thread_id: Optional[int] = None
    _defer_initial_preallocation = False
    _reserve_padding_together = False
    # Cached get_avail_physical_pages() result + its monotonic timestamp.
    # Class-level defaults keep the no-__init__ test-stub pattern
    # (tests/test_alloc_rollback.py) working without each stub knowing
    # about the cache; available_size() re-fetches when the TTL elapses.
    _avail_physical_pages_cache: Optional[int] = None
    _avail_physical_pages_ts: float = 0.0
    _worker_growth: Optional[_WorkerGrowth] = None
    _page_release_callbacks: tuple[weakref.WeakMethod, ...] = ()
    _block_backing: Optional[BlockBacking] = None
    _shrink_reclaimers: tuple[weakref.WeakMethod, ...] = ()
    # Prefix caches that higher priorities can reclaim (#585): pairs of bound
    # methods counting and evicting the whole pages they could free.
    _cache_owners: tuple[tuple[weakref.WeakMethod, weakref.WeakMethod], ...] = ()
    _reclaiming_for_shrink = False
    # The native resize watcher retains the last quota kvctl published and
    # reports it on every read. _apply_resize_target() keeps applying it
    # while it is the latest published target, which completes a deferred
    # shrink, and skips it once resize() published a later one.
    _kvctl_target: Optional[int] = None
    _kvctl_target_is_latest = False

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        cell_size: int,
        num_layers: int,
        world_size: int = 1,
        pp_rank: int = 0,
        async_sched: bool = False,
        reserve_null_block: bool = False,
        num_kv_buffers: int = 2,
        group_id: int = 0,
        pool_name: Optional[str] = None,
        defer_physical_release: bool = False,
        own_segment: bool = False,
        page_size: Optional[int] = None,
        logical_num_blocks: Optional[int] = None,
        max_block_id: Optional[int] = None,
        permanent_block_ids: tuple[int, ...] = (),
        enable_page_prealloc: Optional[bool] = None,
        defer_prealloc_until_bound: bool = False,
        contiguous_layout: Optional[bool] = None,
        defer_initial_preallocation: bool = False,
        *,
        reserve_padding_together: bool = False,
    ):
        """
        Args:
            num_blocks: Number of blocks.
            block_size: Size of each block in bytes.
            cell_size: Size of each cell in bytes.
            num_layers: Number of layers.
            world_size: Tensor parallel world size within a pipeline stage.
            async_sched: Whether asynchronous scheduling is enabled.
            reserve_null_block: Whether to reserve the first block as null block
                for padding tokens. This is required by SGLang which assumes the
                first block is always reserved as padded tokens.
            num_kv_buffers: Number of KV buffers per layer (2 for MHA K+V,
                1 for MLA combined KV).
            group_id: KV cache group identifier for hybrid attention models.
                Different groups have independent FTensors and page spaces.
            pool_name: Stable, low-cardinality name assigned by the engine
                integration when this pool is created.
            defer_physical_release: Retire empty pages until the engine confirms
                that previously submitted worker batches have completed.
            own_segment: Give a non-zero group its own /dev/shm segment
                (``<ipc name>_g<group_id>``) instead of the instance's shared
                one, for pools whose sizes differ (SGLang SWA and Mamba pools).
            page_size: Physical page size, matching this pool's backing tensors.
                Defaults to KVCACHED_PAGE_SIZE_MB.
            logical_num_blocks: Optional allocation limit when ``num_blocks``
                includes extra backing for physical-page rounding and packing.
                The limit includes any reserved null block. When omitted with
                ``max_block_id``, it defaults to that ID bound.
            max_block_id: Optional exclusive bound on block IDs returned from
                backing pages. SGLang Mamba slots use it to hide padding IDs.
            defer_initial_preallocation: The caller starts optional reserves
                after all sibling pools have mapped their mandatory pages.
            reserve_padding_together: Retry the null and permanent pages as one
                claim when this pool owns all of the engine's startup padding.
        """
        if max_block_id is not None and not (0 <= max_block_id <= num_blocks):
            raise ValueError("max_block_id must be between 0 and num_blocks")
        if logical_num_blocks is None and max_block_id is not None:
            logical_num_blocks = max_block_id
        if logical_num_blocks is not None and not (
            0 <= logical_num_blocks <= num_blocks
        ):
            raise ValueError(
                "logical_num_blocks must be between 0 and num_blocks"
            )
        if (max_block_id is not None and logical_num_blocks is not None
                and logical_num_blocks > max_block_id):
            raise ValueError("logical_num_blocks cannot exceed max_block_id")
        if reserve_null_block and logical_num_blocks == 0:
            raise ValueError("logical_num_blocks must include the reserved null block")
        self.num_blocks = num_blocks
        self._virtual_num_blocks = num_blocks
        self.logical_num_blocks = logical_num_blocks
        self.max_block_id = max_block_id
        # Blocks handed out of pages, including the null block and reservations.
        # Keep logical admission independent of resident-page scans and resize.
        self._logical_allocated_blocks = 0
        self.block_mem_size = block_size * cell_size
        self.num_layers = num_layers
        self.num_kv_buffers = num_kv_buffers
        if contiguous_layout is None:
            contiguous_layout = CONTIGUOUS_LAYOUT
        self.reserve_null_block = reserve_null_block
        self.group_id = group_id
        self._pool_name = pool_name
        # Poll-only lifecycle phase (#375): set by _post_init(), clear(), the
        # broadcast callbacks below, and _record_native_fatal() where a fatal
        # native verdict propagates out of an allocator call; read via
        # lifecycle_phase/wait_ready().
        self._lifecycle = LifecycleState(
            f"{pool_name}:group{group_id}" if pool_name else f"group{group_id}")
        self.defer_physical_release = defer_physical_release
        self._defer_initial_preallocation = defer_initial_preallocation
        self.physical_release_barrier: Optional[Callable[[], None]] = None
        self._physical_release_epoch = 0
        self._retired_pages: List[tuple[int, List[int]]] = []
        # Engine KV copies (CPU offload stores and loads) pin the pages they
        # read or write until the copy has completed on the GPU. With an
        # offload fence, a retired page also waits for the next copy-job build
        # after its retirement, the latest point at which a copy of its old
        # contents can still be created (see enable_copy_fence()).
        self._copy_pins: Dict[int, int] = {}
        self._copy_job_pages: Dict[Any, List[int]] = {}
        self._copy_fence: Optional[int] = None
        self._retire_fence: Dict[int, int] = {}

        # The physical page size used by kvcached page allocator.
        self.page_size = PAGE_SIZE if page_size is None else page_size
        self._defer_prealloc_until_bound = defer_prealloc_until_bound
        self._reserve_padding_together = reserve_padding_together
        self.permanent_block_ids = frozenset(permanent_block_ids)
        if self.permanent_block_ids and (
            not reserve_null_block or self.block_mem_size != self.page_size
            or any(b <= 0 or b >= (max_block_id if max_block_id is not None else num_blocks)
                   for b in self.permanent_block_ids)
            or (logical_num_blocks is not None and 1 + len(self.permanent_block_ids) > logical_num_blocks)
        ):
            raise ValueError("Permanent blocks require addressable whole pages plus the null block")
        # A supported block fits within one page or spans two adjacent pages.
        geometry_error = check_page_geometry(self.block_mem_size,
                                             self.page_size, block_size)
        if geometry_error is not None:
            raise KVCachedConfigError(geometry_error)
        # NOTE: this is the memory size of the K or V tensor in one layer
        self.mem_size = self.num_blocks * self.block_mem_size
        if self.max_block_id is not None:
            # Include the last byte of the final addressable block.
            bounded_pages = -(-self.max_block_id * self.block_mem_size // self.page_size)
            self.mem_size = min(self.mem_size, bounded_pages * self.page_size)
        self._cross_page = None
        if self.page_size % self.block_mem_size:
            backed_blocks = (self.mem_size // self.page_size * self.page_size
                             // self.block_mem_size)
            limit = min(backed_blocks, self.max_block_id if self.max_block_id is not None else num_blocks)
            self._cross_page = CrossPageLayout(self.block_mem_size, self.page_size, limit)
        self.world_size = world_size
        self.pp_rank = pp_rank
        # Name of the /dev/shm segment the C++ MemInfoTracker creates for
        # this pool; shutdown() unlinks it. The C++ tracker derives the pool's
        # limit from the segment, so pools of different sizes cannot share
        # one; it adds the _g<id> suffix only when given no name.
        self.ipc_name = utils.DEFAULT_IPC_NAME
        if own_segment and group_id != 0:
            self.ipc_name = f"{self.ipc_name}_g{group_id}"
        self._shut_down = False
        self._shutdown_lock = threading.Lock()
        self._shutdown_requested = threading.Event()
        self._prealloc_stopped = False
        self.page_allocator = PageAllocator(
            self.num_layers,
            self.mem_size,
            self.page_size,
            self.world_size,
            pp_rank=self.pp_rank,
            async_sched=async_sched,
            contiguous_layout=contiguous_layout,
            enable_page_prealloc=PAGE_PREALLOC_ENABLED if enable_page_prealloc is None else enable_page_prealloc,
            num_kv_buffers=self.num_kv_buffers,
            group_id=self.group_id,
            ipc_name=self.ipc_name,
        )
        # Tell the C++ PageAllocator whether map/unmap must be broadcast to
        # worker processes over IPC, even with world_size == 1 (e.g. vLLM V1
        # EngineCore + worker in separate processes). The value is pushed once
        # rather than pulled through a Python callback: a callback would make
        # the C++ prealloc thread re-enter Python, which needs the GIL and
        # deadlocks against a caller blocked inside a binding (issue #371).
        # The decision is stable by this point -- the same-process worker flip
        # (init_kvcached(is_worker=True)) happens before KVCacheManager is
        # constructed in every integration flow.
        try:
            from kvcached.integration.vllm.interfaces import should_use_worker_ipc
            use_worker_ipc = should_use_worker_ipc()
        except ImportError:
            use_worker_ipc = False
        self.page_allocator.set_use_worker_ipc(use_worker_ipc)
        # The ledger lives in the workers then; see post_demand().
        self._uses_worker_ipc = use_worker_ipc

        if self.world_size > 1 or use_worker_ipc:
            try:
                from kvcached.tp_ipc_util import (
                    CapacityRejected,
                    broadcast_map_to_kv_tensors,
                    broadcast_unmap_from_kv_tensors,
                )

                self._worker_growth = growth = _WorkerGrowth()
                lifecycle_ref = weakref.ref(self._lifecycle)
                # Native callbacks use scheduler geometry; uneven PP stages
                # translate the same logical page IDs to their local stride.
                offset_stride = self.page_size
                if contiguous_layout:
                    offset_stride *= self.num_layers * self.num_kv_buffers

                # Wrap Python functions to match C++ callback signature
                def map_callback(
                    world_size: int,
                    offsets: List[int],
                    pp_rank: int = self.pp_rank,
                    group_id: int = self.group_id,
                ) -> None:
                    """Wrapper for Python broadcast function"""
                    try:
                        broadcast_map_to_kv_tensors(
                            world_size, offsets, pp_rank, group_id, offset_stride=offset_stride)
                    except CapacityRejected:
                        # A foreground batch and background preallocation can
                        # both map several pages. Only the former is demand.
                        if len(offsets) == 1 or growth.batch_thread == threading.get_ident():
                            growth.missed_pages = len(offsets)
                            growth.missed_at = time.monotonic()
                        raise
                    growth.missed_at = None

                def unmap_callback(
                    world_size: int,
                    offsets: List[int],
                    pp_rank: int = self.pp_rank,
                    group_id: int = self.group_id,
                ) -> None:
                    """Wrapper for Python broadcast function"""
                    try:
                        broadcast_unmap_from_kv_tensors(
                            world_size, offsets, pp_rank, group_id, offset_stride=offset_stride)
                    except Exception as exc:
                        lifecycle = lifecycle_ref()
                        if lifecycle is not None:
                            lifecycle.record_broadcast_failure("unmap", exc)
                        raise

                # Set the callbacks in the PageAllocator
                self.page_allocator.set_broadcast_map_callback(map_callback)
                self.page_allocator.set_broadcast_unmap_callback(unmap_callback)

                logger.info("Set up broadcast callbacks for multi-process (world_size=%d, use_worker_ipc=%s)",
                            self.world_size, use_worker_ipc)
            except ImportError as e:
                logger.warning("Failed to import tp_ipc_util module: %s. Broadcast callbacks will not be available.", e)
            except Exception as e:
                logger.warning("Failed to set up broadcast callbacks: %s. Falling back to single-process mode.", e)

        self.num_avail_blocks = 0  # Only count free blocks in avail_pages
        self.avail_pages: Dict[int, InternalPage] = {}
        self.full_pages: Dict[int, InternalPage] = {}

        self.reserved_blocks: List[int] = []
        self.null_block: Optional[list[int]] = None

        self.in_shrink: bool = False
        self.target_num_pages: Optional[int] = None
        self._resize_rejected: bool = False
        self._rejected_resize_target: Optional[int] = None
        # TTL cache for get_avail_physical_pages() (a cudaMemGetInfo driver
        # call); see _AVAIL_PHYSICAL_PAGES_TTL_S. Invalidated after every
        # physical-pool mutation the manager drives (alloc, free, resize,
        # trim, clear) and the in_shrink completion toggle, so a mutation is
        # never served stale.
        self._avail_physical_pages_cache: Optional[int] = None
        self._avail_physical_pages_ts: float = 0.0
        # Foreground counters follow the allocator's existing writer contract:
        # one sync scheduler, or async writers serialized by _lock. Post-init
        # hands page accounting over through _post_init_done. Native background
        # mapping updates native counters/lifecycle, not these operation totals.
        # Only error publication can overlap foreground work and post-init.
        self._operation_error_lock = threading.RLock()
        self._operation_error_state: tuple[int, Optional[str], Optional[int]] = (0, None, None)
        self._operation_counters = {
            "allocation_requests_total": 0,
            "allocation_successes_total": 0,
            "allocation_failures_total": 0,
            "capacity_exhausted_total": 0,
            "allocated_blocks_total": 0,
            "free_requests_total": 0,
            "free_successes_total": 0,
            "free_failures_total": 0,
            "freed_blocks_total": 0,
            "manager_page_allocations_total": 0,
            "manager_page_allocation_failures_total": 0,
            "manager_page_releases_total": 0,
            "resize_requests_total": 0,
            "resize_successes_total": 0,
            "resize_deferred_total": 0,
            "resize_completions_total": 0,
            "trim_requests_total": 0,
            "trim_successes_total": 0,
            "clear_requests_total": 0,
            "clear_successes_total": 0,
            "operation_errors_total": 0,
            "post_init_errors_total": 0,
            "allocation_errors_total": 0,
            "free_errors_total": 0,
            "resize_errors_total": 0,
            "trim_errors_total": 0,
            "clear_errors_total": 0,
            "state_inconsistency_errors_total": 0,
        }
        self._last_error_code: Optional[str] = None
        self._last_error_timestamp_ns: Optional[int] = None
        # NOTE: we use a no-op lock for sync scheduling to avoid overhead
        self._lock: threading.RLock | NoOpLock = threading.RLock() if async_sched else NoOpLock()

        # Event used to signal that _post_init() has finished.
        self._post_init_done = threading.Event()
        # Launch _post_init in the background; it will block until KV tensors
        # exist, then complete the remaining setup (reserve null block, start
        # pre-alloc thread) and finally set the event.
        threading.Thread(target=self._post_init, daemon=True).start()

    def _post_init(self):
        self._post_init_thread_id = threading.get_ident()

        def _check_kv_tensors_created():
            try:
                from kvcached.integration.vllm.interfaces import should_use_worker_ipc
                vllm_remote = should_use_worker_ipc()
            except ImportError:
                vllm_remote = False

            if self.world_size > 1 or vllm_remote:
                return broadcast_kv_tensors_created(
                    self.world_size, self.pp_rank,
                    group_id=self.group_id)
            else:
                return kv_tensors_created(group_id=self.group_id)

        try:
            if self.null_block is not None:
                return
            total_wait = 0.0
            last_error: Exception | None = None
            while not self._shutdown_requested.is_set():
                try:
                    if _check_kv_tensors_created():
                        break
                except Exception as e:
                    last_error = e
                if total_wait >= KV_TENSOR_WAIT_TIMEOUT:
                    message = ("KV tensors not created after "
                               f"{KV_TENSOR_WAIT_TIMEOUT} seconds")
                    if last_error is not None:
                        message = f"{message}; last error: {last_error}"
                    raise TimeoutError(message)
                time.sleep(0.001)  # 1ms
                total_wait += 0.001
            if self._shutdown_requested.is_set():
                return
            # KV tensors created now
            # Possibly reserve the first block as null block for padding tokens
            self._reserve_null_block()

            # Companion pools may already hold full-KV padding in another
            # manager. A shortfall must reach the caller while it can unwind.
            pins = getattr(self, "permanent_block_ids", ())
            if pins and not self._reserve_padding_together and not self._shutdown_requested.is_set():
                with self._lock:
                    if self._alloc_exact_impl(sorted(pins), apply_resize=False) is None:
                        raise RuntimeError("Cannot back permanent state pages during initialization")
            if (not self._shutdown_requested.is_set() and not self._defer_initial_preallocation
                    and not getattr(self, "_defer_prealloc_until_bound", False)):
                self.page_allocator.start_prealloc_thread()
        except Exception as e:
            self._record_operation_error(
                "post_init_failed",
                "post_init_errors_total",
            )
            logger.error(
                f"Error during KVCacheManager post-initialization: {e}")
            # Open the soft gate first, so the existing entry points behave
            # exactly as before (record-only), then keep the error so
            # wait_ready() re-raises it instead of letting this thread swallow
            # it. Ordering matters: once wait_ready() has returned or raised,
            # _wait_post_init() must already be open.
            self._post_init_done.set()
            self._lifecycle.mark_failed("post-initialization failed", e)
            raise
        else:
            self._post_init_done.set()
            if not self._shutdown_requested.is_set():
                self._lifecycle.mark_ready()
        finally:
            # Also covers exits that are not an Exception.
            self._post_init_done.set()
            if self._shutdown_requested.is_set():
                # Shutdown can cancel either the tensor wait or null-block
                # reservation without raising from the background thread.
                self._lifecycle.mark_failed("initialization cancelled by shutdown")

    def _wait_post_init(self):
        """Wait for setup unless this thread is performing that setup.

        Foreground entry points call this before acquiring the manager lock.
        This remains the legacy completion gate; ``wait_ready`` propagates
        captured initialization failures.
        """
        if (not self._post_init_done.is_set()
                and threading.get_ident() != self._post_init_thread_id):
            self._post_init_done.wait()

    def _increment_operation_counter(self, name: str, value: int = 1) -> None:
        """Update under the caller's allocator writer discipline."""
        counters = getattr(self, "_operation_counters", None)
        if counters is not None:
            counters[name] = counters.get(name, 0) + value

    def _get_operation_counter(self, name: str) -> int:
        counters = getattr(self, "_operation_counters", None)
        return counters.get(name, 0) if counters is not None else 0

    def _record_operation_error(self, code: str, counter_name: str, *,
                                failure_counter: Optional[str] = None) -> None:
        # Post-init errors may overlap a foreground request waiting for its
        # readiness gate. This cold path owns shared error totals and publishes
        # code/time as one immutable record; successful operations never take it.
        error_lock = getattr(self, "_operation_error_lock", None)
        if error_lock is None:
            return
        with error_lock:
            counters = getattr(self, "_operation_counters", None)
            if counters is None:
                counters = self._operation_counters = {}
            counters["operation_errors_total"] = counters.get("operation_errors_total", 0) + 1
            counters[counter_name] = counters.get(counter_name, 0) + 1
            if failure_counter is not None:
                counters[failure_counter] = counters.get(failure_counter, 0) + 1
            revision = getattr(self, "_operation_error_state", (0, None, None))[0]
            # A background init failure must not suppress a distinct free error.
            # Foreground nested errors still prevent double counting by free().
            revision += int(counter_name != "post_init_errors_total")
            timestamp_ns = time.time_ns()
            self._operation_error_state = (revision, code, timestamp_ns)
            self._last_error_code = code
            self._last_error_timestamp_ns = timestamp_ns

    def wait_ready(self, timeout: Optional[float] = None) -> None:
        """Block until background initialization has settled.

        Returns once the pool is READY, or DEGRADED (still serving with
        suspect accounting). Re-raises the exception captured from the
        background ``_post_init`` thread if the pool is FAILED, so a caller
        cannot proceed into an unusable pool the way ``_wait_post_init()``
        lets it. Raises ``TimeoutError`` if the pool is still INITIALIZING
        after ``timeout`` seconds (``None`` waits forever).

        Deliberately not ``@synchronized``: the init thread holds the manager
        lock while reserving the null block.
        """
        if not self._lifecycle.wait_settled(timeout):
            raise TimeoutError(
                f"kvcached pool {self._lifecycle.name} is still initializing "
                f"after {timeout}s")
        self._lifecycle.raise_if_failed()

    @property
    def lifecycle_phase(self) -> LifecyclePhase:
        """Current lifecycle phase of this pool (poll-only, issue #375)."""
        return self._lifecycle.phase

    @property
    def lifecycle_error(self) -> Optional[BaseException]:
        """The error behind a DEGRADED or FAILED phase, if any."""
        return self._lifecycle.error

    def _record_native_fatal(self, op: str, exc: BaseException) -> bool:
        """Record #418's fatal verdict where it propagates out of a native call.

        The unmap callback sees only the error raised inside Python.
        ``PageAllocator::unmap_pages()`` then converts any unmap failure into
        ``fail_pool()`` plus a raised ``StateConsistencyError`` after the
        callback has returned, and the background prealloc thread can fail
        the pool with no Python frame on the stack at all. Both leave the
        native verdict FAILED while the phase here still says DEGRADED or
        READY, so ``wait_ready()`` would pass an unusable pool.

        The exception type alone is not the signal either way: a
        confirmed-aborted unmap prepare surfaces as a plain ``RuntimeError``
        (tp_ipc_util), while a recoverable co-tenancy miss is untyped too.
        ``StateConsistencyError`` is definitive by contract; any other
        exception defers to the allocator's own transaction state. Returns
        True when the outcome is fatal and the caller must stay fail-loud.
        """
        if not isinstance(exc, StateConsistencyError):
            get_state = getattr(self.page_allocator, "get_transaction_state",
                                None)
            if get_state is None or get_state().get("state") != "FAILED":
                return False
        self._lifecycle.mark_failed(
            f"{op} transaction unsafe: state consistency lost", exc)
        return True

    def _reserve_null_block(self) -> None:
        """
        Reserve the first block as null block for padding tokens.
        """
        if not self.reserve_null_block:
            self.null_block = None
            return

        wait_started = time.monotonic()
        last_log_at = 0.0
        last_reason: Optional[str] = None
        loop_count = 0
        alloc_attempts = 0
        permanent_ids = getattr(self, "permanent_block_ids", ())
        pins = (sorted(b for b in permanent_ids if b not in self.full_pages)
                if self._reserve_padding_together else [])
        required = [0, *pins]

        def _log_wait(reason: str, available_before: int) -> None:
            nonlocal last_log_at, last_reason

            now = time.monotonic()
            if reason == last_reason and now - last_log_at < 10.0:
                return

            last_log_at = now
            last_reason = reason
            try:
                allocator = self.page_allocator
                allocator_state = (
                    f"available_before={available_before}, "
                    f"available_now={self.available_size()}, "
                    f"num_avail_blocks={self.num_avail_blocks}, "
                    f"reserved_blocks={len(self.reserved_blocks)}, "
                    f"avail_pages={len(self.avail_pages)}, "
                    "virtual_free_pages="
                    f"{allocator.get_num_free_pages()}, "
                    "physical_free_pages="
                    f"{allocator.get_avail_physical_pages()}, "
                    "reserved_physical_pages="
                    f"{allocator.get_num_reserved_pages()}"
                )
            except Exception as exc:
                # Diagnostics must never turn a recoverable capacity wait into
                # a startup failure.
                allocator_state = (
                    f"available_before={available_before}, "
                    f"state_snapshot_error={exc!r}"
                )

            logger.warning(
                "Waiting for physical KV capacity to reserve null block: "
                f"reason={reason}, elapsed={now - wait_started:.1f}s, "
                f"loops={loop_count}, alloc_attempts={alloc_attempts}, "
                f"group_id={getattr(self, 'group_id', None)}, "
                f"pp_rank={getattr(self, 'pp_rank', None)}, "
                f"{allocator_state}")

        while not self._shutdown_requested.is_set():
            loop_count += 1
            available_before = self.available_size()
            if available_before < len(required):
                _log_wait("no_effective_capacity", available_before)
                time.sleep(0.01)
                continue

            alloc_attempts += 1
            if pins:
                # Every plane's sentinel must survive a cold-start race. Claim
                # them together so waiting instances do not hold partial grants.
                with self._lock:
                    null_block = self._alloc_exact_impl(required, apply_resize=False, initializing_null=True)
                    if null_block is None:
                        # Rollback may have retained this attempt's pages in the
                        # private preallocation reserve. Return them before waiting.
                        self.page_allocator.trim_selected(required)
                        self._avail_physical_pages_cache = None
            else:
                null_block = self._alloc(1, _skip_wait=True)
            if null_block is None:
                if permanent_ids:
                    state = self.page_allocator.get_transaction_state()
                    if not set(required).isdisjoint(state["quarantined_page_ids"]):
                        raise MapQuarantinedError("Required null page was quarantined during initialization")
                # Another colocated engine may consume the last physical page
                # between available_size() and alloc_page(), or alloc_page()
                # may fail after the capacity check. Keep the engine alive and
                # make the stalled startup state visible in pod logs.
                _log_wait("alloc_returned_none_after_capacity_check",
                          available_before)
                time.sleep(0.01)
                continue
            if null_block != required:
                logger.error(f"Failed to reserve null block, got {null_block}")
                raise RuntimeError("Failed to reserve null block at index 0")

            self.null_block = [0]
            elapsed = time.monotonic() - wait_started
            if loop_count > 1:
                logger.info(
                    "Reserved null block after waiting for physical KV "
                    f"capacity: elapsed={elapsed:.1f}s, loops={loop_count}, "
                    f"alloc_attempts={alloc_attempts}")
            return


    @_after_post_init
    def alloc(self, need_size: int) -> Optional[List[int]]:
        """Wait for initial setup without holding the lock, then allocate blocks."""
        return self._alloc(need_size)

    def alloc_exact(self, block_ids: Iterable[int]) -> Optional[List[int]]:
        """Claim the requested free block IDs, in caller order, or return None.

        This is an allocation, not a reference-count increment for live IDs.
        Duplicates, null-block IDs and out-of-range IDs are rejected before
        a pool mutation. A block can require two physical pages. A miss
        preserves existing allocations and reservations. Mapping-consistency
        errors remain fatal. Integrations own any cross-pool transaction.
        """
        # Null-block initialization needs the manager lock before it can
        # signal readiness. Never wait for it while holding that lock.
        self.wait_ready()
        return self._alloc_exact_ready(block_ids)

    @synchronized
    def _alloc_exact_ready(self, block_ids: Iterable[int]) -> Optional[List[int]]:
        reserved_before = len(self.reserved_blocks)
        counters = getattr(self, "_operation_counters", None)
        if counters is not None:
            self._increment_operation_counter("allocation_requests_total")
        try:
            backing = getattr(self, "_block_backing", None)
            if backing is None:
                result = self._alloc_exact_impl(block_ids)
            else:
                ids = list(block_ids)
                # The joint quote uses live native headroom. A cached zero
                # from before a peer's release must not veto this claim.
                self.invalidate_physical_capacity()
                result = self._alloc_exact_impl(ids)
                if result is None and backing.recover_full(len(ids), ids):
                    result = self._alloc_exact_impl(ids)
        except Exception:
            if counters is not None:
                self._record_operation_error(
                    "allocation_failed", "allocation_errors_total",
                    failure_counter="allocation_failures_total")
            raise
        if counters is not None:
            if result is None:
                self._increment_operation_counter("allocation_failures_total")
                self._increment_operation_counter("capacity_exhausted_total")
            else:
                self._increment_operation_counter("allocation_successes_total")
                self._increment_operation_counter("allocated_blocks_total", len(result))
        if result is not None:
            taken = len(result) - (reserved_before - len(self.reserved_blocks))
            self._step_alloc_blocks = getattr(self, "_step_alloc_blocks", 0) + taken
        return result

    def can_alloc_exact(self, block_ids: Iterable[int]) -> bool:
        """Check current exact placement without claiming blocks or applying resize.

        This is an admission hint, not a reservation: another pool may consume
        physical headroom before alloc_exact performs the actual claim.
        """
        self.wait_ready()
        return self._can_alloc_exact_ready(block_ids)

    @synchronized
    def _can_alloc_exact_ready(self, block_ids: Iterable[int]) -> bool:
        backing = getattr(self, "_block_backing", None)
        if backing is None:
            return self._exact_claim_preflight(block_ids, apply_resize=False) is not None
        ids = list(block_ids)
        claim = self._exact_claim_preflight(ids, apply_resize=False, shared_budget=True)
        return claim is not None and backing.can_acquire(claim[0])

    @synchronized
    def exact_recovery_quote(self, ids: List[int]) -> Optional[tuple[int, List[int], int]]:
        """Price a rolled-back claim and identify unused native reserves."""
        claim = self._exact_claim_preflight(ids, apply_resize=False, shared_budget=True)
        if claim is None:
            return None
        new = [page for page in claim[1] if page not in self.full_pages and page not in self.avail_pages]
        return self.page_allocator.exact_recovery_quote(new)

    @synchronized
    def trim_selected_reserves(self, idle: List[int]) -> None:
        try:
            self.page_allocator.trim_selected(idle)
        except Exception as exc:
            self._record_native_fatal("trim", exc)
            raise
        self._avail_physical_pages_cache = None

    def _exact_claim_preflight(
        self, block_ids: Iterable[int], *, apply_resize: bool, shared_budget: bool = False,
        initializing_null: bool = False,
    ) -> Optional[tuple[List[int], Dict[int, List[int]], set[int]]]:
        requested: List[int] = []
        for value in block_ids:
            if isinstance(value, bool):
                raise TypeError("Exact block IDs must be integers, not bool")
            requested.append(operator.index(value))
        if len(set(requested)) != len(requested):
            raise ValueError("Exact block IDs must be unique")
        grouped: Dict[int, List[int]] = {}
        layout = getattr(self, "_cross_page", None)
        for block_id in requested:
            if block_id < 0 or block_id >= self._virtual_num_blocks:
                raise ValueError("Exact block ID exceeds the pool's virtual backing")
            bound = getattr(self, "max_block_id", None)
            if bound is not None and block_id >= bound:
                raise ValueError("Exact block ID exceeds the pool's logical ID bound")
            if self.reserve_null_block and block_id == 0 and not initializing_null:
                raise ValueError("The null block cannot be allocated explicitly")
            if layout is not None:
                if block_id >= layout.limit:
                    raise ValueError("Exact block ID exceeds the pool's backed pages")
                pages = block_pages(block_id, self.block_mem_size, self.page_size)
                if len(pages) == 2:
                    for page_id in pages:
                        grouped.setdefault(page_id, [])
                    continue
            page_id = block_id * self.block_mem_size // self.page_size
            start, end = InternalPage.get_block_range(
                page_id, self.page_size, self.block_mem_size)
            if not start <= block_id < end:
                raise ValueError("Exact block crosses a physical-page boundary")
            grouped.setdefault(page_id, []).append(block_id)
        if not requested:
            return requested, grouped, set()

        if apply_resize:
            self._apply_resize_target()

        reserved = set(self.reserved_blocks)
        if layout is not None and any(i in layout.live and i not in reserved for i in requested):
            return None
        logical_limit = getattr(self, "logical_num_blocks", None)
        # Only requested reservations can be reused by an exact-ID claim.
        fresh_count = sum(block_id not in reserved for block_id in requested)
        if (logical_limit is not None and
                fresh_count > max(0, logical_limit - self._logical_allocated_blocks)):
            return None
        shrinking = getattr(self, "in_shrink", False)
        retiring = self._unreusable_page_ids()
        # Check every existing page before mapping or claiming any new page.
        for page_id, ids in grouped.items():
            page = self.full_pages.get(page_id) or self.avail_pages.get(page_id)
            if page_id in retiring or (shrinking and page is None):
                return None
            if page is not None:
                free = set(page.get_free_blocks())
                if any(i not in free and i not in reserved for i in ids):
                    return None

        # Sparse IDs can need one new physical page per requested block.
        # The packed-block capacity estimate above is not sufficient for them.
        needed_pages = sum(
            page_id not in self.full_pages and page_id not in self.avail_pages
            for page_id in grouped
        )
        try:
            capacity = self.page_allocator.get_num_free_pages()
            if not shared_budget:
                capacity = min(capacity, self._get_cached_avail_physical_pages()
                               + self.page_allocator.get_num_reserved_pages())
        except Exception as exc:
            self._record_native_fatal("alloc_exact", exc)
            raise
        if needed_pages > capacity:
            return None
        return requested, grouped, reserved

    def _alloc_exact_impl(self, block_ids: Iterable[int], *, apply_resize: bool = True,
                          initializing_null: bool = False, track_exact: bool = True) -> Optional[List[int]]:
        claim = self._exact_claim_preflight(block_ids, apply_resize=apply_resize, initializing_null=initializing_null)
        if claim is None:
            return None
        requested, grouped, reserved = claim
        if not requested:
            return []

        self._dense_reusable_pages = None
        created: List[int] = []
        for page_id in grouped:
            if page_id in self.full_pages or page_id in self.avail_pages:
                continue
            try:
                page = self.page_allocator.try_alloc_page_at(page_id)
            except StateConsistencyError as exc:
                self._increment_operation_counter("manager_page_allocation_failures_total")
                self._lifecycle.mark_failed("exact allocation mapping is unsafe", exc)
                raise
            except RuntimeError as exc:
                self._increment_operation_counter("manager_page_allocation_failures_total")
                if self._record_native_fatal("alloc_exact", exc):
                    raise
                self._release_unclaimed_exact_pages(created)
                return None
            if page is None:
                self._release_unclaimed_exact_pages(created)
                return None
            self._avail_physical_pages_cache = None
            self._increment_operation_counter("manager_page_allocations_total")
            if getattr(self, "max_block_id", None) is None:
                page.init(self.block_mem_size)
            else:
                page.init(self.block_mem_size, self.max_block_id)
            self.avail_pages[page_id] = page
            self.num_avail_blocks += page.num_free_blocks()
            created.append(page_id)

        if not initializing_null and getattr(self, "_block_backing", None) is not None and not self._acquire_block_backing(
                (i for i in requested if i not in reserved), requested):
            self._release_unclaimed_exact_pages(created)
            return None

        # The manager lock and per-page preflight make these claims exclusive.
        for page_id, ids in grouped.items():
            page = self.full_pages.get(page_id) or self.avail_pages[page_id]
            fresh = [i for i in ids if i not in reserved]
            if not page.alloc_exact(fresh):
                claim_error = StateConsistencyError("Exact block preflight and claim disagree")
                self._lifecycle.mark_failed("exact allocation ledger is unsafe", claim_error)
                raise claim_error
            self.num_avail_blocks -= len(fresh)
            if page.full():
                self.avail_pages.pop(page_id, None)
                self.full_pages[page_id] = page
            else:
                self.avail_pages[page_id] = page
            # An empty retired page has become live again, as in alloc().
            self._retired_pages = [
                (epoch, remaining)
                for epoch, pages in self._retired_pages
                if (remaining := [pid for pid in pages if pid != page_id])
            ]
        claimed = set(requested)
        layout = getattr(self, "_cross_page", None)
        if layout is not None:
            layout.live.update(i for i in claimed if len(block_pages(i, self.block_mem_size, self.page_size)) == 2)
        step_claims = getattr(self, "_step_exact_claims", None)
        if track_exact and step_claims is not None:
            step_claims.update(claimed - reserved)
        if layout is not None or getattr(self, "logical_num_blocks", None) is not None:
            self._logical_allocated_blocks += len(claimed - reserved)
        if created and not track_exact and getattr(self, "_block_backing", None) is None:
            self.page_allocator.request_preallocation()
        self.reserved_blocks = [i for i in self.reserved_blocks if i not in claimed]
        return requested

    def _release_unclaimed_exact_pages(self, page_ids: List[int]) -> None:
        if not page_ids:
            return
        # These pages have never handed a block to the caller. Existing pages
        # and their deferred-release epochs are untouched by this rollback.
        try:
            self.page_allocator.free_pages(page_ids)
        except Exception as exc:
            self._record_native_fatal("alloc_exact rollback", exc)
            raise
        for page_id in page_ids:
            page = self.avail_pages.pop(page_id)
            self.num_avail_blocks -= page.num_free_blocks()
        self._avail_physical_pages_cache = None
        self._increment_operation_counter("manager_page_releases_total", len(page_ids))

    @_after_post_init
    def alloc_packed(self, need_size: int) -> Optional[List[int]]:
        """Allocate by draining the smallest existing holes first.

        Batched decode combines many independent one-block allocations into a
        single request. Treating that request as one long run skips partially
        free pages that cannot fit the whole batch. Packed allocation preserves
        the placement of repeated one-block allocations while keeping one lock
        acquisition and one capacity check. Waits for initial setup before
        entering the manager lock.
        """
        return self._alloc(need_size, pack_pages=True)

    @synchronized
    def _alloc(self,
               need_size: int,
               _skip_wait: bool = False,
               pack_pages: bool = False) -> Optional[List[int]]:
        counters = getattr(self, "_operation_counters", None) if not _skip_wait else None
        if counters is not None:
            counters["allocation_requests_total"] = counters.get("allocation_requests_total", 0) + 1
        reserved_before = len(self.reserved_blocks)
        try:
            indices = self._alloc_impl(need_size, _skip_wait=_skip_wait, pack_pages=pack_pages)
            backing = getattr(self, "_block_backing", None)
            if indices is None and not _skip_wait and backing is not None and backing.recover_full(need_size, None):
                indices = self._alloc_impl(need_size, pack_pages=pack_pages)
        except Exception:
            if counters is not None:
                self._record_operation_error(
                    "allocation_failed",
                    "allocation_errors_total",
                    failure_counter="allocation_failures_total",
                )
            raise

        if counters is not None:
            if indices is None:
                counters["allocation_failures_total"] = counters.get("allocation_failures_total", 0) + 1
                counters["capacity_exhausted_total"] = counters.get("capacity_exhausted_total", 0) + 1
            else:
                counters["allocation_successes_total"] = counters.get("allocation_successes_total", 0) + 1
                counters["allocated_blocks_total"] = counters.get("allocated_blocks_total", 0) + len(indices)
        if indices is not None and not _skip_wait:
            # Blocks set aside by try_to_reserve() were counted when reserved.
            taken = len(indices) - (reserved_before - len(self.reserved_blocks))
            self._step_alloc_blocks = getattr(self, "_step_alloc_blocks", 0) + taken
        return indices

    def _alloc_impl(self,
                    need_size: int,
                    _skip_wait: bool = False,
                    pack_pages: bool = False) -> Optional[List[int]]:
        if not _skip_wait:
            # Normal callers must wait until background initialisation is
            # finished and then perform the usual capacity check.
            self._wait_post_init()
            self._apply_resize_target()

        self._refund_priority_reserve()
        if getattr(self, "in_shrink", False):
            # alloc() runs on the engine thread, which may evict cached
            # prefixes; resize() may not, see reclaim_for_shrink().
            self._reclaim_for_shrink()

        layout = getattr(self, "_cross_page", None)
        if layout is None or getattr(self, "_block_backing", None) is not None:
            available = self.available_size()
            if available < need_size:
                logger.warning(f"available_size()={available} < need_size={need_size}")
                return None
        if layout is not None:
            if _skip_wait and self.reserve_null_block:
                ids = [0]
            else:
                # Exact claims validate the logical quota and the chosen pages.
                # A small request does not need the maximum capacity of the pool.
                try:
                    budget = 0 if self.in_shrink else min(
                        self.page_allocator.get_num_free_pages(),
                        self._get_cached_avail_physical_pages() + self.page_allocator.get_num_reserved_pages())
                    limit = getattr(self, "logical_num_blocks", None)
                    if limit is None:
                        limit = layout.limit
                    room = max(0, min(limit, layout.limit) - self._logical_allocated_blocks)
                    if need_size > room + len(self.reserved_blocks):
                        return None
                    ids = layout.choose(self, need_size, budget, packed=pack_pages)
                except Exception as exc:
                    self._record_native_fatal("alloc", exc)
                    raise
            if ids is None:
                return None
            return self._alloc_exact_impl(ids, apply_resize=False, initializing_null=_skip_wait, track_exact=False)

        # Retired pages must remain free for shrink or priority reclamation.
        retiring = self._unreusable_page_ids()
        ret_index = []
        remaining_need = need_size
        # Pages mapped by this loop whose whole blocks all sit at or past
        # max_block_id. They are released together once the loop settles:
        # releasing one mid-loop would refill the native reserve that
        # alloc_page() serves first, handing the same page straight back.
        bound_empty_pages: List[int] = []

        num_from_reserved = 0
        self._dense_reusable_pages = None
        if self.reserved_blocks:  # Try to allocate from reserved blocks first
            num_from_reserved = min(len(self.reserved_blocks), remaining_need)
            # ret_index is empty before so we directly assign it
            ret_index = self.reserved_blocks[:num_from_reserved]
            self.reserved_blocks = self.reserved_blocks[num_from_reserved:]
            remaining_need -= num_from_reserved

        while remaining_need > 0:  # Allocate the remaining blocks from pages
            if not self.avail_pages or (retiring and all(pid in retiring for pid in self.avail_pages)):
                # Guarded local pages do not prevent using spare native capacity.
                # A page holds at most this many whole blocks. Alignment
                # gaps and the ID bound can require another pass.
                per_page = self.page_size // self.block_mem_size
                count = (remaining_need + per_page - 1) // per_page
                # Only the native claim can be a recoverable capacity miss.
                try:
                    if count == 1:
                        pages = [self.page_allocator.alloc_page()]
                    else:
                        pages = self._alloc_page_batch(count)
                    # A new mapping changes the driver's free capacity.
                    self._avail_physical_pages_cache = None
                except StateConsistencyError as e:
                    self._increment_operation_counter(
                        "manager_page_allocation_failures_total")
                    # #418's definitive verdict: mapping safety cannot be
                    # established, so this is not the recoverable co-tenancy
                    # miss the map-failure exclusion is about. Record FAILED
                    # for pollers, then stay fail-loud; no further free/unmap
                    # operations may run on an unsafe pool.
                    self._lifecycle.mark_failed(
                        "map transaction unsafe: state consistency lost", e)
                    raise
                except RuntimeError as e:
                    self._increment_operation_counter(
                        "manager_page_allocation_failures_total")
                    # The recoverable-miss classification only holds while
                    # the native pool is healthy. An untyped failure that
                    # left the transaction state FAILED (e.g. one racing in
                    # from the prealloc thread) must not be rolled back into
                    # a scheduling miss, and rollback itself would touch the
                    # dead pool.
                    if self._record_native_fatal("alloc", e):
                        raise
                    self._release_bound_empty_pages(bound_empty_pages)
                    self._rollback_partial_alloc(ret_index, num_from_reserved)
                    logger.warning(
                        f"alloc_page() failed after partially allocating "
                        f"{len(ret_index)}/{need_size} blocks; rolled back: {e}")
                    return None
                self._increment_operation_counter("manager_page_allocations_total", len(pages))
                for page in pages:
                    if self.max_block_id is None:
                        page.init(self.block_mem_size)
                    else:
                        page.init(self.block_mem_size, self.max_block_id)
                    if not page.num_free_blocks() and self.max_block_id is None:
                        raise StateConsistencyError(
                            f"page {page.page_id} holds no whole "
                            f"{self.block_mem_size}-byte block")
                self.num_avail_blocks += sum(page.num_free_blocks() for page in pages)
            else:
                page = self._pick_avail_page(
                    1 if pack_pages else remaining_need, skip=retiring)
                if getattr(self, "_retired_pages", None) and page.empty():
                    # Reusing logical blocks does not revoke their mapping.
                    # Worker queue order protects reuse; cancel the old unmap
                    # epoch so a later free must acquire a new completion fence.
                    self._retired_pages = [
                        (epoch, remaining)
                        for epoch, page_ids in self._retired_pages
                        if (remaining := [pid for pid in page_ids if pid != page.page_id])
                    ]
                pages = [page]

            # Consume new pages in order without best-fit scans. Hold empty
            # bounded pages aside until the whole request settles.
            for page in pages:
                if not page.num_free_blocks():
                    bound_empty_pages.append(page.page_id)
                    continue
                num_from_page = min(page.num_free_blocks(), remaining_need)
                alloced_index = page.alloc(num_from_page)
                if getattr(self, "logical_num_blocks", None) is not None:
                    self._logical_allocated_blocks += len(alloced_index)
                ret_index.extend(alloced_index)
                if page.full():
                    self.full_pages[page.page_id] = page
                else:
                    self.avail_pages[page.page_id] = page

                self.num_avail_blocks -= num_from_page
                remaining_need -= num_from_page

        self._release_bound_empty_pages(bound_empty_pages)
        if (not _skip_wait and getattr(self, "_block_backing", None) is not None
                and not self._acquire_block_backing(ret_index[num_from_reserved:], ret_index)):
            self._rollback_partial_alloc(ret_index, num_from_reserved)
            return None
        return ret_index

    def _release_bound_empty_pages(self, page_ids: List[int]) -> None:
        """Unmap pages that hold no usable block under ``max_block_id``.

        _alloc_impl() holds such pages aside while it walks the allocator's
        free list, so they sit in neither ``avail_pages`` nor ``full_pages``
        and no block of theirs was ever handed out; no retirement, fence, or
        priority bookkeeping applies. A release failure carries the same
        fatal verdict as free_pages() in _free().
        """
        if not page_ids:
            return
        try:
            self.page_allocator.free_pages(page_ids)
        except Exception as e:
            self._record_native_fatal("free", e)
            raise
        self._avail_physical_pages_cache = None
        self._increment_operation_counter(
            "manager_page_releases_total", len(page_ids))

    def _alloc_page_batch(self, count: int) -> List[InternalPage]:
        growth = self._worker_growth
        if growth is None:
            return self.page_allocator.alloc_pages(count)
        # The native map callback runs synchronously on the calling thread.
        # The preallocator may run concurrently while the GIL is released.
        growth.batch_thread = threading.get_ident()
        try:
            return self.page_allocator.alloc_pages(count)
        finally:
            growth.batch_thread = None

    def _rollback_partial_alloc(self, ret_index: List[int],
                                num_from_reserved: int) -> None:
        """Return partially allocated blocks after a mid-alloc failure.

        The first ``num_from_reserved`` entries of ``ret_index`` came off the
        reservation ledger and are prepended back onto it; the rest came from
        pages and go back through the internal free path (safe to call here:
        the lock is re-entrant). Rollback is part of the failed allocation,
        not a caller-visible free operation, so it must not update the public
        free request or block counters.
        """
        page_blocks = ret_index[num_from_reserved:]
        if page_blocks:
            self._free(page_blocks)
        reserved_blocks = ret_index[:num_from_reserved]
        if reserved_blocks:
            self.reserved_blocks = reserved_blocks + self.reserved_blocks

    def _pick_avail_page(self, remaining_need: int,
                         skip: Iterable[int] = ()) -> InternalPage:
        """Pick the available page this allocation fits into best.

        `avail_pages.popitem()` hands back the most recently touched page, and
        a partially consumed page is re-inserted at the tail, so allocation
        drains one page dry before moving on. That is fine for a single block,
        but a long prefill run then walks whatever partly-filled pages happen
        to sit at the tail and smears itself over many of them. Since a page
        only returns physical memory once every block on it is free, a request
        whose blocks are spread over a dozen pages pins all twelve for as long
        as any one of those blocks survives in the prefix cache.

        Choosing the smallest page that still holds the whole remaining run
        (and the emptiest page when none does, so the next bite is as big as
        possible) keeps a request's blocks together instead.

        This is O(len(avail_pages)) and runs once per page consumed, not per
        block; measured at ~7us for 100 available pages, with no throughput
        change on a 96-way serving workload. Bucketing pages by free-block
        count would make it independent of pool size if that ever matters.

        Pages in `skip` are not considered.
        """
        best_id: Optional[int] = None
        best_free: Optional[int] = None
        fallback_id: Optional[int] = None
        fallback_free = -1
        for page_id, page in self.avail_pages.items():
            if page_id in skip:
                continue
            free = page.num_free_blocks()
            if free >= remaining_need:
                if best_free is None or free < best_free:
                    best_id, best_free = page_id, free
            elif free > fallback_free:
                fallback_id, fallback_free = page_id, free
        chosen = best_id if best_id is not None else fallback_id
        assert chosen is not None, "caller guarantees avail_pages is non-empty"
        return self.avail_pages.pop(chosen)

    def _acquire_block_backing(self, ids: Iterable[int], placement: List[int]) -> bool:
        assert self._block_backing is not None
        try:
            return self._block_backing.acquire(ids, placement=placement)
        except Exception as exc:
            self._lifecycle.mark_failed("additional block backing acquisition failed", exc)
            raise

    @_after_post_init
    @synchronized
    def bind_block_backing(self, backing: BlockBacking) -> None:
        """Bind before the first user allocation. Reserved IDs retain both stores."""
        if (self._block_backing is not None or self.null_block != [0]
                or self._get_num_alloced_blocks() != 1):
            raise ValueError("Additional backing needs an unused pool with a reserved null block")
        self._block_backing = backing
        self.invalidate_physical_capacity()
        if getattr(self, "_defer_prealloc_until_bound", False):
            with self._shutdown_lock:
                if self._shutdown_requested.is_set():
                    raise RuntimeError("Pool shut down before companion backing was bound")
                self.page_allocator.start_prealloc_thread()
                self._defer_prealloc_until_bound = False

    @synchronized
    def _register_page_release_callback(
        self, callback: Callable[[Iterable[int]], None],
    ) -> None:
        """Watch releases without keeping an engine's eviction index alive.

        Callbacks must be bound methods that only mark page ids dirty. They
        run under the manager lock, before release, including partial failures.
        """
        self._page_release_callbacks = tuple(
            ref for ref in self._page_release_callbacks if ref() is not None
        ) + (weakref.WeakMethod(callback),)

    @_after_post_init
    @synchronized
    def free(self, indices: List[int]):
        counters = getattr(self, "_operation_counters", None)
        if counters is not None:
            counters["free_requests_total"] = counters.get("free_requests_total", 0) + 1
        errors_before = getattr(self, "_operation_error_state", (0, None, None))[0]
        try:
            _, had_inconsistency = self._free(indices, track_freed_blocks=True)
            backing = getattr(self, "_block_backing", None)
            if backing is not None:
                if had_inconsistency:
                    raise StateConsistencyError("Cannot retire additional backing after inconsistent free")
                backing.release(indices)
        except Exception as exc:
            if getattr(self, "_block_backing", None) is not None:
                self._lifecycle.mark_failed("paired block release failed", exc)
            if counters is not None:
                counters["free_failures_total"] = counters.get("free_failures_total", 0) + 1
                if getattr(self, "_operation_error_state", (0, None, None))[0] == errors_before:
                    self._record_operation_error("free_failed", "free_errors_total")
            raise

        step_claims = getattr(self, "_step_exact_claims", None)
        if step_claims and not had_inconsistency:
            returned = step_claims.intersection(indices)
            self._step_alloc_blocks -= len(returned)
            step_claims.difference_update(returned)
        if counters is not None:
            name = "free_failures_total" if had_inconsistency else "free_successes_total"
            counters[name] = counters.get(name, 0) + 1

    def _free(self, indices: List[int], *,
              track_freed_blocks: bool = False) -> tuple[int, bool]:
        """Free blocks, optionally recording caller progress rather than rollback."""
        self._wait_post_init()
        counters = getattr(self, "_operation_counters", None) if track_freed_blocks else None

        if len(indices) == 0:
            return 0, False  # Nothing to free
        self._dense_reusable_pages = None

        pins = getattr(self, "permanent_block_ids", None)
        if pins and not pins.isdisjoint(indices):
            raise ValueError("Permanent state pages cannot be freed")

        if SANITY_CHECK:
            for idx in indices:
                if idx in self.reserved_blocks:
                    raise ValueError(f"Freed index {idx} is in "
                                     " reserved_blocks, which is not allowed.")

        idx_dict = self.page_allocator.group_indices_by_page(indices, self.block_mem_size)
        layout = getattr(self, "_cross_page", None)
        crossing_counts: Dict[int, int] = {}
        if layout is not None:
            crossing = [i for i in indices if len(block_pages(i, self.block_mem_size, self.page_size)) == 2]
            if len(set(crossing)) != len(crossing) or not layout.live.issuperset(crossing):
                raise ValueError("Freed cross-page block is not allocated")
            crossing_set = set(crossing)
            for page_id, ids in idx_dict.items():
                whole = [i for i in ids if i not in crossing_set]
                crossing_counts[page_id] = len(ids) - len(whole)
                idx_dict[page_id] = whole
            for i in crossing:
                idx_dict.setdefault(block_pages(i, self.block_mem_size, self.page_size).stop - 1, [])
            layout.live.difference_update(crossing_set)

        # Releases may bypass the engine block pool (reserved blocks, resize,
        # or allocation rollback). Only these pages need their cached eviction
        # eligibility refreshed; never rescan all pinned pages on every trim.
        for ref in self._page_release_callbacks:
            callback = ref()
            if callback is not None:
                callback(idx_dict)

        pages_to_free: List[int] = []
        group = getattr(self, "_priority_reclaim_group", None)
        priority_active = ((group.active if group is not None else getattr(self, "_priority_reclaim_active", False))
                           and not getattr(self, "in_shrink", False))
        allowance = (getattr(self, "_priority_release_allowance", 0)
                     + getattr(self, "_pending_release_pages", 0))
        retained = set(getattr(self, "_priority_retained_ids", ()))
        surplus = []
        freed_blocks = 0
        had_inconsistency = False
        for page_id, idxs in idx_dict.items():
            # Find the page - it must be in either full_pages or avail_pages
            page = None
            if page_id in self.full_pages:
                page = self.full_pages.pop(page_id)
            elif page_id in self.avail_pages:
                page = self.avail_pages.pop(page_id)
            else:
                had_inconsistency = True
                self._record_operation_error(
                    "state_inconsistency",
                    "state_inconsistency_errors_total",
                )
                if SANITY_CHECK:
                    # This is a serious error - the page should exist
                    raise ValueError(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"This indicates a serious state inconsistency.")
                else:
                    logger.error(
                        f"Page {page_id} not found in avail_pages or full_pages. "
                        f"Skipping to avoid crash, but this indicates a serious bug."
                    )
                    continue

            self.num_avail_blocks += len(idxs)
            page.free_batch(idxs)
            logical_count = len(idxs) + crossing_counts.get(page_id, 0)
            if layout is not None or getattr(self, "logical_num_blocks", None) is not None:
                self._logical_allocated_blocks -= logical_count
            freed_blocks += logical_count
            if counters is not None:
                # Later pages, unmap, or deferred resize may still fail.
                counters["freed_blocks_total"] = counters.get("freed_blocks_total", 0) + logical_count

            if page.empty() and (layout is None or not layout.pins(page_id)):
                permitted = (group.claim(self, page_id) if group is not None and priority_active
                             else len(pages_to_free) < allowance)
                if priority_active and not permitted:
                    # Whole-request eviction may empty more pages than the
                    # byte plan permits. Never pass that surplus to native
                    # free_pages: a full reserve unmaps it immediately.
                    retained.add(page_id)
                    surplus.append(page_id)
                    self.avail_pages[page_id] = page
                    continue
                retained.discard(page_id)
                pages_to_free.append(page.page_id)
                if getattr(self, "defer_physical_release", False):
                    self.avail_pages[page_id] = page
                else:
                    self.num_avail_blocks -= page.num_free_blocks()
            elif layout is not None and page.full():
                self.full_pages[page_id] = page
            else:
                self.avail_pages[page_id] = page

        self._priority_retained_ids = retained
        if pages_to_free or surplus:
            if priority_active:
                self._claim_priority_retired_pages(pages_to_free)
            if getattr(self, "defer_physical_release", False):
                self._physical_release_epoch = (
                    getattr(self, "_physical_release_epoch", 0) + 1
                )
                retired_pages = getattr(self, "_retired_pages", None)
                if retired_pages is None:
                    retired_pages = self._retired_pages = []
                retired_pages.append(
                    (self._physical_release_epoch, pages_to_free + surplus)
                )
                fence = getattr(self, "_copy_fence", None)
                if fence is not None:
                    if getattr(self, "_retire_fence", None) is None:
                        self._retire_fence = {}
                    self._retire_fence[self._physical_release_epoch] = fence
            else:
                promised = set(getattr(self, "_priority_retired_ids", ())).intersection(pages_to_free)
                pages_to_free.sort(key=lambda page_id: page_id not in promised)
                try:
                    if promised:
                        retained_count = self.page_allocator._free_pages_with_receipt(pages_to_free)
                    else:
                        self.page_allocator.free_pages(pages_to_free)
                except Exception as e:
                    if group is not None:
                        group.failed = True
                    self._record_native_fatal("free", e)
                    raise
                if promised:
                    self._priority_retired_ids.difference_update(promised)
                    self._priority_reserve_debt = (getattr(self, "_priority_reserve_debt", 0)
                                                   + min(len(promised), retained_count))
                    self._refund_priority_reserve()
                self._avail_physical_pages_cache = None
                self._increment_operation_counter(
                    "manager_page_releases_total", len(pages_to_free))

        self._maybe_finish_shrink()
        return freed_blocks, had_inconsistency

    def _maybe_finish_shrink(self) -> None:
        if self.in_shrink:
            group = getattr(self, "_priority_reclaim_group", None)
            if group is not None:
                group.cancel()
            retained = self._priority_empty_ids()
            if retained:
                # These empty pages still count as native in-use pages. An
                # explicit shrink must not wait for an engine cache owner
                # that no longer owns them. Pins/fences exclude unsafe IDs.
                excess = min(len(retained), self.shrink_excess_pages())
                if excess:
                    self.release_empty_pages(
                        self.page_allocator.get_num_reserved_pages() + excess)
            assert self.target_num_pages is not None
            target_blocks = self.target_num_pages * self.page_size // self.block_mem_size
            get_state = getattr(self.page_allocator, "get_transaction_state", None)
            healthy = get_state is None or get_state()["state"] == "HEALTHY"
            # A late preallocation failure must reach resize()'s native verdict
            # even while live blocks or a physical-release barrier prevent
            # completion. Healthy pending polls do not resize or drop the cache.
            if not healthy or (not getattr(self, "_retired_pages", None)
                               and self._get_num_alloced_blocks() <= target_blocks):
                try:
                    resized = self.page_allocator.resize(
                        self.target_num_pages * self.page_size)
                except QuarantinedResizeError:
                    # Reject the pending limit without blocking healthy pages.
                    self._record_operation_error("resize_failed", "resize_errors_total")
                    self._resize_rejected = True
                    self.in_shrink = False
                    self._dense_reusable_pages = None
                    self.target_num_pages = None
                    control = getattr(self, "_runtime_control", None)
                    if control is not None:
                        control.fail()
                    logger.warning("Deferred resize rejected: pool has quarantined pages")
                except Exception as e:
                    # The lazy-shrink completion unmaps pages, so it can
                    # carry the same fatal verdict as free_pages() above.
                    self._record_native_fatal("free", e)
                    raise
                else:
                    if resized:
                        self._increment_operation_counter("resize_completions_total")
                        self.in_shrink = False
                        self._dense_reusable_pages = None
                        # Exiting shrink: the resize above changed the physical
                        # footprint and this toggle bypasses resize(), so drop the
                        # cached value so available_size() re-reads the driver.
                        self._avail_physical_pages_cache = None
                        self.target_num_pages = None
                        self._refused_shrink_target = None
                        control = getattr(self, "_runtime_control", None)
                        if control is not None:
                            control.acknowledge()
                    else:
                        # A pending shrink may retry many times. Warn once per target.
                        if getattr(self, "_refused_shrink_target", None) != self.target_num_pages:
                            logger.warning(
                                "shrink to %d pages refused by allocator "
                                "(in-use pages above target); keeping shrink pending",
                                self.target_num_pages)
                        self._refused_shrink_target = self.target_num_pages

    @synchronized
    def capture_physical_release_marker(self) -> int:
        """Return the latest page-retirement epoch."""
        return getattr(self, "_physical_release_epoch", 0)

    @synchronized
    def release_retired_pages_through(self, marker: int) -> None:
        """Physically release retired pages up to an acknowledged batch."""
        try:
            self._release_retired_pages_through(marker)
        except Exception:
            self._record_operation_error("deferred_release_failed", "free_errors_total")
            raise

    def _release_retired_pages_through(self, marker: int) -> None:
        pages_to_free: List[int] = []
        still_retired: List[tuple[int, List[int]]] = []
        pins = getattr(self, "_copy_pins", None) or {}
        fence = getattr(self, "_copy_fence", None)
        retire_fence = getattr(self, "_retire_fence", None) or {}
        for epoch, page_ids in getattr(self, "_retired_pages", []):
            if epoch > marker or (
                    fence is not None and retire_fence.get(epoch, -1) >= fence):
                # Not yet past the batch that may use it, or no copy-job build
                # has run since it was retired.
                still_retired.append((epoch, page_ids))
                continue
            held = [page_id for page_id in page_ids if pins.get(page_id)]
            pages_to_free.extend(page_id for page_id in page_ids
                                 if not pins.get(page_id))
            if held:
                still_retired.append((epoch, held))

        ready_to_retire = bool(pages_to_free)
        retained: set[int] = getattr(self, "_priority_retained_ids", set())
        pages_to_free = [page_id for page_id in pages_to_free if page_id not in retained]
        priority_ids: set[int] = getattr(self, "_priority_retired_ids", set())
        promised = priority_ids.intersection(pages_to_free)
        retained_count = 0
        if promised:
            # Native free_pages fills its reserve in input order. Put the
            # promised pages first so any excess request pages need not trim.
            pages_to_free.sort(key=lambda page_id: page_id not in promised)
        if ready_to_retire:
            self._dense_reusable_pages = None
            barrier = getattr(self, "physical_release_barrier", None)
            try:
                if barrier is not None:
                    barrier()
                if pages_to_free:
                    try:
                        if promised:
                            retained_count = self.page_allocator._free_pages_with_receipt(pages_to_free)
                        else:
                            self.page_allocator.free_pages(pages_to_free)
                    except Exception:
                        group = getattr(self, "_priority_reclaim_group", None)
                        if group is not None:
                            group.failed = True
                        raise
            except Exception as e:
                # With deferred release, a fatal unmap verdict surfaces here
                # rather than in free(). Keep the readiness gate in agreement.
                self._record_native_fatal("deferred release", e)
                raise
            self._increment_operation_counter(
                "manager_page_releases_total", len(pages_to_free))
            for page_id in pages_to_free:
                page = self.avail_pages.pop(page_id)
                self.num_avail_blocks -= page.num_free_blocks()
            # Logical retirement does not change physical capacity. Invalidate
            # the cached count only once physical release has succeeded.
            self._avail_physical_pages_cache = None
        self._retired_pages = still_retired
        priority_ids = getattr(self, "_priority_retired_ids", set())
        refunded = priority_ids.intersection(pages_to_free)
        self._priority_retired_ids = priority_ids.difference(refunded)
        self._priority_reserve_debt = (getattr(self, "_priority_reserve_debt", 0)
                                       + min(len(refunded), retained_count))
        self._refund_priority_reserve()
        if refunded:
            self.post_reclaimable_levels()
        if retire_fence:
            live = {epoch for epoch, _ in still_retired}
            self._retire_fence = {epoch: value for epoch, value in retire_fence.items()
                                  if epoch in live}
        self._maybe_finish_shrink()

    @synchronized
    def enable_copy_fence(self) -> None:
        """Hold retired pages for engine KV copies (vLLM CPU offloading).

        A copy job that reads a freed block is created at the latest in the
        first copy-job build after the free, the same bound the engine relies
        on before it reuses the block. From then on the job's pins keep the
        page mapped, so a retired page may be released once a build has
        followed its retirement and no pin is left.
        """
        self.defer_physical_release = True
        for name in ("_copy_pins", "_copy_job_pages", "_retire_fence"):
            if getattr(self, name, None) is None:
                setattr(self, name, {})
        if getattr(self, "_copy_fence", None) is None:
            self._copy_fence = 0

    @synchronized
    def pin_copy_job(self, job: Any, block_ids: Iterable[int]) -> None:
        """Keep the pages under a copy job mapped until unpin_copy_job(job)."""
        if job in self._copy_job_pages:
            return
        indices = [int(block_id) for block_id in block_ids]
        pages = list(self.page_allocator.group_indices_by_page(
            indices, self.block_mem_size)) if indices else []
        if getattr(self, "_cross_page", None) is not None:
            pages = sorted({p for block in indices for p in block_pages(block, self.block_mem_size, self.page_size)})
        for page_id in pages:
            if page_id not in self.avail_pages and page_id not in self.full_pages:
                # The page was handed back already, so the copy would read or
                # write memory that no longer holds this KV.
                raise StateConsistencyError(
                    f"KV copy job {job} uses page {page_id}, which kvcached "
                    "has already released")
        for page_id in pages:
            self._copy_pins[page_id] = self._copy_pins.get(page_id, 0) + 1
        self._copy_job_pages[job] = pages

    @synchronized
    def unpin_copy_job(self, job: Any) -> bool:
        """Release a copy job's pins once the copy has completed on the GPU."""
        pages = self._copy_job_pages.pop(job, None)
        if pages is None:
            return False
        for page_id in pages:
            count = self._copy_pins.get(page_id, 0) - 1
            if count > 0:
                self._copy_pins[page_id] = count
            else:
                self._copy_pins.pop(page_id, None)
        return True

    @synchronized
    def advance_copy_fence(self) -> None:
        """Record that a copy-job build has completed (enable_copy_fence())."""
        fence = getattr(self, "_copy_fence", None)
        if fence is not None:
            self._copy_fence = fence + 1

    @synchronized
    def has_pending_copy_release(self) -> bool:
        """Whether copy pins or the fence still hold pages back."""
        return bool(getattr(self, "_copy_job_pages", None)) or (
            getattr(self, "_copy_fence", None) is not None
            and bool(getattr(self, "_retired_pages", None)))

    @_after_post_init
    @synchronized
    def try_to_reserve(self, need_size: int, packed: bool = False) -> bool:
        """Set aside blocks that the next allocation takes first.

        ``packed`` places them as ``alloc_packed`` would, for a caller whose
        next allocation is an ``alloc_packed`` call.
        """
        self._wait_post_init()
        if self.available_size() < need_size:
            return False
        reserved = (self.alloc_packed(need_size) if packed
                    else self.alloc(need_size))
        if reserved is None:
            logger.warning("Failed to reserve blocks.")
            return False
        self.reserved_blocks.extend(reserved)
        self._dense_reusable_pages = None
        return True

    @synchronized
    def take_step_alloc_blocks(self, *, track_exact: bool = False) -> int:
        """Blocks allocated since the last call, and restart the count.

        Engines call it at each scheduling step's boundary. Blocks handed out
        from ``try_to_reserve()``'s reservation count once, when reserved.
        """
        # DSV4 can return an exact claim when another backing or TP rank misses.
        # Only cancel IDs freshly charged in this round, never an older reservation.
        self._step_exact_claims: Optional[set[int]] = set() if track_exact else None
        taken = getattr(self, "_step_alloc_blocks", 0)
        self._step_alloc_blocks = 0
        return taken

    @synchronized
    def demand_pages(self, need_blocks: int, *, include_reserves: bool = True) -> int:
        """Pages that ``need_blocks`` more blocks would have to map.

        Free blocks in mapped pages, reserved blocks and pre-mapped pages need
        no grant, so only the rest counts. Engines pass a step's need (what it
        allocated plus what did not fit), so the demand is that need as a
        forecast of the next step, beyond what the pool still holds free.
        Evictable prefix cache is not subtracted: lower priorities' empty
        pages and cache go before the instance's own cache (#585).
        """
        blocks_per_page = InternalPage.get_num_blocks(self.page_size,
                                                      self.block_mem_size)
        if need_blocks <= 0 or blocks_per_page <= 0:
            return 0
        layout = getattr(self, "_cross_page", None)
        if layout is not None:
            reserves = max(0, self.page_allocator.get_num_reserved_pages()
                           - getattr(self, "_priority_reserve_debt", 0)) if include_reserves else 0
            return layout.demand(self, need_blocks, reserves)
        missing = need_blocks - self._backed_blocks(include_reserves)
        return -(-missing // blocks_per_page) if missing > 0 else 0

    @synchronized
    def backed_blocks(self) -> int:
        """Free blocks that need no new physical grant, for uniform pages."""
        return self._backed_blocks(not self.in_shrink)

    def _backed_blocks(self, include_reserves: bool) -> int:
        reusable = self.num_avail_blocks + len(self.reserved_blocks)
        for page_id in self._unreusable_page_ids():
            page = self.avail_pages.get(page_id)
            if page is not None:
                reusable -= page.num_free_blocks()
        if include_reserves:
            reserved = max(0, self.page_allocator.get_num_reserved_pages()
                           - getattr(self, "_priority_reserve_debt", 0))
            reusable += reserved * InternalPage.get_num_blocks(self.page_size, self.block_mem_size)
        return reusable

    @synchronized
    def dense_demand_pages(self, missing: int) -> int:
        """Dense placement already discounted the mapped pages at the required IDs."""
        if missing <= 0:
            return 0
        try:
            reserved = self.page_allocator.get_num_reserved_pages()
        except Exception as e:
            self._record_native_fatal("dense_demand_pages", e)
            raise
        return max(0, missing - max(0, reserved - getattr(self, "_priority_reserve_debt", 0)))

    def _worker_control(self) -> Any:
        """The runtime control whose sources are worker ledgers, if any."""
        control = getattr(self, "_runtime_control", None)
        return control if control is not None and control.worker_ipc else None

    def post_demand(self, pages: int, *, extra_bytes: int = 0) -> None:
        """Post the instance's demand on each of its GPUs; 0 clears it.

        Writes only when the level changes. When workers map the pages (TP or
        PP > 1), the level goes to each worker's ledger in that ledger's page
        size, which differs between pipeline stages. A sibling pool's growth
        is already in bytes and must not be rounded to this pool's page size.
        """
        pages = max(0, int(pages))
        extra_bytes = max(0, int(extra_bytes))
        if (pages, extra_bytes) == getattr(self, "_posted_demand", (0, 0)):
            return
        if self.world_size > 1 or getattr(self, "_uses_worker_ipc", False):
            control = self._worker_control()
            if control is None:
                return  # workers are not registered yet
            from kvcached import _C  # type: ignore[attr-defined]

            for source, state in zip(control.sources, control.poll()):
                _C.publish_instance_demand(source["gpu"], source["instance"],
                                           source["generation"],
                                           pages * state["page_bundle_bytes"] + extra_bytes)
        else:
            from kvcached.vmm_ops import set_kv_demand

            set_kv_demand(pages * self._memory_limit_page_bundle_bytes() + extra_bytes,
                          self.group_id)
        self._posted_demand = (pages, extra_bytes)

    _RECLAIM_TIERS = ("empty", "cache", "running")

    @synchronized
    def _register_cache_owner(self, count_pages: Callable[[], int],
                              evict_pages: Callable[[int], int]) -> None:
        """Register a prefix cache that higher priorities can reclaim (#585).

        ``count_pages()`` returns how many whole pages the cache could free
        and ``evict_pages(n)`` frees up to ``n`` of them, returning how many.
        Both must be bound methods; they run on the engine thread under the
        manager lock.
        """
        self._cache_owners = tuple(
            pair for pair in self._cache_owners
            if pair[0]() is not None and pair[1]() is not None
        ) + ((weakref.WeakMethod(count_pages), weakref.WeakMethod(evict_pages)),)

    def _live_cache_owners(self) -> List[tuple]:
        owners = []
        for count_ref, evict_ref in self._cache_owners:
            count, evict = count_ref(), evict_ref()
            if count is not None and evict is not None:
                owners.append((count, evict))
        return owners

    def post_reclaimable(self, empty_pages: int, cache_pages: int,
                         releasing_pages: int) -> None:
        """Post what this instance can release on each GPU, by tier (#585).

        Writes only when a level changes, in each ledger's page size as
        post_demand() does.
        """
        group = getattr(self, "_priority_reclaim_group", None)
        if group is not None:
            group.publish()
            return
        levels = tuple(max(0, int(v)) for v in (empty_pages, cache_pages, releasing_pages))
        if levels == getattr(self, "_posted_reclaimable", (0, 0, 0)):
            return
        if getattr(self, "world_size", 1) > 1 or getattr(self, "_uses_worker_ipc", False):
            control = self._worker_control()
            if control is None:
                return  # workers are not registered yet
            from kvcached import _C  # type: ignore[attr-defined]

            for source, state in zip(control.sources, control.poll()):
                bundle = state["page_bundle_bytes"]
                _C.publish_instance_reclaimable(
                    source["gpu"], source["instance"], source["generation"],
                    *(level * bundle for level in levels))
        else:
            from kvcached.vmm_ops import set_kv_reclaimable

            bundle = self._memory_limit_page_bundle_bytes()
            set_kv_reclaimable(*(level * bundle for level in levels), self.group_id)
        self._posted_reclaimable = levels

    @synchronized
    def note_pending_release(self, pages: int) -> None:
        """Reserve this step's allowance for its engine-deferred block batches."""
        allowance = getattr(self, "_priority_release_allowance", 0)
        promised = min(allowance, max(0, int(pages)))
        self._priority_release_allowance = allowance - promised
        self._pending_release_pages = getattr(self, "_pending_release_pages", 0) + promised
        # Even after another free consumes the promise, the deferred request's
        # surplus must stay protected until its own batch has drained.
        self._priority_deferred_active = True

    @synchronized
    def reconcile_pending_release(self, active: bool) -> None:
        self._priority_deferred_active = active
        if not active:
            self._pending_release_pages = 0

    @synchronized
    def post_reclaimable_levels(self) -> None:
        """Post this pool's pre-mapped pages, reclaimable cache and retired
        pages (released, not yet unmapped). Engine thread only."""
        self.post_reclaimable(*self._reclaimable_levels())

    def _reclaimable_levels(self) -> tuple[int, int, int]:
        empty = self.page_allocator.get_num_reserved_pages() + len(self._priority_empty_ids())
        releasing = (len(getattr(self, "_priority_retired_ids", ()))
                     + getattr(self, "_priority_reserve_debt", 0)
                     + getattr(self, "_pending_release_pages", 0))
        empty = max(0, empty - getattr(self, "_priority_reserve_debt", 0))
        cache = sum(count() for count, _ in self._live_cache_owners())
        return empty, cache, releasing

    def reclaim_plan_pages(self) -> Dict[str, int]:
        """Pages to release now for higher priorities' headroom and demand, by tier.

        Under TP each GPU's ledger plans in its own page size; the largest
        ask wins, since every page spans all of them.
        """
        plan = dict.fromkeys(self._RECLAIM_TIERS, 0)
        if getattr(self, "world_size", 1) > 1 or getattr(self, "_uses_worker_ipc", False):
            control = self._worker_control()
            states = control.poll(force=True) if control is not None else ()
        else:
            try:
                from kvcached.vmm_ops import kv_reclaim
            except ImportError:  # an extension built without it
                return plan
            raw = kv_reclaim(self.group_id)
            states = ({"page_bundle_bytes": self._memory_limit_page_bundle_bytes(),
                       "reclaim_limit_bytes": raw["limit_bytes"],
                       **{f"reclaim_{tier}_bytes": raw[f"{tier}_bytes"]
                          for tier in self._RECLAIM_TIERS}},)
        limits = []
        for state in states:
            bundle = state["page_bundle_bytes"]
            if not bundle:
                continue
            limits.append(int(state["reclaim_limit_bytes"]) // bundle)
            for tier in self._RECLAIM_TIERS:
                pages = -(-int(state.get(f"reclaim_{tier}_bytes", 0)) // bundle)
                plan[tier] = max(plan[tier], pages)
        # A page spans every worker. Ceil each ask, but never release more
        # whole pages than ANY worker can spare above its floor. The limit
        # applies to the sum of tiers, not separately to each tier.
        left = min(limits, default=0)
        for tier in self._RECLAIM_TIERS:
            plan[tier] = min(plan[tier], left)
            left -= plan[tier]
        return plan

    def _priority_empty_ids(self) -> list[int]:
        retiring = self._retiring_page_ids()
        layout = getattr(self, "_cross_page", None)
        return [page_id for page_id in getattr(self, "_priority_retained_ids", ())
                if page_id not in retiring and page_id in self.avail_pages
                and self.avail_pages[page_id].empty()
                and (layout is None or not layout.pins(page_id))]

    @synchronized
    def occupied_pages(self) -> int:
        """Mapped pages that still hold blocks or wait to be reused.

        Pages retired for a deferred physical release count as released.
        """
        retiring = sum(len(ids) for _, ids in getattr(self, "_retired_pages", None) or ())
        return len(self.full_pages) + len(self.avail_pages) - retiring

    @synchronized
    def evict_cache_pages(self, pages: int) -> int:
        """Evict up to ``pages`` whole pages of prefix cache; returns how many."""
        left = pages
        for _, evict in self._live_cache_owners():
            if left <= 0:
                break
            left -= max(0, int(evict(left)))
        return pages - max(0, left)

    @synchronized
    def release_empty_pages(self, max_pages: int) -> int:
        """Unmap up to ``max_pages`` pre-mapped pages; returns how many."""
        if max_pages <= 0:
            return 0
        try:
            to_trim = min(max_pages, self.page_allocator.get_num_reserved_pages())
            self._priority_reserve_debt = getattr(self, "_priority_reserve_debt", 0) + to_trim
            released = int(self.page_allocator.trim(to_trim)) if to_trim else 0
            self._priority_reserve_debt -= released
            # Surplus pages kept above min live in the Python pool, not the
            # native reserve. Only already-barrier-safe empty pages qualify.
            page_ids = self._priority_empty_ids()[:max_pages - released]
            if page_ids:
                landed = self.page_allocator._free_pages_with_receipt(page_ids)
                self._dense_reusable_pages = None
                for page_id in page_ids:
                    page = self.avail_pages.pop(page_id)
                    self.num_avail_blocks -= page.num_free_blocks()
                    self._priority_retained_ids.discard(page_id)
                released += len(page_ids) - landed
                # Record the reserve obligation before trim can throw.
                self._priority_reserve_debt = getattr(self, "_priority_reserve_debt", 0) + landed
                trimmed = int(self.page_allocator.trim(landed)) if landed else 0
                self._priority_reserve_debt -= trimmed
                released += trimmed
        except Exception as e:
            self._record_native_fatal("trim", e)
            raise
        self._avail_physical_pages_cache = None
        return released

    def _claim_priority_retired_pages(self, page_ids: Iterable[int]) -> None:
        group = getattr(self, "_priority_reclaim_group", None)
        if group is not None:
            if group.active:
                for page_id in page_ids:
                    group.claim(self, page_id)
            return
        pending = getattr(self, "_pending_release_pages", 0)
        allowance = getattr(self, "_priority_release_allowance", 0) + pending
        claimed = set(getattr(self, "_priority_retired_ids", ()))
        for page_id in page_ids:
            if allowance <= 0:
                break
            if page_id not in claimed:
                claimed.add(page_id)
                self._dense_reusable_pages = None
                retained = getattr(self, "_priority_retained_ids", None)
                if retained is not None:
                    retained.discard(page_id)
                allowance -= 1
                pending = max(0, pending - 1)
        self._priority_retired_ids = claimed
        self._pending_release_pages = pending
        self._priority_release_allowance = allowance - pending

    def _refund_priority_reserve(self) -> None:
        debt = getattr(self, "_priority_reserve_debt", 0)
        if not debt:
            return
        try:
            released = int(self.page_allocator.trim(debt))
        except Exception as e:
            self._record_native_fatal("trim", e)
            raise
        self._avail_physical_pages_cache = None
        self._priority_reserve_debt = debt - released
        self.post_reclaimable_levels()
        if self._priority_reserve_debt:
            raise RuntimeError("priority release is still awaiting physical refund")

    @_after_post_init
    @synchronized
    def reclaim_for_priority(self) -> int:
        """Release what higher priorities' headroom and demand ask of this pool (#585).

        Empty pre-mapped pages go first, then whole pages of prefix cache;
        pages that eviction puts back on the reserve are unmapped too. Engine
        thread only. Returns the pages still asked of running requests, which
        only the engine can preempt.
        """
        self._wait_post_init()
        group = getattr(self, "_priority_reclaim_group", None)
        if group is not None:
            return group.reclaim()
        self._refund_priority_reserve()
        self.post_reclaimable_levels()
        plan = self.reclaim_plan_pages()
        # Unfulfilled asks may change each step. Retired pages already promised
        # to peers remain guarded until their actual native trim/refund.
        self._priority_reclaim_active = (any(plan.values())
                                         or getattr(self, "_priority_deferred_active", False))
        self._priority_release_allowance = plan["cache"] + plan["running"]
        self._claim_priority_retired_pages(self._retiring_page_ids())
        if not plan["empty"] and not plan["cache"]:
            self.post_reclaimable_levels()
            return min(plan["running"], self._priority_release_allowance)
        # Existing retirements already consume part of this step's release ask.
        self.evict_cache_pages(min(plan["cache"], self._priority_release_allowance))
        self.release_empty_pages(plan["empty"])
        self._increment_operation_counter("priority_reclaims_total")
        self.post_reclaimable_levels()
        return min(plan["running"], self._priority_release_allowance)

    def free_reserved(self):
        if self.reserved_blocks:
            # Detach first: once off the ledger the blocks are ordinary
            # blocks, so free()'s sanity check (which forbids freeing a
            # block that is still reserved) correctly stays quiet. Freeing
            # before detaching trips that check under KVCACHED_SANITY_CHECK.
            blocks, self.reserved_blocks = self.reserved_blocks, []
            self._dense_reusable_pages = None
            self.free(blocks)

    def _apply_resize_target(self) -> None:
        control = getattr(self, "_runtime_control", None)
        if control is not None:
            control.apply()

    @_after_post_init
    @synchronized
    def apply_resize_target(self) -> None:
        """Apply the limit published through the shared segment (kvctl).

        alloc() applies it as well, so an engine only needs this while idle.
        """
        self._wait_post_init()
        self._apply_resize_target()

    @_after_post_init
    @synchronized
    def reclaim_for_shrink(self) -> None:
        """Evict cached pages a pending shrink waits for. Engine thread only.

        resize() and set_memory_limit() only record a shrink: a controller
        may call them from its own thread, and only the engine thread may
        change the caches that own those pages. alloc() reclaims as well, so
        an engine only needs this while idle.
        """
        self._wait_post_init()
        if self.in_shrink:
            self._reclaim_for_shrink()

    @synchronized
    def _register_shrink_reclaimer(self, callback: Callable[[], None]) -> None:
        """Register a cache owner that can evict pages for a pending shrink.

        Callbacks must be bound methods. They run under the manager lock on
        the engine thread, from alloc() and reclaim_for_shrink() while a
        shrink is pending, and should evict whole pages until
        shrink_excess_pages() is 0 or nothing more can be evicted.
        """
        self._shrink_reclaimers = tuple(
            ref for ref in self._shrink_reclaimers if ref() is not None
        ) + (weakref.WeakMethod(callback),)

    def _reclaim_for_shrink(self) -> None:
        if self._reclaiming_for_shrink:
            return
        self._reclaiming_for_shrink = True
        try:
            if self._priority_empty_ids():
                # Consume already-empty pages before asking an engine to evict
                # useful prefixes. The remaining excess then reflects live KV.
                self._maybe_finish_shrink()
            for ref in self._shrink_reclaimers:
                callback = ref()
                if callback is not None and self.in_shrink:
                    callback()
            # resize() may have released the last reserved blocks before it
            # entered shrink. Complete that target on the engine thread even
            # when there are no cache owners left to free anything. Retired
            # pages still wait for their existing physical-release barrier.
            self._maybe_finish_shrink()
        finally:
            self._reclaiming_for_shrink = False

    @synchronized
    def shrink_excess_pages(self) -> int:
        """Return how many more pages must empty before a pending shrink ends.

        Retired pages are already empty and only wait for physical release.
        """
        if not self.in_shrink or self.target_num_pages is None:
            return 0
        retiring = sum(len(ids) for _, ids in getattr(self, "_retired_pages", []))
        occupied = len(self.full_pages) + len(self.avail_pages) - retiring
        return max(0, occupied - self.target_num_pages)

    @property
    def target_num_blocks(self) -> Optional[int]:
        """Block equivalent for diagnostics; shrink execution uses whole pages."""
        target_pages = getattr(self, "target_num_pages", None)
        if target_pages is None:
            return None
        return target_pages * self.page_size // self.block_mem_size

    def _unreusable_page_ids(self) -> frozenset:
        if getattr(self, "in_shrink", False):
            return self._retiring_page_ids()
        return (frozenset(getattr(self, "_priority_retired_ids", ()))
                | (self._retiring_page_ids()
                   & frozenset(getattr(self, "_priority_retained_ids", ()))))

    def _retiring_page_ids(self) -> frozenset:
        return frozenset(
            page_id for _, page_ids in getattr(self, "_retired_pages", [])
            for page_id in page_ids)

    @_after_post_init
    @synchronized
    def resize(self, new_mem_size: int):
        self._increment_operation_counter("resize_requests_total")
        try:
            # A watcher value already visible at API entry is older than this
            # target, even if the engine has not applied it yet. Commit the
            # snapshot only after a successful (possibly deferred) resize.
            observed_target = self.page_allocator.get_resize_target()
            resized = self._resize(new_mem_size)
        except Exception:
            self._record_operation_error(
                "resize_failed",
                "resize_errors_total",
            )
            raise

        if resized:
            self._increment_operation_counter("resize_successes_total")
        else:
            self._increment_operation_counter("resize_deferred_total")
        # The latest published target wins: the retained kvctl quota is not
        # applied again over this one. _apply_resize_target() marks the quota
        # as the latest when it is the caller.
        self._kvctl_target = observed_target
        self._kvctl_target_is_latest = False
        return resized

    def _resize(self, new_mem_size: int):
        """
        Reset the limit of the K or V tensor in one layer.
        new_mem_size: the memory size of the K or V tensor in one layer
        """
        self._wait_post_init()
        # resize() changes the physical footprint (and may toggle in_shrink);
        # drop the cached avail-physical-pages so the next available_size()
        # re-reads the driver instead of serving pre-resize data.
        self._avail_physical_pages_cache = None
        self._dense_reusable_pages = None
        assert new_mem_size >= 0, "new_mem_size must be non-negative"
        # A kvctl quota can exceed the startup size, but the KV tensors only
        # reserve mem_size, so the pool cannot grow past it.
        new_mem_size = min(new_mem_size, self.mem_size)
        # The permanent null block pins one page. Keep the control limit
        # unchanged, but give the allocator a reachable physical target so
        # it reclaims every other page before background preallocation resumes.
        minimum_pages = int(getattr(self, "null_block", None) is not None) + len(getattr(self, "permanent_block_ids", ()))
        target_pages = max(minimum_pages,
                           new_mem_size // self.page_size)
        try:
            resized = self.page_allocator.resize(target_pages * self.page_size)
        except QuarantinedResizeError:
            if self.in_shrink:
                self.in_shrink = False
                self.target_num_pages = None
                self._resize_rejected = True
            raise
        except Exception as e:
            # resize() unmaps reclaimed pages, so the fatal verdict can
            # propagate here too.
            self._record_native_fatal("resize", e)
            raise
        self._resize_rejected = False
        self._rejected_resize_target = None
        if resized:
            if self.in_shrink:
                self.in_shrink = False
                self.target_num_pages = None
            return True  # Successfully resized.
        # Failed to resize due to too many in-use blocks. Free any
        # outstanding reserved blocks before entering the lazy shrink wait.
        # NOTE: we can support resizing with reserved blocks, but we want to
        # enforce this check for now to ensure correctness.
        self.free_reserved()
        assert (len(self.reserved_blocks) == 0
                ), "Reserved blocks must be freed before resizing."
        self.in_shrink = True
        self.target_num_pages = target_pages
        return False

    @_after_post_init
    @synchronized
    def trim(self) -> None:
        self._increment_operation_counter("trim_requests_total")
        try:
            self._trim()
        except Exception:
            self._record_operation_error(
                "trim_failed",
                "trim_errors_total",
            )
            raise
        self._increment_operation_counter("trim_successes_total")

    def _trim(self) -> None:
        """
        Trim the reserved pages to free up physical memory.
        """
        self._wait_post_init()
        try:
            self.page_allocator.trim()
        except Exception as e:
            self._record_native_fatal("trim", e)
            raise
        # trim() unmaps reserved pages, returning them to the driver free
        # pool; drop the cached count so available_size() re-reads instead
        # of serving a pre-trim value for one TTL window. free() invalidates
        # for the same grow-direction mutation, so trim() does too.
        self._avail_physical_pages_cache = None

    def set_memory_limit(self, limit_bytes: int, *, revision=None, generations=None):
        """Publish an instance-per-GPU limit through the common native authority."""
        from kvcached.control import set_instance_memory_limit

        if not isinstance(limit_bytes, int) or not 0 <= limit_bytes <= (1 << 64) - 1:
            raise ValueError("limit_bytes must be a uint64 byte count")
        if getattr(self, "_runtime_control", None) is None:
            raise RuntimeError("runtime control is unavailable before engine initialization")
        return set_instance_memory_limit(limit_bytes, revision=revision,
                                         generations=generations,
                                         instance_name=self._control_instance_name())

    def _control_instance_name(self) -> str:
        runtime = getattr(self, "_runtime_control", None)
        if runtime is None:
            raise RuntimeError("runtime control is unavailable before engine initialization")
        names = {source["instance"] for source in runtime.sources}
        if len(names) != 1:
            raise RuntimeError("runtime control sources disagree on instance identity")
        return names.pop()

    def _memory_limit_page_bundle_bytes(self) -> int:
        return self.page_size * self.num_layers * self.num_kv_buffers

    def memory_limit_state(self) -> Dict[str, Any]:
        """Read instance-wide control state from the native ledger."""
        from kvcached.control import get_instance_memory_limit

        return get_instance_memory_limit(self._control_instance_name())

    @synchronized
    def available_size(self) -> int:
        avail_blocks = self.num_avail_blocks + len(self.reserved_blocks)
        layout = getattr(self, "_cross_page", None)
        if self.in_shrink or self._unreusable_page_ids():
            # alloc() does not reuse pages retired for a pending shrink or a
            # higher priority.
            for page_id in self._unreusable_page_ids():
                page = self.avail_pages.get(page_id)
                if page is not None:
                    avail_blocks -= page.num_free_blocks()
        # Every native capacity read can observe a background-preallocation
        # failure, including one that races after the first read.
        try:
            virtual_free_pages = self.page_allocator.get_num_free_pages()
            if self.in_shrink:
                blocks_from_free_pages = 0
                if layout is not None:
                    avail_blocks = len(self.reserved_blocks) + sum(len(s) for s in layout.resident(self))
            else:
                physical_free_pages = self._get_cached_avail_physical_pages()
                backing = getattr(self, "_block_backing", None)
                if backing is not None and (idle_bytes := backing.idle_bytes()):
                    room = self._avail_physical_bytes + idle_bytes
                    physical_free_pages = max(physical_free_pages, room // self._memory_limit_page_bundle_bytes())
                if layout is not None:
                    avail_blocks = len(self.reserved_blocks)
                    mapped = len(self.avail_pages) + len(self.full_pages)
                    if (virtual_free_pages + mapped == self.mem_size // self.page_size
                            and physical_free_pages + self.page_allocator.get_num_reserved_pages() >= virtual_free_pages
                            and not self._unreusable_page_ids()):
                        blocks_from_free_pages = layout.limit - self._logical_allocated_blocks
                    else:
                        budget = min(virtual_free_pages, physical_free_pages + self.page_allocator.get_num_reserved_pages())
                        blocks_from_free_pages = (sum(map(len, layout.resident(self)))
                                                  + layout.growth_capacity(self, budget))
                elif (
                    self.page_size % self.block_mem_size == 0
                    and (
                        getattr(self, "max_block_id", None) is None
                        or (self.max_block_id * self.block_mem_size) % self.page_size == 0
                    )
                ):
                    free_pages = min(
                        virtual_free_pages,
                        physical_free_pages
                        + self.page_allocator.get_num_reserved_pages())
                    blocks_from_free_pages = free_pages * InternalPage.get_num_blocks(
                        self.page_size, self.block_mem_size)
                else:
                    # The actual capacity depends on page ID. The native
                    # snapshot follows alloc_page(): backed reserved pages
                    # first, then affordable pages from its free list.
                    max_block_id = getattr(self, "max_block_id", None)
                    if max_block_id is None:
                        blocks_from_free_pages = (
                            self.page_allocator.get_allocatable_block_capacity(
                                self.block_mem_size, physical_free_pages))
                    else:
                        blocks_from_free_pages = (
                            self.page_allocator.get_allocatable_block_capacity(
                                self.block_mem_size, physical_free_pages,
                                max_block_id))
        except Exception as e:
            # This check precedes _alloc()'s alloc_page() classification.
            self._record_native_fatal("available_size", e)
            raise
        available = avail_blocks + blocks_from_free_pages
        logical_num_blocks = getattr(self, "logical_num_blocks", None)
        if logical_num_blocks is not None:
            # Reserved blocks have left their pages but remain available for
            # the next alloc(), just as in the physical capacity above.
            logical_available = max(
                0, logical_num_blocks - self._logical_allocated_blocks
                + len(self.reserved_blocks)
            )
            available = min(available, logical_available)
        backing = getattr(self, "_block_backing", None)
        if backing is not None and self.null_block is not None:
            available = min(available, len(self.reserved_blocks) + backing.available_size())
        return available

    @synchronized
    def dense_page_availability(self) -> tuple[int, frozenset[int], int]:
        """Exact-ID capacity for the one-block-per-page dense DSA pool."""
        retained = self._dense_reusable_pages
        if retained is None:
            retained = (frozenset(self.avail_pages) | frozenset(self.reserved_blocks)) - self._unreusable_page_ids()
            self._dense_reusable_pages = retained
        try:
            virtual = self.page_allocator.get_num_free_pages()
            fresh = 0 if self.in_shrink else min(
                virtual, self._get_cached_avail_physical_pages() + self.page_allocator.get_num_reserved_pages())
        except Exception as e:
            self._record_native_fatal("available_size", e)
            raise
        total = max(0, fresh) + len(retained)
        logical = getattr(self, "logical_num_blocks", None)
        if logical is not None:
            total = min(total, max(0, logical - self._logical_allocated_blocks + len(self.reserved_blocks)))
        return min(total, max(0, fresh)), retained, total

    @synchronized
    def quarantined_exact_pages(self) -> set[int]:
        """Read permanent exact-ID failures only after an unsuccessful claim."""
        return set(self.page_allocator.get_transaction_state()["quarantined_page_ids"])

    @synchronized
    def invalidate_physical_capacity(self) -> None:
        """A sibling pool changed the driver headroom during this admission."""
        self._avail_physical_pages_cache = None

    @synchronized
    def physical_headroom_bytes(self) -> int:
        """Preserve the byte remainder when sibling pools grow in different units."""
        if not hasattr(self, "_avail_physical_bytes"):
            # A cached page count has lost its remainder. From here on, keep
            # both units from the same native query, as for dense backing.
            self._avail_physical_pages_cache = None
            self._avail_physical_bytes = 0
        self._get_cached_avail_physical_pages()
        return max(0, self._avail_physical_bytes)

    def _get_cached_avail_physical_pages(self) -> int:
        """Return get_avail_physical_pages(), TTL-cached for available_size().

        The underlying call fires cudaMemGetInfo (csrc/page_allocator.cpp:481)
        on every available_size(), which runs per alloc
        (kvcached/integration/vllm/patches.py:792) and per scheduler step
        (:927); the TTL window collapses those to one driver read. The cache
        is invalidated after every physical-pool mutation the manager drives
        -- alloc mapping a page, free(), resize(), trim(), and clear() --
        plus the in_shrink completion toggle, so a mutation is never served
        stale physical-free data. The TTL window also bounds two same-process
        sources the manager cannot invalidate: the C++ prealloc thread mapping
        reserved pages in the background (a stale avail plus live reserved
        double-counts them for up to one window), and a sibling pool in a
        multi-manager process whose invalidation does not reach this cache;
        both are absorbed by the alloc_page miss path the way cross-process
        races already are.
        get_num_free_pages() and get_num_reserved_pages() stay uncached (cheap
        / atomic). Called under available_size()'s @synchronized lock, so the
        cache read/write here is already serialized.
        """
        now = time.monotonic()
        cached = self._avail_physical_pages_cache
        growth = self._worker_growth
        refresh = False
        retry_limit = None
        if (growth is not None and growth.missed_at is not None
                and getattr(self, "_cross_page", None) is None
                and getattr(self, "_block_backing", None) is None):
            # Refresh both forecasts on a confirmed worker miss.
            refresh = now - growth.last_poll >= _MISSED_GROWTH_POLL_S
            if refresh:
                growth.last_poll = now
            elif growth.missed_at > growth.last_poll:
                # Until the next poll, smaller maps can still fit. Only
                # fresh offsets were rejected, not any reused reserves.
                retry_limit = growth.missed_pages - 1

        if retry_limit == 0:
            result = 0
        elif (not refresh and cached is not None
              and now - self._avail_physical_pages_ts < _AVAIL_PHYSICAL_PAGES_TTL_S):
            result = cached
        else:
            result = self._read_physical_capacity(now, refresh)
        if retry_limit is not None:
            if hasattr(self, "_avail_physical_bytes"):
                self._avail_physical_bytes = min(
                    self._avail_physical_bytes, retry_limit * self._memory_limit_page_bundle_bytes())
            return min(result, retry_limit)
        return result

    def _read_physical_capacity(self, now: float, refresh: bool) -> int:
        # Resize may invalidate the driver estimate between available_size()
        # and alloc(). In that case reuse the most recent ledger sample.
        control = self._worker_control()
        states: tuple[dict, ...] = ()
        if control is not None:
            states = control.poll(force=True) if refresh else control.poll()
        # Each rank reports net ledger room in its own PP stage geometry.
        # Do not issue a driver query while a worker cannot grant one page.
        room = min((s["available_bytes"] // s["page_bundle_bytes"]
                    for s in states if s["page_bundle_bytes"]), default=None)
        if getattr(self, "_block_backing", None) is not None:
            self._avail_physical_bytes = self.page_allocator.get_avail_physical_bytes()
            result = max(0, self._avail_physical_bytes) // self._memory_limit_page_bundle_bytes()
        elif hasattr(self, "_avail_physical_bytes"):
            # A sibling pool can use a remainder smaller than this pool's page.
            byte_room = min((s["available_bytes"] for s in states if s["page_bundle_bytes"]), default=None)
            available = 0 if byte_room == 0 else self.page_allocator.get_avail_physical_bytes()
            self._avail_physical_bytes = available if byte_room is None else min(available, byte_room)
            result = max(0, self._avail_physical_bytes) // self._memory_limit_page_bundle_bytes()
        else:
            result = 0 if room == 0 else self.page_allocator.get_avail_physical_pages()
        if room is not None:
            result = min(result, room)
        self._avail_physical_pages_cache = result
        self._avail_physical_pages_ts = now
        return result

    @synchronized
    def get_page_occupancy(self, page_ids: List[int]) -> Dict[int, int]:
        """Return the number of allocated blocks on each of `page_ids`.

        A page only returns physical memory once every block on it is freed, so
        callers choosing which blocks to evict need to know how many blocks a
        page still holds. Page ids the manager does not track report 0.
        """
        occupancy: Dict[int, int] = {}
        for page_id in page_ids:
            if page_id in self.full_pages:
                page = self.full_pages[page_id]
            elif page_id in self.avail_pages:
                page = self.avail_pages[page_id]
            else:
                occupancy[page_id] = 0
                continue
            # InternalPage accounts for whole slots. Each live crossing
            # separately pins both of the pages that contain its bytes.
            capacity = _page_capacity(
                page_id, self.page_size, self.block_mem_size,
                max_block_id=getattr(self, "max_block_id", None))
            occupancy[page_id] = capacity - page.num_free_blocks()
            if (layout := getattr(self, "_cross_page", None)) is not None:
                occupancy[page_id] += layout.pins(page_id)
        return occupancy

    @synchronized
    def get_mapped_memory_size(self, unit='bytes') -> float:
        """Get memory usage in specified unit (bytes, kb, mb, gb)."""
        memory_bytes = (self.page_allocator.get_num_inuse_pages() *
                        self.num_layers * self.page_size *
                        self.num_kv_buffers)

        if unit == 'bytes':
            return memory_bytes
        elif unit == 'kb':
            return memory_bytes / 1024
        elif unit == 'mb':
            return memory_bytes / (1024**2)
        elif unit == 'gb':
            return memory_bytes / (1024**3)
        else:
            raise ValueError(f"Unknown unit: {unit}")

    @property
    def pool_name(self) -> Optional[str]:
        """Return the stable name assigned when this pool was created."""
        return self._pool_name

    @synchronized
    def observability_snapshot(self, *, integration=None):
        """Return a read-only snapshot of this KV cache pool."""
        from kvcached.observability import build_kv_cache_pool_snapshot
        return build_kv_cache_pool_snapshot(
            self,
            integration=integration,
        )

    @synchronized
    def observability_snapshot_dict(self, *, integration=None):
        """Return a JSON-serializable read-only snapshot of this KV cache pool."""
        return self.observability_snapshot(
            integration=integration,
        ).to_dict()

    def shutdown(self) -> bool:
        """Release the state this pool keeps outside the process.

        Stop background users, then close the native control usage reference.
        Process exit also releases usage; removing the file is a CLI operation.
        Return False if a step needs another attempt.
        Successful steps are not repeated and a replacement file is preserved.
        """
        with self._shutdown_lock:
            if self._shut_down:
                return True
            self._shutdown_requested.set()
            # Initialization may still be polling worker IPC or reserving the
            # null block. Do not free its resources until it has stopped.
            if not self._post_init_done.wait(timeout=1.0):
                logger.warning("KV cache initialization is still stopping; "
                               "keeping its shared segment for a shutdown retry")
                return False
            if not self._prealloc_stopped:
                try:
                    self.page_allocator.stop_prealloc_thread()
                except Exception as e:
                    logger.warning("Failed to stop the prealloc thread on shutdown: %s", e)
                    return False
                self._prealloc_stopped = True
            # Close only after all users stop. The native owner never unlinks a
            # pathname, and inherited/duplicated references retain their lock.
            self._shut_down = self.page_allocator.release_shared_segment()
            return self._shut_down

    def operation_snapshot(self, *, integration=None):
        """Sample cumulative counters without blocking allocator writers.

        Each counter is monotonic; fields can describe different instants and
        requests can still be in flight. This is not a coherent page-table or
        multi-counter transaction snapshot. Error code/time share one record.
        """
        from kvcached.observability import build_kv_cache_pool_operation_snapshot
        return build_kv_cache_pool_operation_snapshot(
            self,
            integration=integration,
        )

    def operation_snapshot_dict(self, *, integration=None):
        """Return JSON-serializable operation counters for this KV cache pool."""
        return self.operation_snapshot(
            integration=integration,
        ).to_dict()

    def _get_operation_observability_state(self):
        counters = dict(getattr(self, "_operation_counters", {}) or {})
        error_state = getattr(self, "_operation_error_state", None)
        if error_state is not None:
            return counters, error_state[1], error_state[2]
        return (counters, getattr(self, "_last_error_code", None),
                getattr(self, "_last_error_timestamp_ns", None))

    @_after_post_init
    @synchronized
    def clear(self):
        self._increment_operation_counter("clear_requests_total")
        try:
            self._clear()
        except Exception:
            self._record_operation_error(
                "clear_failed",
                "clear_errors_total",
            )
            raise
        self._increment_operation_counter("clear_successes_total")

    def _clear(self):
        """
        Free all allocated blocks and reset the allocator to initial state.
        """

        self._wait_post_init()
        # The legacy event opens before post-init publishes its lifecycle.
        # Let that publication finish before starting a new clear window.
        self._lifecycle.wait_settled()

        # The pool is INITIALIZING again until the null block is reserved and
        # the prealloc thread is running (#375). A DEGRADED pool re-enters
        # INITIALIZING too and settles back to DEGRADED with its cause kept,
        # so wait_ready() holds during the teardown. FAILED stays put.
        self._lifecycle.begin_reinit()
        try:
            self._clear_locked()
            # Reservation can return normally when shutdown cancels its wait.
            # Serialize restart/publication with shutdown so a cancelled clear
            # neither restarts preallocation nor advertises a usable pool.
            with self._shutdown_lock:
                if self._shutdown_requested.is_set():
                    self._lifecycle.mark_failed("clear() cancelled by shutdown")
                else:
                    if not getattr(self, "_defer_prealloc_until_bound", False):
                        self.page_allocator.start_prealloc_thread()
                    self._lifecycle.mark_ready()
        except Exception as e:
            self._lifecycle.mark_failed("clear() failed", e)
            raise

    def _clear_locked(self) -> None:
        self._dense_reusable_pages = None
        if getattr(self, "_copy_job_pages", None):
            # clear() releases every page, including those a pending KV copy
            # still uses; only SGLang calls it, and SGLang never pins pages.
            raise StateConsistencyError("clear() while KV copy jobs are pending")
        barrier = getattr(self, "physical_release_barrier", None)
        if getattr(self, "defer_physical_release", False) and barrier is not None:
            # clear() also releases live pages, bypassing the retirement queue.
            # Fence before mutating ownership or the allocator's free lists.
            barrier()
        # Stop the prealloc thread first — it runs on the PageAllocator's
        # lock and can grab pages between our trim/reset/reserve steps,
        # causing the null-block reservation to get a non-zero block.
        # (This used to call a `_stop_prealloc_thread(timeout=...)` binding
        # that never existed, so clear() raised AttributeError.)
        self.page_allocator.stop_prealloc_thread()

        # Clear reserved blocks
        self.free_reserved()
        backing = getattr(self, "_block_backing", None)
        if backing is not None:
            backing.clear()

        # Keep padding mapped across clear(), including before runtime control
        # takes ownership. Releasing it would discard its contents and require
        # a new physical grant that another instance could consume first.
        retained_null_page = None
        if self.null_block == [0]:
            retained_null_page = self.avail_pages.get(0, self.full_pages.get(0))
        # State sentinels can be read or cleared by the engine at any time.
        # They each own one whole page and must stay mapped across clear().
        retained_pins = {i: self.full_pages[i] for i in getattr(self, "permanent_block_ids", ())}

        # Free all blocks from avail_pages and full_pages
        pages_to_free: List[int] = [
            page_id
            for _, page_ids in getattr(self, "_retired_pages", [])
            for page_id in page_ids
        ]
        for page in self.avail_pages.values():
            pages_to_free.append(page.page_id)
        for page in self.full_pages.values():
            pages_to_free.append(page.page_id)
        if retained_null_page is not None:
            pages_to_free = [page_id for page_id in pages_to_free if page_id != 0]
        if retained_pins:
            pages_to_free = [page_id for page_id in pages_to_free if page_id not in retained_pins]
        if pages_to_free:
            pages_to_free = list(dict.fromkeys(pages_to_free))
            self.page_allocator.free_pages(pages_to_free)
            # free_pages() returned physical pages to the driver, growing the
            # free pool; drop the cached count so available_size() re-reads.
            self._avail_physical_pages_cache = None
            self._increment_operation_counter(
                "manager_page_releases_total",
                len(pages_to_free),
            )
        self._retired_pages = []
        self._priority_retired_ids = set()
        self._priority_retained_ids = set()
        self._priority_reclaim_active = False
        self._priority_release_allowance = 0
        self._pending_release_pages = 0
        self._priority_deferred_active = False
        self._priority_reserve_debt = 0
        self._retire_fence = {}
        self.avail_pages.clear()
        self.full_pages.clear()
        if (layout := getattr(self, "_cross_page", None)) is not None:
            layout.live.clear()
        self._logical_allocated_blocks = 0
        self.null_block = None

        # Trim the page allocator to free up reserved pages
        self.trim()

        # Reset the page allocator's free list to its original sorted order.
        # After free_pages + trim, freed pages are appended to the END of
        # free_page_list, so the order is scrambled.  This matters because
        # _reserve_null_block() pops from the LEFT and expects to get page 0
        # (which yields block 0 — the null block SGLang requires).
        self.page_allocator.reset_free_page_order()

        self.target_num_pages = None
        self.in_shrink = False
        # clear() freed every page and trimmed; drop the cached value so
        # the next available_size() re-reads the post-clear physical state.
        self._avail_physical_pages_cache = None
        self.num_avail_blocks = 0

        # Possibly reserve the first block as null block for padding tokens.
        group = getattr(self, "_priority_reclaim_group", None)
        if group is not None:
            group.cancel()
            group.publish()
        if retained_null_page is None:
            self._reserve_null_block()
        else:
            if self.max_block_id is None:
                retained_null_page.init(self.block_mem_size)
            else:
                retained_null_page.init(self.block_mem_size, self.max_block_id)
            reserved_null = retained_null_page.alloc(1)
            assert reserved_null == [0]
            self.null_block = [0]
            self._logical_allocated_blocks = 1
            self.num_avail_blocks = retained_null_page.num_free_blocks()
            target = self.avail_pages if self.num_avail_blocks else self.full_pages
            target[0] = retained_null_page
        self.full_pages.update(retained_pins)
        self._logical_allocated_blocks += len(retained_pins)
        # Reapply the accepted revision after clear reset the execution state.
        runtime = getattr(self, "_runtime_control", None)
        if runtime is not None:
            runtime.executing = ()
            runtime.acknowledged = ()
        if not self._shutdown_requested.is_set():
            self._apply_resize_target()

    # Private methods
    @synchronized
    def _get_num_alloced_blocks(self) -> int:
        """Return how many blocks are currently handed out of their pages.

        Reserved blocks (``self.reserved_blocks``) are part of this count:
        try_to_reserve() obtains them via alloc(), so they have already left
        their pages. They are deliberately NOT added a second time below.
        """
        # Blocks from fully allocated pages. Capacity is per-page-id because
        # blocks straddling a page boundary belong to neither page (see
        # get_page_occupancy); a parked 0-block page (the _alloc branch at
        # kv_cache_manager.py:335) contributes nothing here, whereas the
        # previous len(self.full_pages) * get_num_blocks(...) inflated it.
        blocks_from_full_pages = sum(
            _page_capacity(page_id, self.page_size, self.block_mem_size,
                           max_block_id=getattr(self, "max_block_id", None))
            for page_id in self.full_pages)
        # Blocks from partially allocated pages. num_avail_blocks is the number
        # of free blocks in the partially allocated pages so the number of
        # allocated blocks is the total number of blocks in the partially
        # allocated pages minus the number of free blocks.
        blocks_from_avail_pages = sum(
            _page_capacity(page_id, self.page_size, self.block_mem_size,
                           max_block_id=getattr(self, "max_block_id", None))
            for page_id in self.avail_pages) - self.num_avail_blocks
        layout = getattr(self, "_cross_page", None)
        return blocks_from_full_pages + blocks_from_avail_pages + (len(layout.live) if layout is not None else 0)
