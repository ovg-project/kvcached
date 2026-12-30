# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import math
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from uuid import uuid4

import aiohttp
from traffic_monitor import TrafficMonitor

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

# The standalone controller can run against older kvcached installations.
_INSTANCE_HEADER = "X-KVCached-Instance-ID"
_MEMORY_RELEASED_HEADER = "X-KVCached-Memory-Released"
_MEMORY_STATE_HEADER = "X-KVCached-Memory-State"

# After a state probe finds the engine unreachable, requests go on without a
# resync for this long, instead of each one waiting out a probe timeout.
_RESYNC_RETRY_SECONDS = 5

# Give a late response time to settle the transition. After this extra
# window an unresponsive peer needs operator confirmation, never a wake.
_SLEEP_REPLY_GRACE_SECONDS = 600

# Older aiohttp releases use ServerTimeoutError for the connect deadline.
# _post_vllm_sleep sets no read or total timeout.
_CONNECT_TIMEOUT = getattr(aiohttp, "ConnectionTimeoutError", aiohttp.ServerTimeoutError)


@dataclass
class SleepConfig:
    """Configuration for sleep mode management.

    `keep` is excluded because resuming unfinished requests across
    sleep/wake has not been validated through this controller.
    """
    idle_threshold_seconds: int = 300  # 5 minutes
    check_interval_seconds: int = 60  # Check every minute
    auto_sleep_enabled: bool = False  # Whether to automatically put models to sleep
    wakeup_on_request: bool = True  # Whether to automatically wake models on request
    min_sleep_duration: int = 60  # Minimum awake time before auto-sleep reconsiders
    # How long request traffic must leave an operator-slept model alone.
    # None means "reuse min_sleep_duration".
    manual_sleep_hold_seconds: Optional[int] = None
    vllm_sleep_mode: str = "abort"
    vllm_sleep_timeout_seconds: float = 30
    # Return the PyTorch allocator cache of awake vLLM models once they have
    # been idle this long (issue #713). Off by default: if a neighbor takes
    # the memory, the model's next burst can fail to allocate.
    idle_empty_cache_enabled: bool = False
    idle_empty_cache_seconds: float = 30
    vllm_models_config: Dict[str, Dict[
        str,
        str]] = None  # model_name -> {"host": "localhost", "port": "8000"}
    sglang_models_config: Dict[str, Dict[str, Any]] = None

    def __post_init__(self):
        """Initialize default model configs if None"""
        if self.vllm_sleep_mode not in ("abort", "wait"):
            raise ValueError("vllm_sleep_mode must be 'abort' or 'wait'")
        if (not math.isfinite(self.vllm_sleep_timeout_seconds)
                or self.vllm_sleep_timeout_seconds <= 0):
            raise ValueError("vllm_sleep_timeout_seconds must be finite and positive")
        if not isinstance(self.idle_empty_cache_enabled, bool):
            raise ValueError("idle_empty_cache_enabled must be a boolean")
        if (not math.isfinite(self.idle_empty_cache_seconds)
                or self.idle_empty_cache_seconds <= 0):
            raise ValueError("idle_empty_cache_seconds must be finite and positive")
        if self.vllm_models_config is None:
            self.vllm_models_config = {}
        if self.sglang_models_config is None:
            self.sglang_models_config = {}


class SleepManager:
    """Manages sleep mode for idle models to save resources"""

    def __init__(self,
                 config: Optional[SleepConfig] = None,
                 traffic_monitor: Optional[TrafficMonitor] = None):
        self.config = config or SleepConfig()
        self.traffic_monitor = traffic_monitor  # Injected dependency
        self.sleeping_models: Dict[str, float] = {
        }  # model_name -> sleep_start_time
        self._sglang_sleep_ids: Dict[str, str] = {}
        self.health_check_path: Callable[[str], str] = lambda _: "/health"
        self._last_wakeup: Dict[str, float] = {
        }  # model_name -> wake_up time
        self.manual_sleep_models: Set[str] = set(
        )  # Models manually put to sleep
        self._model_locks: Dict[str, asyncio.Lock] = {}
        self._sleep_transitions: Counter[str] = Counter()
        self._wakeup_transitions: Counter[str] = Counter()
        self._inflight_health_probes: Dict[str, asyncio.Task[bool]] = {}
        self._inflight_instance_checks: Dict[str, asyncio.Task[Optional[bool]]] = {}
        # (host, port) -> /sleep request that outlived its client timeout.
        self._unfinished_sleeps: Dict[Tuple[str, str], asyncio.Task] = {}
        # Models whose timed-out sleep is still running in the engine. While
        # it runs, /is_sleeping cannot be trusted (vLLM `wait` mode reports
        # "sleeping" as soon as new work is paused, before the offload ends),
        # so the model is neither woken nor routed to until the call ends.
        self._pending_sleeps: Dict[str, asyncio.Task] = {}
        # model -> (transition ID, manual). A delayed confirmation must not
        # clear a subsequent lost reply for the same model.
        self._unknown_sleeps: Dict[str, Tuple[str, bool]] = {}
        # Models whose sleep state was last confirmed against the engine. A
        # new controller knows nothing, and a sleep call that fails or times
        # out may still have put the engine to sleep.
        self._verified: Set[str] = set()
        # model_name -> monotonic time of the last probe that got no answer
        self._last_failed_probe: Dict[str, float] = {}
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._empty_cache_task: Optional[asyncio.Task] = None
        # model_name -> last_activity_time of the idle period already handled
        self._cache_emptied_for: Dict[str, float] = {}
        # Initialize default vLLM models config if not provided
        if self.config.vllm_models_config is None:
            self.config.vllm_models_config = {}
        # Initialize default SGLang models config if not provided
        if self.config.sglang_models_config is None:
            self.config.sglang_models_config = {}
        self._wait_markers: Dict[str, Path] = {}
        for model in self.config.vllm_models_config:
            self._restore_wait(model)

    def _wait_marker(self, model: str) -> Path:
        # Key by engine address, independent of the controller's port and
        # current sleep mode. Never use user-provided names as path components.
        config = self.config.vllm_models_config[model]
        endpoint = f"{config.get('host', 'localhost')}:{config.get('port', '8000')}"
        key = hashlib.sha256(endpoint.encode()).hexdigest()
        root = os.environ.get("XDG_STATE_HOME")
        state = Path(root) if root else Path.home() / ".local" / "state"
        return state / "kvcached" / "wait" / key

    def _restore_wait(self, model: str) -> None:
        # A previous controller may have used --vllm-sleep-mode wait even
        # when this one starts in abort mode. Restore before the first probe.
        if model in self._wait_markers:
            return
        marker = self._wait_marker(model)
        try:
            marker.stat()
        except FileNotFoundError:
            return
        self._wait_markers[model] = marker
        # The marker carries no request details. Conservatively retain the
        # manual hold if the operator confirms that offload completed.
        self._guard_unknown_sleep(model, manual=True)

    def _clear_wait(self, model: str) -> None:
        marker = self._wait_markers.pop(model, None)
        if marker is not None:
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove wait marker for %s", model)

    async def start(self):
        """Start the sleep manager"""
        self._running = True
        if self.config.auto_sleep_enabled:
            self._monitor_task = asyncio.create_task(
                self._monitor_idle_models())
        if self.config.idle_empty_cache_enabled:
            self._empty_cache_task = asyncio.create_task(
                self._monitor_idle_cache())
        logger.info(
            f"Sleep manager started (auto_sleep: {self.config.auto_sleep_enabled}, "
            f"idle_empty_cache: {self.config.idle_empty_cache_enabled})")

    async def stop(self):
        """Stop the sleep manager"""
        self._running = False
        for task in (self._monitor_task, self._empty_cache_task,
                     *self._unfinished_sleeps.values()):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        logger.info("Sleep manager stopped")

    @asynccontextmanager
    async def _model_transition(self, model_name: str,
                                transitions: Counter[str]) -> AsyncIterator[None]:
        # Count waiters too, so later health checks never queue behind them.
        transitions[model_name] += 1
        try:
            async with self._model_locks.setdefault(model_name, asyncio.Lock()):
                yield
        finally:
            transitions[model_name] -= 1
            if not transitions[model_name]:
                del transitions[model_name]

    async def put_model_to_sleep(self,
                                 model_name: str,
                                 manual: bool = False) -> bool:
        """
        Put a specific model to sleep

        Args:
            model_name: Name of the model to put to sleep
            manual: Whether this is a manual sleep request

        Returns:
            True if model was put to sleep, False if already sleeping or error
        """
        async with self._model_transition(model_name, self._sleep_transitions):
            if manual and model_name in self._sglang_sleep_ids:
                await self._reconcile_sglang_instance(model_name)
            if model_name in self.sleeping_models:
                logger.info(f"Model {model_name} is already sleeping")
                return False
            if self._sleep_unresolved(model_name):
                logger.info(f"Model {model_name} is still finishing a sleep call")
                return False

            # The candidate list is stale by now: auto-sleep must never abort
            # traffic, manual sleep is the operator's call.
            stats = (self.traffic_monitor.get_model_stats(model_name)
                     if self.traffic_monitor is not None else None)
            if stats is not None:
                if manual:
                    if stats.is_busy():
                        logger.warning(
                            f"Model {model_name} has {stats.inflight_requests} "
                            f"in-flight request(s); manual sleep will abort them")
                elif not stats.is_idle(self.config.idle_threshold_seconds):
                    logger.info(f"Model {model_name} became busy or is no "
                                f"longer idle; skipping auto-sleep")
                    return False

            if not manual:
                cooldown = self._auto_sleep_cooldown(model_name)
                if cooldown > 0:
                    logger.info(f"Model {model_name} was woken recently; "
                                f"keeping it awake for another "
                                f"{cooldown:.0f}s")
                    return False

            try:
                # Use vLLM Python API to put model to sleep
                if model_name in self.config.vllm_models_config:
                    model_config = self.config.vllm_models_config[model_name]
                    host = model_config.get("host", "localhost")
                    port = model_config.get("port", "8000")

                    if self.config.vllm_sleep_mode == "wait":
                        marker = self._wait_marker(model_name)
                        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        marker.touch(mode=0o600, exist_ok=False)
                        self._wait_markers[model_name] = marker
                    try:
                        success = await self._call_vllm_sleep_api(host, port, level=1)
                    except asyncio.CancelledError:
                        self._guard_unknown_sleep(model_name, manual)
                        raise
                    if success is None:
                        self._guard_unknown_sleep(model_name, manual)
                        return False
                    if not success:
                        self._verified.discard(model_name)
                        # A timed-out `wait` sleep still runs in the engine.
                        # Its answer is the only reliable end marker, so keep
                        # the transition pending instead of probing.
                        unfinished = self._unfinished_sleeps.get((host, port))
                        if unfinished is not None and not unfinished.done():
                            self._pending_sleeps[model_name] = unfinished
                            unfinished.add_done_callback(
                                lambda task: self._settle_pending_sleep(
                                    model_name, manual, task))
                            logger.warning(
                                f"vLLM sleep call for {model_name} timed out "
                                f"but is still running; keeping it pending")
                            return False
                        self._clear_wait(model_name)
                        if await self.check_model_sleep_status(model_name) is True:
                            return self._adopt_untracked_sleep(model_name, manual)
                        logger.error(
                            f"Failed to call vLLM sleep API for model {model_name}"
                        )
                        return False
                    self._clear_wait(model_name)
                # Use SGLang Python API to release memory occupation
                elif model_name in self.config.sglang_models_config:
                    model_config = self.config.sglang_models_config[model_name]
                    host = model_config.get("host", "localhost")
                    port = model_config.get("port", "8000")

                    instance_id = await self._call_sglang_release_api(host, port)
                    if instance_id is None:
                        logger.error(
                            f"Failed to call SGLang release API for model {model_name}"
                        )
                        return False
                    if instance_id:
                        self._sglang_sleep_ids[model_name] = instance_id
                else:
                    logger.warning(
                        f"No vLLM or SGLang configuration found for model {model_name}, using fallback behavior"
                    )

                self._record_sleep(model_name, manual)

                logger.info(f"Put model {model_name} to sleep (manual: {manual})")
                return True

            except Exception as e:
                logger.error(f"Failed to put model {model_name} to sleep: {e}")
                return False

    def _guard_unknown_sleep(self, model_name: str, manual: bool) -> None:
        # A paused scheduler reports asleep before offload completes. Only
        # independent confirmation by the operator can resolve a lost reply.
        self._verified.discard(model_name)
        self._unknown_sleeps[model_name] = (uuid4().hex, manual)
        logger.error(f"Unconfirmed sleep for {model_name}. Check the engine "
                     "independently, then use the transition ID from /sleep/status "
                     f"to confirm offloaded=true or false via /action/reconcile_sleep/{model_name}")

    def get_sleep_transitions(self) -> Dict[str, Dict[str, str]]:
        """Only a lost reply has an ID that an operator can reconcile."""
        transitions = {
            model: {"state": "pending"}
            for model in self._sleep_transitions.keys() | self._pending_sleeps.keys()
        }
        for model, (transition_id, _) in self._unknown_sleeps.items():
            transitions[model] = {"state": "unknown", "transition_id": transition_id}
        return transitions

    async def reconcile_unknown_sleep(self, model_name: str, *,
                                      transition_id: str, offloaded: bool) -> bool:
        """Apply an independently confirmed outcome, never an is_sleeping probe."""
        async with self._model_locks.setdefault(model_name, asyncio.Lock()):
            current = self._unknown_sleeps.get(model_name)
            if current is None or current[0] != transition_id:
                return False
            _, manual = self._unknown_sleeps.pop(model_name)
            self._clear_wait(model_name)
            if offloaded:
                self._record_sleep(model_name, manual)
            else:
                self._verified.add(model_name)
            return True

    def _sleep_unresolved(self, model_name: str) -> bool:
        return (model_name in self._pending_sleeps
                or model_name in self._unknown_sleeps)

    def _settle_pending_sleep(self, model_name: str, manual: bool,
                              task: asyncio.Task) -> None:
        if self._pending_sleeps.get(model_name) is not task:
            return
        del self._pending_sleeps[model_name]
        if task.cancelled() or task.result() is None:
            self._guard_unknown_sleep(model_name, manual)
            return
        self._clear_wait(model_name)
        if task.result() is not True:
            self._verified.discard(model_name)
            return
        self._record_sleep(model_name, manual)
        logger.info(f"Model {model_name} finished sleeping after its call "
                    f"timed out (manual: {manual})")

    async def wakeup_model(self,
                           model_name: str,
                           *,
                           respect_manual_hold: bool = False) -> bool:
        """
        Wake up a sleeping model

        Args:
            model_name: Name of the model to wake up
            respect_manual_hold: Refuse while an operator-initiated sleep is
                still inside its hold window. Only the request path sets this;
                an explicit wake-up always overrides the hold.

        Returns:
            True if model was woken up, False if not sleeping or error
        """
        # Only the next transition can reuse the identity check holding the
        # lock. An intervening sleep or wake could change the instance.
        check = (None if self._is_transitioning(model_name)
                 else self._inflight_instance_checks.get(model_name))
        async with self._model_transition(model_name, self._wakeup_transitions):
            if check is not None:
                replaced = check.result()
                if replaced is not False:
                    return replaced is True  # Ready replacement or unknown.
            return await self._wakeup_model(
                model_name, respect_manual_hold=respect_manual_hold,
                instance_checked=check is not None)

    async def _wakeup_model(self,
                            model_name: str,
                            *,
                            respect_manual_hold: bool,
                            instance_checked: bool) -> bool:
        if self._sleep_unresolved(model_name):
            logger.info(f"Model {model_name} is still finishing a sleep call; "
                        f"not waking it before the offload ends")
            return False
        # A request that queued behind another wake reuses its result; only
        # an explicit wake looks for a sleep the controller never tracked.
        if (model_name not in self.sleeping_models
                and not (respect_manual_hold and model_name in self._verified)):
            await self._resync_sleep_state(model_name)
        if model_name not in self.sleeping_models:
            logger.info(f"Model {model_name} is not sleeping")
            return False

        if model_name in self._sglang_sleep_ids and not instance_checked:
            replaced = await self._reconcile_sglang_instance(model_name)
            if replaced is None:
                return False
            if replaced:
                return True

        # Under the lock, so a sleep that was still in flight when the request
        # arrived has recorded whether the operator asked for it.
        if respect_manual_hold and not self.config.wakeup_on_request:
            return False
        if respect_manual_hold and self.manual_sleep_remaining(model_name) > 0:
            logger.info(f"Model {model_name} is in an operator-initiated sleep "
                        f"window; refusing request-driven wake-up")
            return False

        try:
            sleep_start_time = self.sleeping_models[model_name]
            sleep_duration = time.time() - sleep_start_time

            # Use vLLM Python API to wake up the model
            if model_name in self.config.vllm_models_config:
                model_config = self.config.vllm_models_config[model_name]
                host = model_config.get("host", "localhost")
                port = model_config.get("port", "8000")

                success = await self._call_vllm_wakeup_api(host, port)
                if not success:
                    logger.error(
                        f"Failed to call vLLM wake API for model {model_name}")
                    return False
            # Use SGLang Python API to resume memory occupation and perform full model recovery
            elif model_name in self.config.sglang_models_config:
                model_config = self.config.sglang_models_config[model_name]
                host = model_config.get("host", "localhost")
                port = model_config.get("port", "8000")

                # Step 1: Resume memory occupation
                success = await self._call_sglang_resume_api(host, port, model_name)
                if not success:
                    logger.error(
                        f"Failed to call SGLang resume API for model {model_name}"
                    )
                    return False

                # CPU-backed weights are restored by resume itself.
                if model_config.get("weights_cpu_backup") is not True:
                    recovery_success = await self._perform_sglang_model_recovery(
                        model_name, model_config)
                    if not recovery_success:
                        logger.error(
                            f"Failed to perform full model recovery for SGLang model {model_name}"
                        )
                        return False
            else:
                logger.warning(
                    f"No vLLM or SGLang configuration found for model {model_name}, using fallback behavior"
                )

            self._mark_awake(model_name)

            logger.info(
                f"Woke up model {model_name} after {sleep_duration:.1f}s of sleep"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to wake up model {model_name}: {e}")
            return False

    def _mark_awake(self, model_name: str) -> None:
        del self.sleeping_models[model_name]
        self._verified.add(model_name)
        self._sglang_sleep_ids.pop(model_name, None)
        self.manual_sleep_models.discard(model_name)
        self._last_wakeup[model_name] = time.time()

    async def _reconcile_sglang_instance(self, model_name: str) -> Optional[bool]:
        """Under the model lock, return True for a ready replacement, None if unknown."""
        expected = self._sglang_sleep_ids[model_name]
        config = self.config.sglang_models_config.get(model_name)
        if config is None:
            return None
        host = config.get("host", "localhost")
        port = config.get("port", "8000")
        base_url = f"http://{host}:{port}"
        url = f"{base_url}/model_info"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as response:
                    current = response.headers.get(_INSTANCE_HEADER)
                    if response.status != 200 or not current:
                        return None
                    if current == expected:
                        return False

                # /health may generate a token. Only probe a different instance.
                url = base_url + self.health_check_path(model_name)
                async with session.get(url, headers={_INSTANCE_HEADER: current},
                                       timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status != 200 or response.headers.get(_INSTANCE_HEADER) != current:
                        return None
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.warning("Cannot check SGLang instance at %s: %s", url, e)
            return None

        logger.info("SGLang instance for %s was replaced while asleep", model_name)
        self._mark_awake(model_name)
        return True

    async def check_model_health(self, model_name: str,
                                 check_awake: Callable[[], Awaitable[bool]]) -> bool:
        """Share one SGLang probe without queuing behind a sleep or wake-up."""
        if model_name not in self.config.sglang_models_config:
            return await check_awake()
        if self._is_transitioning(model_name):
            return False
        task = self._inflight_health_probes.get(model_name)
        if task is None:
            task = asyncio.create_task(self._probe_sglang_health(model_name, check_awake))
            if not task.done():  # An eager task can finish inside create_task.
                self._inflight_health_probes[model_name] = task
            # The probe can outlive every waiter. Observe failures even then.
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return await asyncio.shield(task)

    async def _probe_sglang_health(self, model_name: str,
                                   check_awake: Callable[[], Awaitable[bool]]) -> bool:
        try:
            # A transition can start between scheduling this task and running it.
            if self._is_transitioning(model_name):
                return False
            async with self._model_locks.setdefault(model_name, asyncio.Lock()):
                if self._is_transitioning(model_name):
                    return False
                if model_name not in self.sleeping_models:
                    return await check_awake()
                if model_name not in self._sglang_sleep_ids:
                    return False  # No safe generation probe on a released legacy engine.
                # A queued wake needs to distinguish the original from an
                # unverified replacement, even though both report unhealthy.
                check = asyncio.create_task(self._reconcile_sglang_instance(model_name))
                self._inflight_instance_checks[model_name] = check
                try:
                    return await check is True
                finally:
                    del self._inflight_instance_checks[model_name]
        finally:
            if self._inflight_health_probes.get(model_name) is asyncio.current_task():
                del self._inflight_health_probes[model_name]

    def _record_sleep(self, model_name: str, manual: bool) -> None:
        self.sleeping_models[model_name] = time.time()
        self._verified.add(model_name)
        if manual:
            self.manual_sleep_models.add(model_name)

    def _adopt_untracked_sleep(self, model_name: str, manual: bool) -> bool:
        # After a controller restart a paused wait-mode scheduler is
        # indistinguishable from a completed offload. Wait for independent
        # confirmation before admitting either explicit or automatic wake.
        if self.config.vllm_sleep_mode == "wait" and model_name in self.config.vllm_models_config:
            self._guard_unknown_sleep(model_name, manual)
            return False
        self._record_sleep(model_name, manual)
        return True

    async def _resync_sleep_state(self, model_name: str) -> None:
        """Adopt the engine's sleep state. Caller holds the model lock.

        Only a confirmed answer changes anything: if the engine cannot be
        reached or does not report its state, the model stays unverified and
        the next request tries again, but not before the retry window ends.
        """
        if self._sleep_unresolved(model_name):
            return
        failed_at = self._last_failed_probe.get(model_name)
        if (failed_at is not None
                and time.monotonic() - failed_at < _RESYNC_RETRY_SECONDS):
            return
        status = await self.check_model_sleep_status(model_name, timeout=2)
        if status is None:
            self._last_failed_probe[model_name] = time.monotonic()
            return
        self._last_failed_probe.pop(model_name, None)
        if status and model_name not in self.sleeping_models:
            self._adopt_untracked_sleep(model_name, manual=False)
            return
        self._verified.add(model_name)
        if not status and model_name in self.sleeping_models:
            logger.warning(f"Model {model_name} is awake in the engine but "
                           f"was tracked as sleeping; dropping the entry")
            del self.sleeping_models[model_name]
            self.manual_sleep_models.discard(model_name)
            self._sglang_sleep_ids.pop(model_name, None)

    async def resync_sleep_state(self, model_name: str) -> None:
        """Ask the engine whether the model sleeps and track the answer."""
        async with self._model_locks.setdefault(model_name, asyncio.Lock()):
            await self._resync_sleep_state(model_name)

    async def resync_sleep_state_if_needed(self, model_name: str) -> None:
        """Resync once per model, and again after a sleep call failed.

        Unknown models without a vLLM or SGLang config are trusted, not probed.
        """
        if model_name in self._verified:
            return
        if (model_name not in self.config.vllm_models_config
                and model_name not in self.config.sglang_models_config):
            self._verified.add(model_name)
            return
        async with self._model_locks.setdefault(model_name, asyncio.Lock()):
            # Requests that waited here share the first probe's answer.
            if model_name in self._verified:
                return
            await self._resync_sleep_state(model_name)

    def is_model_sleeping(self, model_name: str) -> bool:
        """Check if a model is currently sleeping"""
        return model_name in self.sleeping_models

    def _is_transitioning(self, model_name: str) -> bool:
        return model_name in self._sleep_transitions or model_name in self._wakeup_transitions

    def is_model_sleeping_or_transitioning(self, model_name: str) -> bool:
        """Whether a request must go through the wake path for this model."""
        return (model_name in self.sleeping_models
                or self._is_transitioning(model_name)
                or self._sleep_unresolved(model_name))

    def get_sleeping_models(self) -> Dict[str, Dict]:
        """Get information about all sleeping models"""
        current_time = time.time()
        return {
            model_name: {
                'sleep_start_time': sleep_start_time,
                'sleep_duration': current_time - sleep_start_time,
                'manual_sleep': model_name in self.manual_sleep_models
            }
            for model_name, sleep_start_time in self.sleeping_models.items()
        }

    def _auto_sleep_cooldown(self, model_name: str) -> float:
        """Seconds this model must stay awake before auto-sleep may run again."""
        woke_at = self._last_wakeup.get(model_name)
        if woke_at is None:
            return 0.0
        return max(0.0,
                   self.config.min_sleep_duration - (time.time() - woke_at))

    def get_sleep_candidates(self) -> List[str]:
        """Get models that are candidates for sleep mode based on activity"""
        if self.traffic_monitor is None:
            logger.warning(
                "TrafficMonitor not provided; cannot determine sleep candidates"
            )
            return []
        idle_models = self.traffic_monitor.get_idle_models(
            self.config.idle_threshold_seconds)
        candidates = []
        for model in idle_models:
            if self.is_model_sleeping_or_transitioning(model):
                continue
            cooldown = self._auto_sleep_cooldown(model)
            if cooldown > 0:
                logger.debug(f"Model {model} was woken recently; auto-sleep "
                             f"waits another {cooldown:.0f}s")
                continue
            stats = self.traffic_monitor.get_model_stats(model)
            # A sleep call kills running requests; unknown state fails closed.
            if stats is None or stats.is_busy():
                logger.debug(
                    f"Model {model} is not a sleep candidate "
                    f"(in-flight: "
                    f"{'unknown' if stats is None else stats.inflight_requests})")
                continue
            candidates.append(model)
        return candidates

    async def _monitor_idle_models(self):
        """Background task to automatically put idle models to sleep"""
        while self._running:
            try:
                await asyncio.sleep(self.config.check_interval_seconds)

                if not self.config.auto_sleep_enabled:
                    continue

                # Get models that should be put to sleep
                candidates = self.get_sleep_candidates()

                for model_name in candidates:
                    # Don't auto-sleep manually controlled models
                    if model_name not in self.manual_sleep_models:
                        await self.put_model_to_sleep(model_name, manual=False)

                if candidates:
                    logger.info(
                        f"Auto-sleep check: put {len(candidates)} models to sleep: {candidates}"
                    )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in sleep monitor: {e}")
                await asyncio.sleep(30)  # Wait before retrying

    def get_empty_cache_candidates(self) -> List[str]:
        """Awake vLLM models idle long enough whose cache this idle period
        has not emptied yet."""
        if self.traffic_monitor is None:
            return []
        candidates = []
        for model_name in self.config.vllm_models_config:
            if self.is_model_sleeping_or_transitioning(model_name):
                continue
            stats = self.traffic_monitor.get_model_stats(model_name)
            # No routed traffic yet means no burst cache to return.
            if stats is None or stats.last_activity_time == 0:
                continue
            if not stats.is_idle(self.config.idle_empty_cache_seconds):
                continue
            if self._cache_emptied_for.get(
                    model_name) == stats.last_activity_time:
                continue
            candidates.append(model_name)
        return candidates

    async def empty_idle_model_cache(self, model_name: str) -> bool:
        """Ask an idle vLLM model to return its PyTorch allocator cache.

        Runs once per idle period: new traffic moves last_activity_time and
        makes the model a candidate again. A failed call is not retried until
        then, so a model without the kvcached worker patch logs one error per
        idle period instead of one per check.
        """
        async with self._model_locks.setdefault(model_name, asyncio.Lock()):
            if self.is_model_sleeping(model_name):
                return False
            stats = (self.traffic_monitor.get_model_stats(model_name)
                     if self.traffic_monitor is not None else None)
            if stats is None or not stats.is_idle(
                    self.config.idle_empty_cache_seconds):
                return False
            self._cache_emptied_for[model_name] = stats.last_activity_time

            model_config = self.config.vllm_models_config[model_name]
            results = await self._call_vllm_empty_cache_api(
                model_config.get("host", "localhost"),
                model_config.get("port", "8000"))
            if results is None:
                return False
            freed = sum(
                r.get("reserved_before_bytes", 0) -
                r.get("reserved_after_bytes", 0) for r in results
                if isinstance(r, dict))
            logger.info(f"Emptied the PyTorch cache of idle model "
                        f"{model_name}: returned {freed / 2**30:.2f} GiB "
                        f"across {len(results)} worker(s)")
            return True

    async def _monitor_idle_cache(self):
        """Background task that empties the cache of idle vLLM models."""
        interval = min(self.config.idle_empty_cache_seconds, 5.0)
        while self._running:
            try:
                await asyncio.sleep(interval)
                for model_name in self.get_empty_cache_candidates():
                    await self.empty_idle_model_cache(model_name)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in idle cache monitor: {e}")

    def manual_sleep_remaining(self, model_name: str) -> float:
        """Seconds request traffic must still leave this model asleep.

        Only operator-initiated sleeps are held; a model the idle monitor put
        to sleep is woken immediately, otherwise the request that woke it sees
        a 503. Callers must hold the model's lock, because the flag this reads
        is written at the end of a sleep transition.
        """
        if model_name not in self.manual_sleep_models:
            return 0.0
        sleep_start_time = self.sleeping_models.get(model_name)
        if sleep_start_time is None:
            return 0.0
        hold = self.config.manual_sleep_hold_seconds
        if hold is None:
            hold = self.config.min_sleep_duration
        return max(0.0, hold - (time.time() - sleep_start_time))

    async def handle_model_wakeup_on_request(self, model_name: str) -> bool:
        """
        Handle wake-up request when a request comes for a sleeping model

        Args:
            model_name: Name of the model that needs to be woken up

        Returns:
            True if model was woken up or already awake, False if wake failed
        """
        # An operator-initiated sleep is not undone by inference traffic.
        logger.info(
            f"Incoming request for sleeping model {model_name}, attempting to wake up"
        )
        # The hold is enforced under the model lock, where an in-flight sleep
        # has already recorded itself.
        success = await self.wakeup_model(model_name, respect_manual_hold=True)
        if self._sleep_unresolved(model_name):
            return False
        return success or model_name not in self.sleeping_models

    def update_config(self, **kwargs):
        """Update sleep manager configuration"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                logger.info(f"Updated sleep config: {key} = {value}")
            else:
                logger.warning(f"Unknown config key: {key}")

    async def _call_vllm_sleep_api(self,
                                   host: str,
                                   port: str,
                                   level: int = 1) -> Optional[bool]:
        """Call vLLM's sleep API endpoint.

        vLLM reads ``level`` from the query string
        (``raw_request.query_params.get("level", "1")``) and ignores the
        request body, so the level must be sent as a query parameter.
        """
        url = f"http://{host}:{port}/sleep"
        params = {"level": str(level), "mode": self.config.vllm_sleep_mode}

        # The request runs on its own task so that it survives the client
        # timeout: vLLM finishes the offload anyway, and its answer is how we
        # learn that it is over.
        task = asyncio.ensure_future(self._post_vllm_sleep(url, params, level))
        try:
            done, _ = await asyncio.wait(
                {task}, timeout=self.config.vllm_sleep_timeout_seconds)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if task in done:
            return task.result()
        key = (host, port)
        self._unfinished_sleeps[key] = task
        # A cancelled pending task becomes unknown in _settle_pending_sleep.
        # Start this timer only after the full configured caller timeout.
        expiry = asyncio.get_running_loop().call_later(
            _SLEEP_REPLY_GRACE_SECONDS, task.cancel)
        task.add_done_callback(lambda _: expiry.cancel())
        task.add_done_callback(lambda t: self._unfinished_sleeps.pop(key, None)
                               if self._unfinished_sleeps.get(key) is t else None)
        logger.error(f"vLLM sleep API at {url} did not answer within "
                     f"{self.config.vllm_sleep_timeout_seconds}s")
        return False

    async def _post_vllm_sleep(self, url: str, params: Dict[str, str],
                               level: int) -> Optional[bool]:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                        url, params=params, allow_redirects=False,
                        # The configured controller timeout only bounds how
                        # long the caller waits. It must not cancel the HTTP
                        # request: vLLM may still be draining/offloading, and
                        # its response is the only reliable completion signal.
                        timeout=aiohttp.ClientTimeout(total=None, connect=30)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully called vLLM sleep API at {url} with level {level}"
                        )
                        return True
                    logger.error(f"vLLM sleep API returned status {response.status}")
                    if 400 <= response.status < 500 and response.status != 408:
                        return False
                    # Keep the existing abort-mode health check on HTTP 500.
                    # In wait mode even a 500 can come from a gateway while
                    # the engine drains. Keep its marker until confirmation.
                    if response.status == 500 and params["mode"] == "abort":
                        return False
                    return None
        except (aiohttp.ClientConnectorError, _CONNECT_TIMEOUT) as e:
            logger.error(f"Could not connect to {url}: {e}")
            return False
        except Exception as e:
            logger.error(f"Unknown outcome calling vLLM sleep API at {url}: {e}")
            return None

    async def _call_vllm_empty_cache_api(self, host: str,
                                         port: str) -> Optional[List]:
        """Run Worker.kvcached_empty_cache on every worker of a vLLM model.

        The method is added by kvcached's vLLM autopatch. /collective_rpc,
        like /sleep, needs VLLM_SERVER_DEV_MODE=1. Returns one result per
        worker, or None on failure.
        """
        url = f"http://{host}:{port}/collective_rpc"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                        url,
                        json={"method": "kvcached_empty_cache"},
                        timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status != 200:
                        logger.error(
                            f"vLLM collective_rpc returned status {response.status}: {await response.text()}"
                        )
                        return None
                    body = await response.json()
                    return body.get("results", [])
        except Exception as e:
            logger.error(f"Error calling vLLM collective_rpc at {url}: {e}")
            return None

    async def _call_vllm_wakeup_api(self, host: str, port: str) -> bool:
        """Call vLLM's wake_up API endpoint"""
        url = f"http://{host}:{port}/wake_up"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                        url,
                        timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully called vLLM wake_up API at {url}")
                        return True
                    else:
                        logger.error(
                            f"vLLM wake_up API returned status {response.status}: {await response.text()}"
                        )
                        return False
        except Exception as e:
            logger.error(f"Error calling vLLM wake_up API at {url}: {e}")
            return False

    async def check_model_sleep_status(self,
                                       model_name: str,
                                       timeout: float = 10) -> Optional[bool]:
        """Check if a model is currently sleeping using vLLM's or SGLang's API

        Returns:
            True if sleeping, False if awake, None if unable to determine
        """
        if model_name in self.config.vllm_models_config:
            model_config = self.config.vllm_models_config[model_name]
            host = model_config.get("host", "localhost")
            port = model_config.get("port", "8000")
            url = f"http://{host}:{port}/is_sleeping"

            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url,
                                           timeout=aiohttp.ClientTimeout(
                                               total=timeout)) as response:
                        if response.status == 200:
                            result = await response.json()
                            if not isinstance(result, dict) or not isinstance(
                                    result.get("is_sleeping"), bool):
                                logger.warning(f"Invalid sleep status from {url}")
                                return None
                            is_sleeping = result["is_sleeping"]
                            logger.debug(
                                f"Model {model_name} sleep status: {is_sleeping}"
                            )
                            return is_sleeping
                        else:
                            logger.error(
                                f"vLLM is_sleeping API returned status {response.status}: {await response.text()}"
                            )
                            return None
            except Exception as e:
                logger.error(
                    f"Error checking model {model_name} sleep status: {e}")
                return None
        elif model_name in self.config.sglang_models_config:
            cfg = self.config.sglang_models_config[model_name]
            url = f"http://{cfg.get('host', 'localhost')}:{cfg.get('port', '8000')}/model_info"
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, headers={_MEMORY_STATE_HEADER: "1"},
                                           timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                        released = response.headers.get(_MEMORY_RELEASED_HEADER)
                        if response.status != 200 or released not in ("0", "1", None):
                            return None
                        if released != "1":
                            return False
                        if instance_id := response.headers.get(_INSTANCE_HEADER):
                            self._sglang_sleep_ids[model_name] = instance_id
                        return True
            except Exception as e:
                logger.warning(f"Error checking SGLang sleep status for {model_name}: {e}")
                return None
        else:
            logger.warning(
                f"No vLLM or SGLang configuration found for model {model_name}"
            )
            return None

    def add_vllm_model(self,
                       model_name: str,
                       host: str = "localhost",
                       port: str = "8000"):
        """Add a vLLM model configuration for sleep/wake operations"""
        self.config.vllm_models_config[model_name] = {
            "host": host,
            "port": port
        }
        self._restore_wait(model_name)
        logger.info(
            f"Added vLLM model configuration: {model_name} at {host}:{port}")

    def remove_vllm_model(self, model_name: str):
        """Remove a vLLM model configuration"""
        if model_name in self.config.vllm_models_config:
            del self.config.vllm_models_config[model_name]
            logger.info(f"Removed vLLM model configuration: {model_name}")
        else:
            logger.warning(
                f"No vLLM configuration found for model {model_name}")

    def get_vllm_models(self) -> Dict[str, Dict[str, str]]:
        """Get all configured vLLM models"""
        return self.config.vllm_models_config.copy()

    async def _call_sglang_release_api(self, host: str, port: str) -> Optional[str]:
        """Return the releasing instance ID, empty for legacy servers, None on failure."""
        url = f"http://{host}:{port}/release_memory_occupation"

        try:
            async with aiohttp.ClientSession() as session:
                headers = {"Content-Type": "application/json"}
                payload = {}
                async with session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully called SGLang release_memory_occupation API at {url}"
                        )
                        return response.headers.get(_INSTANCE_HEADER, "")
                    else:
                        logger.error(
                            f"SGLang release API returned status {response.status}: {await response.text()}"
                        )
                        return None
        except Exception as e:
            logger.error(f"Error calling SGLang release API at {url}: {e}")
            return None

    def _sglang_wake_headers(self, model_name: str) -> Dict[str, str]:
        instance_id = self._sglang_sleep_ids.get(model_name)
        return {_INSTANCE_HEADER: instance_id} if instance_id else {}

    async def _call_sglang_resume_api(self, host: str, port: str, model_name: str) -> bool:
        """Call SGLang's resume_memory_occupation API endpoint"""
        url = f"http://{host}:{port}/resume_memory_occupation"

        try:
            async with aiohttp.ClientSession() as session:
                headers = self._sglang_wake_headers(model_name)
                payload = {}
                async with session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully called SGLang resume_memory_occupation API at {url}"
                        )
                        return True
                    else:
                        logger.error(
                            f"SGLang resume API returned status {response.status}: {await response.text()}"
                        )
                        return False
        except Exception as e:
            logger.error(f"Error calling SGLang resume API at {url}: {e}")
            return False

    def add_sglang_model(self,
                         model_name: str,
                         host: str = "localhost",
                         port: str = "8000",
                         *, weights_cpu_backup: bool = False):
        """Register a model; set weights_cpu_backup only if enabled in SGLang."""
        self.config.sglang_models_config[model_name] = {
            "host": host,
            "port": port,
            "weights_cpu_backup": weights_cpu_backup,
        }
        logger.info(
            f"Added SGLang model configuration for memory control and recovery: {model_name} at {host}:{port}"
        )

    def remove_sglang_model(self, model_name: str):
        """Remove a SGLang model configuration for memory occupation control and full model recovery"""
        if model_name in self.config.sglang_models_config:
            del self.config.sglang_models_config[model_name]
            logger.info(
                f"Removed SGLang model configuration for memory control and recovery: {model_name}"
            )
        else:
            logger.warning(
                f"No SGLang memory control and recovery configuration found for model {model_name}"
            )

    def get_sglang_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all configured SGLang models"""
        return self.config.sglang_models_config.copy()

    async def _perform_sglang_model_recovery(
            self, model_name: str, model_config: Dict[str, Any]) -> bool:
        """
        Perform complete model recovery for SGLang models after resume_memory_occupation

        This method implements the full recovery process as shown in the test function:
        1. Load new model weights from pretrained
        2. Update weights using update_weights_from_tensor
        3. Clean up temporary model and cache

        Args:
            model_name: Name of the model to recover
            model_config: Model configuration containing host and port

        Returns:
            True if recovery was successful, False otherwise
        """
        try:
            host = model_config.get("host", "localhost")
            port = model_config.get("port", "8000")

            # Step 1: Load new model weights from pretrained
            # This would typically be done via API call to the SGLang engine
            load_success = await self._call_sglang_load_weights_api(
                host, port, model_name)
            if not load_success:
                logger.error(
                    f"Failed to load new weights for SGLang model {model_name}"
                )
                return False

            # Step 2: Update weights using update_weights_from_tensor
            # This would typically be done via API call to the SGLang engine
            # update_success = await self._call_sglang_update_weights_api(host, port, model_name)
            # if not update_success:
            #     logger.error(f"Failed to update weights for SGLang model {model_name}")
            #     return False

            # Step 3: Clean up memory cache (equivalent to torch.cuda.empty_cache()), but no SGL http api for this
            # cleanup_success = await self._call_sglang_cleanup_cache_api(host, port)
            # if not cleanup_success:
            #     logger.warning(f"Failed to cleanup cache for SGLang model {model_name}, but continuing")

            logger.info(
                f"Successfully completed full model recovery for SGLang model {model_name}"
            )
            return True

        except Exception as e:
            logger.error(
                f"Error during SGLang model recovery for {model_name}: {e}")
            return False

    async def _call_sglang_load_weights_api(self, host: str, port: str,
                                            model_name: str) -> bool:
        """Call SGLang's load weights API endpoint (equivalent to AutoModelForCausalLM.from_pretrained)"""
        url = f"http://{host}:{port}/update_weights_from_disk"
        payload = {"model_path": model_name}

        try:
            async with aiohttp.ClientSession() as session:
                headers = self._sglang_wake_headers(model_name)
                async with session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=120)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully loaded new weights for SGLang model {model_name} at {url}"
                        )
                        return True
                    else:
                        logger.error(
                            f"SGLang load_weights API returned status {response.status}: {await response.text()}"
                        )
                        return False
        except Exception as e:
            logger.error(
                f"Error calling SGLang load_weights API at {url}: {e}")
            return False

    async def _call_sglang_update_weights_api(self, host: str, port: str,
                                              model_name: str) -> bool:
        """Call SGLang's update weights API endpoint (equivalent to update_weights_from_tensor)"""
        url = f"http://{host}:{port}/update_weights_from_tensor"
        payload = {"model_path": model_name}

        try:
            async with aiohttp.ClientSession() as session:
                headers = {"Content-Type": "application/json"}
                async with session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=120)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully updated weights for SGLang model {model_name} at {url}"
                        )
                        return True
                    else:
                        logger.error(
                            f"SGLang update_weights API returned status {response.status}: {await response.text()}"
                        )
                        return False
        except Exception as e:
            logger.error(
                f"Error calling SGLang update_weights API at {url}: {e}")
            return False

    async def _call_sglang_cleanup_cache_api(self, host: str,
                                             port: str) -> bool:
        """Call SGLang's cleanup cache API endpoint (equivalent to torch.cuda.empty_cache())"""
        url = f"http://{host}:{port}/cleanup_cache"

        try:
            async with aiohttp.ClientSession() as session:
                headers = {"Content-Type": "application/json"}
                payload = {}
                async with session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status == 200:
                        logger.info(
                            f"Successfully called SGLang cleanup_cache API at {url}"
                        )
                        return True
                    else:
                        logger.error(
                            f"SGLang cleanup_cache API returned status {response.status}: {await response.text()}"
                        )
                        return False
        except Exception as e:
            logger.error(
                f"Error calling SGLang cleanup_cache API at {url}: {e}")
            return False
