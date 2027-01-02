# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import functools
import json
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

import yaml
from aiohttp import web
from kv_control import KVControlClient, parse_kv_action
from kv_policy import KVControlPolicy, KVInstanceTarget, KVPolicyConfig
from router import LLMRouter, RouteError
from sleep_manager import SleepConfig, SleepManager
from traffic_monitor import TrafficMonitor
from utils import (
    extract_kv_instances,
    extract_kv_policy,
    extract_models_mapping,
    resolve_kv_ledger_dir,
    run_to_completion,
    set_ulimit,
)

from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()


def _extract_sleep_config(raw_cfg: Dict[str, Any]) -> SleepConfig:
    """Create a SleepConfig object from the YAML config."""

    sleep_cfg_dict: Dict[str, Any] = raw_cfg.get("sleep_manager", {}) or {}

    # Extract model configurations for sleep manager from parsed instances
    vllm_config: Dict[str, Dict[str, str]] = {}
    sglang_config: Dict[str, Dict[str, Any]] = {}
    endpoints = extract_models_mapping(
        raw_cfg)  # {model: {'endpoint': {...}}}
    for model_name, entry in endpoints.items():
        endpoint_info = entry["endpoint"]
        host = endpoint_info["host"]
        port = str(endpoint_info["port"])

        engine_name = endpoint_info.get("engine") or ""
        engine_name = engine_name.lower()

        if engine_name == "vllm":
            vllm_config[model_name] = {"host": host, "port": port}
        else:
            sglang_config[model_name] = {
                "host": host, "port": port,
                "weights_cpu_backup": entry.get("weights_cpu_backup", False),
            }

    # Merge extracted model configs, guaranteeing dict type
    sleep_cfg_dict.update(
        vllm_models_config=dict(vllm_config or {}),
        sglang_models_config=dict(sglang_config or {}),
    )

    # Instantiate with defaults first, then override with provided values
    config = SleepConfig(
        idle_threshold_seconds=sleep_cfg_dict.get(
            "idle_threshold_seconds", SleepConfig.idle_threshold_seconds),
        check_interval_seconds=sleep_cfg_dict.get(
            "check_interval_seconds", SleepConfig.check_interval_seconds),
        auto_sleep_enabled=sleep_cfg_dict.get("auto_sleep_enabled",
                                              SleepConfig.auto_sleep_enabled),
        wakeup_on_request=sleep_cfg_dict.get("wakeup_on_request",
                                             SleepConfig.wakeup_on_request),
        min_sleep_duration=sleep_cfg_dict.get("min_sleep_duration",
                                              SleepConfig.min_sleep_duration),
        manual_sleep_hold_seconds=sleep_cfg_dict.get(
            "manual_sleep_hold_seconds", SleepConfig.manual_sleep_hold_seconds),
        vllm_sleep_mode=sleep_cfg_dict.get("vllm_sleep_mode", SleepConfig.vllm_sleep_mode),
        vllm_sleep_timeout_seconds=sleep_cfg_dict.get(
            "vllm_sleep_timeout_seconds", SleepConfig.vllm_sleep_timeout_seconds),
        idle_empty_cache_enabled=sleep_cfg_dict.get(
            "idle_empty_cache_enabled", SleepConfig.idle_empty_cache_enabled),
        idle_empty_cache_seconds=sleep_cfg_dict.get(
            "idle_empty_cache_seconds", SleepConfig.idle_empty_cache_seconds),
        vllm_models_config=sleep_cfg_dict.get("vllm_models_config", {}),
        sglang_models_config=sleep_cfg_dict.get("sglang_models_config", {}),
    )

    logger.info(
        "Created SleepConfig from YAML: auto_sleep=%s, idle_threshold=%ss, wakeup_on_request=%s, "
        "idle_empty_cache=%s (%ss)",
        config.auto_sleep_enabled,
        config.idle_threshold_seconds,
        config.wakeup_on_request,
        config.idle_empty_cache_enabled,
        config.idle_empty_cache_seconds,
    )

    return config


def _json_error(status: int, error_type: str, message: str) -> web.Response:
    """Build an OpenAI-shaped error response."""
    return web.Response(text=json.dumps({
        "error": {
            "message": message,
            "type": error_type,
            "code": status,
        }
    }),
                        status=status,
                        content_type='application/json')


async def _close_upstream_stream(result: Any,
                                *,
                                success: bool,
                                error_message: Optional[str] = None) -> None:
    """Release an upstream stream and record the request's end exactly once.

    Objects without ``aclose`` (plain ``ClientResponse``, test doubles) are
    only released.
    """
    aclose = getattr(result, "aclose", None)
    if aclose is not None:
        await aclose(success=success, error_message=error_message)
    else:
        await result.release()


def _find_event_end(buf: bytes, start: int = 0) -> tuple[int, int]:
    """Return (blank_line_end, resume) for the first blank line in buf."""
    i = start
    n = len(buf)
    last_start = -1
    last_end = -1
    while i < n:
        if buf[i] == 0x0A:
            end = i + 1
        elif buf[i] == 0x0D:
            end = i + (2 if i + 1 < n and buf[i + 1] == 0x0A else 1)
        else:
            i += 1
            continue
        j = end
        if j < n and buf[j] in (0x0A, 0x0D):
            if buf[j] == 0x0D and j + 1 < n and buf[j + 1] == 0x0A:
                return j + 2, 0
            return j + 1, 0
        last_start = i
        last_end = end
        i = end
    return -1, (last_start if last_end == n else n)


def _event_was_aborted(event: bytes) -> bool:
    """True if the event data has ``choices[].finish_reason == abort``."""
    data = b""
    for line in event.splitlines():
        if line.startswith(b":"):
            continue
        field, _, value = line.partition(b":")
        if field != b"data":
            continue
        if value.startswith(b" "):
            value = value[1:]
        data += value + b"\n"
    if data.endswith(b"\n"):
        data = data[:-1]
    if not data:
        return False
    try:
        payload = json.loads(data)
    except (ValueError, TypeError):
        return False
    if not isinstance(payload, dict):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    return any(isinstance(c, dict) and c.get("finish_reason") == "abort"
               for c in choices)


def _consume_events(buffer: bytearray, scan: int) -> tuple[bool, int]:
    """Consume complete events, returning (any_aborted, next_scan)."""
    aborted = False
    while True:
        end, scan = _find_event_end(buffer, scan)
        if end == -1:
            return aborted, scan
        if _event_was_aborted(bytes(buffer[:end])):
            aborted = True
        del buffer[:end]
        scan = 0


def _events_aborted(buffer: bytearray) -> bool:
    return _consume_events(buffer, 0)[0]


def _abort_downstream_stream(request: web.Request) -> None:
    """Terminate a response whose headers are already on the wire.

    The body is truncated on purpose: the upstream stream failed, so finishing
    the chunked body would make clients treat a partial answer as complete.
    """
    transport = request.transport
    if transport is not None:
        transport.close()


def _ignore_disconnect(
    handler: Callable[[web.Request], Awaitable[web.Response]]
) -> Callable[[web.Request], Awaitable[web.Response]]:
    """Finish a state-changing action even if its client leaves midway."""

    @functools.wraps(handler)
    async def wrapper(request: web.Request) -> web.Response:
        return await run_to_completion(handler(request))

    return wrapper


class MultiLLMFrontend:

    def __init__(self,
                 port: int,
                 model_config_json: Dict[str, Any],
                 sleep_config: SleepConfig,
                 kv_instances: Optional[Dict[str, str]] = None,
                 kv_client: Optional[KVControlClient] = None,
                 kv_targets: Optional[Dict[str, KVInstanceTarget]] = None,
                 kv_policy_config: Optional[KVPolicyConfig] = None):
        # Share the sleep policy's threshold with the traffic monitor.
        self.traffic_monitor = TrafficMonitor(
            idle_threshold_seconds=sleep_config.idle_threshold_seconds)
        self.sleep_manager = SleepManager(config=sleep_config,
                                          traffic_monitor=self.traffic_monitor)
        self.router = LLMRouter(models_config=model_config_json,
                                sleep_manager=self.sleep_manager,
                                traffic_monitor=self.traffic_monitor)
        self.kv_instances: Dict[str, str] = dict(kv_instances or {})
        self.kv_client = kv_client or KVControlClient()
        self.kv_policy_config = kv_policy_config or KVPolicyConfig()
        self.kv_policy: Optional[KVControlPolicy] = None
        if self.kv_policy_config.enabled and kv_targets:
            self.kv_policy = KVControlPolicy(
                client=self.kv_client,
                traffic_monitor=self.traffic_monitor,
                sleep_manager=self.sleep_manager,
                targets=kv_targets,
                config=self.kv_policy_config)
        self.port = port
        self.app = web.Application()
        self.configure_endpoints()
        set_ulimit()

    def configure_endpoints(self):
        """Configure HTTP endpoints"""
        self.app.router.add_post('/v1/completions', self.handle_completion)
        self.app.router.add_post('/v1/chat/completions',
                                 self.handle_chat_completion)
        self.app.router.add_get('/health', self.handle_health)
        self.app.router.add_get('/models', self.handle_list_models)
        self.app.router.add_get('/health/{model_name}',
                                self.handle_model_health)
        self.app.router.add_get('/get_server_info',
                                self.handle_get_server_info)

        # Traffic monitoring endpoints
        self.app.router.add_get('/traffic/stats', self.handle_traffic_stats)
        self.app.router.add_get('/traffic/stats/{model_name}',
                                self.handle_model_traffic_stats)

        # Model idle/active status check endpoints
        self.app.router.add_get('/models/idle', self.handle_list_idle_models)
        self.app.router.add_get('/models/active',
                                self.handle_list_active_models)

        # Sleep management endpoints
        self.app.router.add_get('/sleep/status', self.handle_sleep_status)
        self.app.router.add_get('/sleep/candidates',
                                self.handle_sleep_candidates)
        self.app.router.add_post('/action/sleep/{model_name}',
                                 _ignore_disconnect(self.handle_model_sleep))
        self.app.router.add_post('/action/reconcile_sleep/{model_name}',
                                 self.handle_reconcile_sleep)
        self.app.router.add_post('/action/wakeup/{model_name}',
                                 _ignore_disconnect(self.handle_model_wakeup))

        # kvcached ledger status and control endpoints
        self.app.router.add_get('/kv/status', self.handle_kv_status)
        self.app.router.add_get('/kv/status/{model_name}',
                                self.handle_model_kv_status)
        self.app.router.add_post('/kv/action/{model_name}',
                                 _ignore_disconnect(self.handle_kv_action))

    async def handle_completion(self, request: web.Request) -> web.StreamResponse:
        """Handle completion requests"""
        return await self._proxy_completion_request(request, "/v1/completions",
                                                    "completion")

    async def handle_chat_completion(
        self, request: web.Request) -> web.StreamResponse:
        """Handle chat completion requests"""
        return await self._proxy_completion_request(request,
                                                    "/v1/chat/completions",
                                                    "chat completion")

    async def _proxy_completion_request(self, request: web.Request,
                                        upstream_path: str,
                                        label: str) -> web.StreamResponse:
        """Forward a completion request to the engine picked by the router."""
        try:
            try:
                request_data = await request.json()
            except json.JSONDecodeError as e:
                # Only the client body is the caller's fault: a decode failure of the upstream
                # response must stay a server/gateway error.
                logger.warning(f"Invalid JSON body for {label} request: {e}")
                return _json_error(400, "BadRequestError",
                                   f"Invalid JSON body: {e}")
            model_name = request_data.get('model')

            if not model_name:
                return web.Response(text=json.dumps(
                    {"error": "model parameter is required"}),
                                    status=400,
                                    content_type='application/json')

            # Route the request
            result = await self.router.route_request(model_name, request_data,
                                                     upstream_path)

            if result is None:
                return _json_error(
                    502, "BadGatewayError",
                    f"The router returned no response for model {model_name}")

            # Check if this is a streaming response
            if hasattr(result, 'content') and hasattr(result, 'headers'):
                # This is a streaming response (aiohttp.ClientResponse)
                try:
                    return await self._relay_stream_response(
                        request, result, label)
                except BaseException:
                    # The relay never cleaned up; closing twice is a no-op.
                    await _close_upstream_stream(
                        result,
                        success=False,
                        error_message="Stream relay did not complete")
                    raise

            # This is a regular JSON response
            return web.Response(text=json.dumps(result),
                                status=200,
                                content_type='application/json')

        except RouteError as e:
            logger.error(f"{label} request failed: {e}")
            return web.Response(text=json.dumps(e.payload()),
                                status=e.status,
                                content_type=e.content_type)
        except Exception as e:
            logger.error(f"Error handling {label} request: {str(e)}")
            return _json_error(500, "InternalServerError", str(e))

    async def _relay_stream_response(self, request: web.Request, result: Any,
                                     label: str) -> web.StreamResponse:
        """Relay an upstream streaming response to the downstream client.

        The response is committed as soon as ``prepare()`` writes the status
        line and headers: from that point on a second HTTP response can no
        longer be sent. Returning a fresh ``web.Response`` from the error path
        would append a new status line and headers to the unfinished chunked
        body, which clients cannot parse (#610). A failure after that point
        therefore aborts the connection so the client observes a truncated
        stream; a failure before ``prepare()`` still propagates to the caller
        and becomes a regular JSON error response.
        """
        response = web.StreamResponse(status=result.status,
                                      headers={
                                          'Content-Type':
                                          result.headers.get(
                                              'Content-Type',
                                              'text/event-stream'),
                                          'Cache-Control': 'no-cache',
                                          'Connection': 'keep-alive'
                                      })
        try:
            await response.prepare(request)
        except Exception as e:
            await _close_upstream_stream(
                result,
                success=False,
                error_message=f"Downstream stream not committed: {e}")
            raise

        stream_error: Optional[BaseException] = None
        upstream_aborted = False
        pending = bytearray()
        scan = 0
        try:
            async for chunk in result.content.iter_chunked(1024):
                pending.extend(chunk)
                aborted, scan = _consume_events(pending, scan)
                if aborted:
                    upstream_aborted = True
                await response.write(chunk)

            if _event_was_aborted(bytes(pending)):
                upstream_aborted = True

            # Explicitly close the stream to release the connection/FIFO
            # promptly.
            await response.write_eof()
        except asyncio.CancelledError as e:
            # A cancelled relay is not a finished request; let it propagate.
            stream_error = e
            _abort_downstream_stream(request)
            raise
        except Exception as e:
            stream_error = e
            logger.error(f"Upstream {label} stream failed after the response "
                         f"was committed: {e}")
            _abort_downstream_stream(request)
        finally:
            # The relay is the request: only now is the model done serving it.
            if stream_error is not None:
                error_message = str(stream_error) or type(stream_error).__name__
            elif upstream_aborted:
                error_message = ("Upstream aborted the generation "
                                 "(finish_reason=abort)")
            else:
                error_message = None
            await _close_upstream_stream(
                result,
                success=error_message is None,
                error_message=error_message)

        return response

    async def handle_health(self, request: web.Request) -> web.Response:
        """Handle health check requests"""
        return web.Response(text=json.dumps({"status": "healthy"}),
                            status=200,
                            content_type='application/json')

    async def handle_list_models(self, request: web.Request) -> web.Response:
        """Handle list models requests"""
        try:
            models = self.router.list_models()
            model_info = {}

            for model_name in models:
                endpoint = self.router.get_model_endpoint(model_name)
                model_info[model_name] = {"endpoint": endpoint}

            return web.Response(text=json.dumps({"models": model_info}),
                                status=200,
                                content_type='application/json')

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_model_health(self, request: web.Request) -> web.Response:
        """Handle model health check requests"""
        try:
            model_name = request.match_info['model_name']
            health_status = await self.router.health_check(model_name)

            return web.Response(text=json.dumps({
                "model": model_name,
                "health": health_status
            }),
                                status=200,
                                content_type='application/json')

        except Exception as e:
            logger.error(f"Error checking model health: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_get_server_info(self,
                                     request: web.Request) -> web.Response:
        """Handle get server info requests"""
        # return dummy data
        return web.Response(text=json.dumps({"status": "dummy"}),
                            status=200,
                            content_type='application/json')

    async def handle_traffic_stats(self, request: web.Request) -> web.Response:
        """Handle traffic statistics requests for all models"""
        try:
            # Get optional query parameters
            try:
                window_seconds = int(request.query.get('window', 60))
            except ValueError:
                return _json_error(
                    400, "BadRequestError",
                    f"window must be an integer, got "
                    f"{request.query.get('window')!r}")
            if window_seconds <= 0:
                return _json_error(
                    400, "BadRequestError",
                    f"window must be a positive number of seconds, got "
                    f"{window_seconds}")

            stats = self.traffic_monitor.get_traffic_summary(window_seconds)

            return web.Response(text=json.dumps({
                "traffic_stats":
                stats,
                "window_seconds":
                window_seconds
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting traffic stats: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_model_traffic_stats(self,
                                         request: web.Request) -> web.Response:
        """Handle traffic statistics requests for a specific model"""
        try:
            import urllib.parse
            model_name = urllib.parse.unquote(request.match_info['model_name'])
            try:
                window_seconds = int(request.query.get('window', 60))
            except ValueError:
                return _json_error(
                    400, "BadRequestError",
                    f"window must be an integer, got "
                    f"{request.query.get('window')!r}")
            if window_seconds <= 0:
                return _json_error(
                    400, "BadRequestError",
                    f"window must be a positive number of seconds, got "
                    f"{window_seconds}")

            model_stats = self.traffic_monitor.get_model_stats(model_name)
            if not model_stats:
                return web.Response(text=json.dumps(
                    {"error":
                     f"No traffic data found for model {model_name}"}),
                                    status=404,
                                    content_type='application/json')

            stats = {
                'model_name': model_name,
                'total_requests': model_stats.total_requests,
                'successful_requests': model_stats.successful_requests,
                'failed_requests': model_stats.failed_requests,
                'request_rate': model_stats.get_request_rate(window_seconds),
                'avg_response_time': model_stats.avg_response_time,
                'last_activity_time': model_stats.last_activity_time,
                'idle_time_seconds': model_stats.get_idle_time(),
                'is_idle': model_stats.is_idle()
            }

            return web.Response(text=json.dumps({
                "model_stats":
                stats,
                "window_seconds":
                window_seconds
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting model traffic stats: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_list_idle_models(self,
                                      request: web.Request) -> web.Response:
        """Handle requests for idle models that could be put to sleep"""
        try:
            # Get optional threshold parameter
            try:
                idle_threshold = int(
                    request.query.get(
                        'threshold',
                        self.traffic_monitor.idle_threshold_seconds))
            except ValueError:
                return _json_error(
                    400, "BadRequestError",
                    f"threshold must be an integer, got "
                    f"{request.query.get('threshold')!r}")

            if idle_threshold < 0:
                return _json_error(
                    400, "BadRequestError",
                    f"threshold must be non-negative, got {idle_threshold}")

            idle_models = self.traffic_monitor.get_idle_models(idle_threshold)

            # Get detailed stats for idle models
            idle_model_stats = {}
            for model_name in idle_models:
                model_stats = self.traffic_monitor.get_model_stats(model_name)
                if model_stats:
                    idle_model_stats[model_name] = {
                        'idle_time_seconds': model_stats.get_idle_time(),
                        'total_requests': model_stats.total_requests,
                        'inflight_requests': model_stats.inflight_requests,
                        'last_activity_time': model_stats.last_activity_time
                    }

            return web.Response(text=json.dumps({
                "idle_models":
                idle_models,
                "idle_threshold_seconds":
                idle_threshold,
                "idle_model_details":
                idle_model_stats,
                "idle_models_count":
                len(idle_models)
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting idle models: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_list_active_models(self,
                                        request: web.Request) -> web.Response:
        """Handle requests for active models"""
        try:
            # Get optional threshold parameter
            try:
                idle_threshold = int(
                    request.query.get(
                        'threshold',
                        self.traffic_monitor.idle_threshold_seconds))
                window_seconds = int(request.query.get('window', 60))
            except ValueError:
                return _json_error(
                    400, "BadRequestError",
                    f"threshold and window must be integers, got "
                    f"threshold={request.query.get('threshold')!r}, "
                    f"window={request.query.get('window')!r}")

            if idle_threshold < 0:
                return _json_error(
                    400, "BadRequestError",
                    f"threshold must be non-negative, got {idle_threshold}")
            if window_seconds <= 0:
                return _json_error(
                    400, "BadRequestError",
                    f"window must be a positive number of seconds, got "
                    f"{window_seconds}")

            active_models = self.traffic_monitor.get_active_models(
                idle_threshold)

            # Get detailed stats for active models
            active_model_stats = {}
            for model_name in active_models:
                model_stats = self.traffic_monitor.get_model_stats(model_name)
                if model_stats:
                    active_model_stats[model_name] = {
                        'request_rate':
                        model_stats.get_request_rate(window_seconds),
                        'total_requests':
                        model_stats.total_requests,
                        'inflight_requests':
                        model_stats.inflight_requests,
                        'avg_response_time':
                        model_stats.avg_response_time,
                        'last_activity_time':
                        model_stats.last_activity_time
                    }

            return web.Response(text=json.dumps({
                "active_models":
                active_models,
                "idle_threshold_seconds":
                idle_threshold,
                "window_seconds":
                window_seconds,
                "active_model_details":
                active_model_stats,
                "active_models_count":
                len(active_models)
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting active models: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_sleep_status(self, request: web.Request) -> web.Response:
        """Handle sleep status requests"""
        try:
            sleeping_models = self.sleep_manager.get_sleeping_models()
            candidates = self.sleep_manager.get_sleep_candidates()

            return web.Response(text=json.dumps({
                "sleeping_models":
                sleeping_models,
                "sleep_transitions":
                self.sleep_manager.get_sleep_transitions(),
                "sleep_candidates":
                candidates,
                "auto_sleep_enabled":
                self.sleep_manager.config.auto_sleep_enabled,
                "idle_threshold_seconds":
                self.sleep_manager.config.idle_threshold_seconds,
                "wakeup_on_request":
                self.sleep_manager.config.wakeup_on_request
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting sleep status: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_sleep_candidates(self,
                                      request: web.Request) -> web.Response:
        """Handle requests for models that are candidates for sleep mode"""
        try:
            candidates = self.sleep_manager.get_sleep_candidates()

            # Get detailed info for each candidate
            candidate_details = {}
            for model_name in candidates:
                model_stats = self.traffic_monitor.get_model_stats(model_name)
                if model_stats:
                    candidate_details[model_name] = {
                        'idle_time_seconds': model_stats.get_idle_time(),
                        'total_requests': model_stats.total_requests,
                        'inflight_requests': model_stats.inflight_requests,
                        'last_activity_time': model_stats.last_activity_time,
                        'can_sleep': not model_stats.is_busy()
                    }

            return web.Response(text=json.dumps({
                "sleep_candidates":
                candidates,
                "candidate_details":
                candidate_details,
                "idle_threshold_seconds":
                self.sleep_manager.config.idle_threshold_seconds,
                "auto_sleep_enabled":
                self.sleep_manager.config.auto_sleep_enabled
            }),
                                status=200,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error getting sleep candidates: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_model_sleep(self, request: web.Request) -> web.Response:
        """Handle requests to put a model to sleep"""
        try:
            import urllib.parse
            model_name = urllib.parse.unquote(request.match_info['model_name'])

            # Check if model exists
            if model_name not in self.router.models:
                return web.Response(text=json.dumps(
                    {"error": f"Model {model_name} not found"}),
                                    status=404,
                                    content_type='application/json')

            success = await self.sleep_manager.put_model_to_sleep(model_name,
                                                                  manual=True)

            return web.Response(text=json.dumps({
                "model_name":
                model_name,
                "success":
                success,
                "message":
                f"Model {model_name} sleep request {'successful' if success else 'failed'}"
            }),
                                status=200 if success else 400,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error putting model to sleep: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_reconcile_sleep(self, request: web.Request) -> web.Response:
        """Confirm a lost /sleep reply after independently checking the engine."""
        model = request.match_info["model_name"]
        if model not in self.router.models:
            return web.json_response({"error": f"Model {model} not found"}, status=404)
        if request.content_type != "application/json":
            return web.json_response({"error": "Expected application/json"}, status=415)
        try:
            body = await request.json()
        except (ValueError, LookupError):
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if (not isinstance(body, dict)
                or not isinstance(body.get("transition_id"), str)
                or not body["transition_id"]
                or not isinstance(body.get("offloaded"), bool)):
            return web.json_response(
                {"error": "Expected transition_id and a boolean offloaded"}, status=400)
        confirmed = await self.sleep_manager.reconcile_unknown_sleep(
            model, transition_id=body["transition_id"], offloaded=body["offloaded"])
        if not confirmed:
            return web.json_response(
                {"error": "No matching unknown sleep transition"}, status=409)
        return web.json_response({"model_name": model, "success": True})

    async def handle_model_wakeup(self, request: web.Request) -> web.Response:
        """Handle requests to wake up a sleeping model"""
        try:
            import urllib.parse
            model_name = urllib.parse.unquote(request.match_info['model_name'])
            # Check if model exists
            if model_name not in self.router.models:
                return web.Response(text=json.dumps(
                    {"error": f"Model {model_name} not found"}),
                                    status=404,
                                    content_type='application/json')

            success = await self.sleep_manager.wakeup_model(model_name)

            return web.Response(text=json.dumps({
                "model_name":
                model_name,
                "success":
                success,
                "message":
                f"Model {model_name} wake request {'successful' if success else 'failed'}"
            }),
                                status=200 if success else 400,
                                content_type='application/json')
        except Exception as e:
            logger.error(f"Error waking up model: {e}")
            return web.Response(text=json.dumps({"error": str(e)}),
                                status=500,
                                content_type='application/json')

    async def handle_kv_status(self, request: web.Request) -> web.Response:
        """Return kvcached ledger status for all configured instances."""
        models = list(self.kv_instances)
        statuses = await asyncio.gather(*(
            asyncio.to_thread(self.kv_client.status, self.kv_instances[m])
            for m in models
        ))
        available = (all(s.get("available", False) for s in statuses)
                     if statuses
                     else await asyncio.to_thread(lambda: self.kv_client.available))
        return web.json_response({
            "available": available,
            "instances": dict(zip(models, statuses)),
        })

    async def handle_model_kv_status(self,
                                     request: web.Request) -> web.Response:
        """Return kvcached ledger status for a single configured model."""
        model_name = request.match_info['model_name']
        ipc_name = self.kv_instances.get(model_name)
        if ipc_name is None:
            return _json_error(
                404, "NotFoundError",
                f"Model '{model_name}' has no kvcached ledger configuration")
        status = await asyncio.to_thread(self.kv_client.status, ipc_name)
        return web.json_response({"model_name": model_name, **status})

    async def handle_kv_action(self, request: web.Request) -> web.Response:
        """Update runtime kvcached controls for a configured model."""
        model_name = request.match_info['model_name']
        ipc_name = self.kv_instances.get(model_name)
        if ipc_name is None:
            return _json_error(
                404, "NotFoundError",
                f"Model '{model_name}' has no kvcached ledger configuration")

        try:
            body = await request.json()
        except Exception:
            return _json_error(400, "BadRequestError",
                               "Request body must be valid JSON")
        if not isinstance(body, dict):
            return _json_error(400, "BadRequestError",
                               "Request body must be a JSON object")

        body_copy = dict(body)
        policy = body_copy.pop("policy", None)
        if policy is not None and policy != "auto":
            return _json_error(
                400, "BadRequestError",
                "'policy' must be 'auto'")
        if policy == "auto" and body_copy:
            return _json_error(
                400, "BadRequestError",
                "'policy': 'auto' cannot be combined with control fields")

        kv_policy = getattr(self, "kv_policy", None)
        if policy == "auto":
            if kv_policy is None:
                return _json_error(
                    400, "BadRequestError",
                    "kvcached_policy is not enabled")
            if model_name not in kv_policy.targets:
                return _json_error(
                    400, "BadRequestError",
                    f"Model '{model_name}' is not managed by kvcached_policy")
            async with kv_policy.lock_for(model_name):
                kv_policy.resume(model_name)
            return web.json_response({
                "model_name": model_name,
                "ipc_name": ipc_name,
                "policy": kv_policy.state(model_name),
            })

        async with (kv_policy.lock_for(model_name) if kv_policy is not None
                    else contextlib.nullcontext()):
            try:
                fields = parse_kv_action(body_copy)
                result = await asyncio.to_thread(
                    lambda: self.kv_client.apply(ipc_name, **fields))
            except (ValueError, TypeError, OverflowError) as error:
                return _json_error(400, "BadRequestError", str(error))

            if not result.get("available") or result.get("status") == "unavailable":
                reason = result.get("reason") or "instance is unavailable in kvcached ledger"
                return _json_error(
                    503, "ServiceUnavailableError",
                    f"kvcached control API unavailable: {reason}")

            if kv_policy is not None and (
                    result.get("accepted") or result.get("status") == "partial"
            ):
                kv_policy.release(model_name, "manual /kv/action override")

        status_code = 200 if result.get("accepted") else 409
        payload: Dict[str, Any] = {"model_name": model_name, **result}
        if kv_policy is not None:
            payload["policy"] = kv_policy.state(model_name)
        return web.json_response(payload, status=status_code)

    async def start(self):
        """Start the router server"""
        logger.info(f"Starting router server on port {self.port}")

        # Start traffic monitor and sleep manager
        await self.traffic_monitor.start()
        await self.sleep_manager.start()
        if self.kv_policy is not None:
            await self.kv_policy.start()

        # Start LLM servers based on the configuration
        # await self.router.start_llm_servers()

        # Cancel the handler when its client leaves. That closes the upstream
        # connection, which is how the engine learns to abort the request.
        runner = web.AppRunner(self.app, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, '0.0.0.0', self.port)
        await site.start()
        logger.info(f"Router server started on http://0.0.0.0:{self.port}")

        # Keep the server running
        try:
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            logger.info("Shutting down router server...")
        finally:
            if self.kv_policy is not None:
                await self.kv_policy.stop()
            await self.traffic_monitor.stop()
            await self.sleep_manager.stop()
            await self.router.close()
            await runner.cleanup()




async def main():
    import argparse

    parser = argparse.ArgumentParser(description='LLM Router Server')
    parser.add_argument(
        '--config_path',
        required=True,
        help='Path to YAML configuration file (e.g. example-config.yaml)')
    parser.add_argument('--port',
                        type=int,
                        default=8080,
                        help='Port to run the server on')
    parser.add_argument('--vllm-sleep-mode', choices=('abort', 'wait'),
                        help='Override sleep_manager.vllm_sleep_mode in YAML')

    args = parser.parse_args()

    cfg_path = Path(args.config_path).expanduser().resolve()
    if not cfg_path.is_file():
        raise SystemExit(f"YAML config file not found: {cfg_path}")

    with cfg_path.open("r") as f:
        raw_cfg = yaml.safe_load(f)
    if args.vllm_sleep_mode is not None:
        raw_cfg["sleep_manager"] = raw_cfg.get("sleep_manager") or {}
        raw_cfg["sleep_manager"]["vllm_sleep_mode"] = args.vllm_sleep_mode

    models_mapping = extract_models_mapping(raw_cfg)
    models_config = {"models": models_mapping}

    # Build SleepConfig from YAML
    sleep_config = _extract_sleep_config(raw_cfg)
    kv_instances = extract_kv_instances(raw_cfg)
    kv_policy_config, kv_targets = extract_kv_policy(raw_cfg)
    ledger_dir = resolve_kv_ledger_dir(raw_cfg)
    if ledger_dir is not None:
        os.environ["KVCACHED_PHYSICAL_GROWTH_LOCK_DIR"] = ledger_dir

    server = MultiLLMFrontend(
        port=args.port,
        model_config_json=models_config,
        sleep_config=sleep_config,
        kv_instances=kv_instances,
        kv_targets=kv_targets,
        kv_policy_config=kv_policy_config,
    )
    await server.start()


if __name__ == '__main__':
    asyncio.run(main())
