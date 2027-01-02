# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

import aiohttp
from sleep_manager import SleepManager
from traffic_monitor import TrafficMonitor
from utils import run_to_completion

from kvcached.utils import get_kvcached_logger

if sys.version_info >= (3, 11):
    from asyncio import timeout as request_timeout
else:
    # aiohttp depends on async-timeout on Python 3.10.
    from async_timeout import timeout as request_timeout

logger = get_kvcached_logger()

# Bound the whole request for non-streaming calls. For streams, bound the
# time to response headers and each subsequent gap between reads.
REQUEST_TIMEOUT_SECONDS = 300


@dataclass
class Endpoint:
    host: str
    port: int
    health_check_path: str = "/health"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass
class ModelConfig:
    model_name: str
    endpoint: Endpoint

    def __post_init__(self):
        if not self.endpoint:
            raise ValueError(
                f"No endpoint configured for model {self.model_name}")


class StreamedResponse:
    """An upstream streaming response that is still being served.

    ``session.post()`` resolves when the headers arrive, not when the body
    ends. The frontend relays this object and closes it through
    :meth:`aclose`, which releases the connection and records the end once.
    """

    def __init__(self, response: aiohttp.ClientResponse,
                 on_close: Callable[..., None]):
        self.status = response.status
        self.headers = response.headers
        self.content = response.content
        self._response = response
        self._on_close = on_close
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def aclose(self,
                     *,
                     success: bool = True,
                     error_message: Optional[str] = None) -> None:
        """Release the upstream connection and record the request's end."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._response.release()
        finally:
            self._on_close(success=success, error_message=error_message)

    async def release(self) -> None:
        """Release the connection without claiming the request succeeded."""
        await self.aclose(success=False,
                          error_message="Stream released before completion")


class RouteError(Exception):
    """A routing failure the frontend must translate into an HTTP response."""

    status: int = 500
    error_type: str = "RouterError"
    content_type: str = "application/json"

    def payload(self) -> Any:
        return {
            "error": {
                "message": str(self),
                "type": self.error_type,
                "code": self.status,
            }
        }


class ModelNotFoundError(RouteError):
    """No endpoint is configured for the requested model name."""

    status = 404
    error_type = "NotFoundError"


class BackendUnavailableError(RouteError):
    """The engine cannot be reached right now."""

    status = 503
    error_type = "ServiceUnavailableError"


class GatewayTimeoutError(RouteError):
    """The engine did not answer within the router timeout."""

    status = 504
    error_type = "TimeoutError"


def _media_type(content_type: str | None) -> str:
    """Return a bare media type; aiohttp rejects ``type/subtype; charset=...``."""
    if not content_type:
        return "application/json"
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type or "application/json"


class UpstreamError(RouteError):
    """The engine answered with a non-2xx status; forward it unchanged."""

    def __init__(self,
                 status: int,
                 body: Any,
                 content_type: str = "application/json") -> None:
        self.status = status
        # The upstream header may carry parameters ("application/json; charset=utf-8").
        # web.Response(content_type=...) accepts only the bare media type.
        self.content_type = _media_type(content_type)
        self._body = body
        super().__init__(f"upstream returned HTTP {status}")

    def payload(self) -> Any:
        return self._body


class LLMRouter:

    def __init__(self, models_config: Dict[str, Any], *,
                 sleep_manager: SleepManager, traffic_monitor: TrafficMonitor):
        """Create a router.

        Args:
            models_config: Mapping of model name to endpoint configuration.
            sleep_manager: SleepManager instance to manage model sleep/wake.
            traffic_monitor: TrafficMonitor instance for request statistics.
        """
        self.sleep_manager = sleep_manager
        self.traffic_monitor = traffic_monitor

        self.models: Dict[str, ModelConfig] = {}

        # Use a connector with *no* limit to avoid the default 100 concurrent
        # connections cap in aiohttp.
        self._connector = aiohttp.TCPConnector(limit=0)
        self.session: aiohttp.ClientSession = aiohttp.ClientSession(
            connector=self._connector,
            timeout=aiohttp.ClientTimeout(total=3000),  # sensible default
        )

        self.load_config_from_dict(models_config)
        self.sleep_manager.health_check_path = self._health_check_path

    def _health_check_path(self, model_name: str) -> str:
        model = self.models.get(model_name)
        return model.endpoint.health_check_path if model else "/health"

    def load_config_from_dict(self, config_data: Dict[str, Any]):
        """Load router configuration from an in-memory dictionary.

        This supports two shapes:

        1. The original JSON shape::

               {"models": {
                   "m1": {"endpoint": {"host": "h", "port": 123}},
                   ...
               }}

        2. A flattened variant::

               {"m1": {"host": "h", "port": 123}, ...}
        """

        try:
            self.models = {}

            # Accept either top-level "models" or direct mapping
            models_section = config_data.get("models", config_data)

            for model_name, model_cfg in models_section.items():
                # Support flattened or nested "endpoint" key
                if "endpoint" in model_cfg:
                    ep_cfg = model_cfg["endpoint"]
                else:
                    ep_cfg = model_cfg

                endpoint = Endpoint(
                    host=ep_cfg["host"],
                    port=int(ep_cfg["port"]),
                    health_check_path=ep_cfg.get("health_check_path",
                                                 "/health"),
                )

                self.models[model_name] = ModelConfig(model_name, endpoint)

            logger.info("Loaded configuration for %s models from dict",
                        len(self.models))
        except Exception as e:
            logger.error("Error loading configuration from dict: %s", e)
            raise

    def add_model(self, model_config: ModelConfig):
        """Add a model configuration programmatically"""
        self.models[model_config.model_name] = model_config
        logger.info(f"Added model configuration for {model_config.model_name}")

    def get_endpoint_for_model(self, model_name: str) -> Optional[Endpoint]:
        """Get the endpoint for a given model"""
        if model_name not in self.models:
            logger.warning(f"Model {model_name} not found in configuration")
            return None

        model_config = self.models[model_name]

        return model_config.endpoint

    async def route_request(
        self,
        model_name: str,
        request_data: Dict[str, Any],
        endpoint_path: str = "/v1/completions"
    ) -> Union[Dict[str, Any], "StreamedResponse"]:
        """Route a request to the engine that serves ``model_name``.

        Raises a :class:`RouteError` subclass when the request cannot be
        served, so the frontend can answer with the engine's own status code
        instead of collapsing every failure into a generic 500.
        """
        # Check the name before tracking it: auto-sleep picks idle names from
        # the traffic stats, and clients could add any number of them.
        endpoint = self.get_endpoint_for_model(model_name)
        if not endpoint:
            raise ModelNotFoundError(
                f"Model {model_name!r} is not configured")

        # Record request start for traffic monitoring
        request_stats = self.traffic_monitor.record_request_start(
            model_name, endpoint_path)

        # The sleep list lives in memory: confirm it against the engine so a
        # sleep the controller missed (timeout, restart) is not routed blind.
        # These awaits can be cancelled by a client that leaves: the request
        # must not stay counted in flight.
        try:
            await self.sleep_manager.resync_sleep_state_if_needed(model_name)
            wakeup_success = True
            # Check if model is sleeping and try to wake it up
            if self.sleep_manager.is_model_sleeping_or_transitioning(
                    model_name):
                logger.info(
                    f"Model {model_name} is sleeping, attempting to wake up for request"
                )
                # Other requests need the wake too, and an SGLang wake cut off
                # halfway starts over, so it outlives this client.
                wakeup_success = await run_to_completion(
                    self.sleep_manager.handle_model_wakeup_on_request(
                        model_name))
        except asyncio.CancelledError:
            self.traffic_monitor.record_request_end(
                request_stats, success=False, error_message="Request cancelled")
            raise
        if not wakeup_success:
            self.traffic_monitor.record_request_end(
                request_stats,
                success=False,
                error_message=
                f"Failed to wake up sleeping model {model_name}")
            raise BackendUnavailableError(
                f"Failed to wake up sleeping model {model_name}")

        if self.session is None or self.session.closed:
            self.traffic_monitor.record_request_end(
                request_stats,
                success=False,
                error_message="Session not initialized")
            raise BackendUnavailableError("Router session is not initialized")

        try:
            url = f"{endpoint.base_url}{endpoint_path}"

            # Check if this is a streaming request
            is_streaming = request_data.get('stream', False)

            if is_streaming:
                # sock_read starts after the upload. Keep the deadline through
                # the upload and any buffered error, then let the relay read
                # a successful stream with only the idle timeout.
                timeout = aiohttp.ClientTimeout(
                    connect=REQUEST_TIMEOUT_SECONDS,
                    sock_read=REQUEST_TIMEOUT_SECONDS)
                async with request_timeout(REQUEST_TIMEOUT_SECONDS):
                    response = await self.session.post(
                        url, json=request_data, timeout=timeout)
                    if response.status == 200:
                        logger.info(
                            f"Successfully routed streaming request for model {model_name} to {endpoint.base_url}"
                        )
                        # The body is still being generated; the relay ends it.
                        return StreamedResponse(
                            response,
                            lambda **kwargs: self.traffic_monitor.record_request_end(
                                request_stats, **kwargs))

                    try:
                        body, content_type = await self._read_error_body(response)
                    finally:
                        await response.release()
                logger.error(
                    f"Streaming request failed with status {response.status}: {body}"
                )
                self.traffic_monitor.record_request_end(
                    request_stats,
                    success=False,
                    error_message=f"HTTP {response.status}: {body}")
                raise UpstreamError(response.status, body, content_type)

            # For non-streaming requests, handle as before
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
            async with self.session.post(url,
                                         json=request_data,
                                         timeout=timeout) as response:
                if response.status == 200:
                    result = await response.json()
                    logger.info(
                        f"Successfully routed request for model {model_name} to {endpoint.base_url}"
                    )
                    self.traffic_monitor.record_request_end(request_stats,
                                                            success=True)
                    return result

                body, content_type = await self._read_error_body(response)
                logger.error(
                    f"Request failed with status {response.status}: {body}")
                self.traffic_monitor.record_request_end(
                    request_stats,
                    success=False,
                    error_message=f"HTTP {response.status}: {body}")
                raise UpstreamError(response.status, body, content_type)

        except asyncio.CancelledError:
            self.traffic_monitor.record_request_end(
                request_stats, success=False, error_message="Request cancelled")
            raise
        except asyncio.TimeoutError as exc:
            logger.error(
                f"Request timeout for model {model_name} at {endpoint.base_url}"
            )
            self.traffic_monitor.record_request_end(
                request_stats, success=False, error_message="Request timeout")
            raise GatewayTimeoutError(
                f"Request to {endpoint.base_url} timed out") from exc
        except aiohttp.ClientError as exc:
            logger.error(
                f"Cannot reach {endpoint.base_url} for model {model_name}: {exc}"
            )
            self.traffic_monitor.record_request_end(
                request_stats, success=False, error_message=str(exc))
            raise BackendUnavailableError(
                f"{endpoint.base_url} is unreachable: {exc}") from exc
        except RouteError:
            raise
        except Exception:
            self.traffic_monitor.record_request_end(
                request_stats,
                success=False,
                error_message="Unexpected routing error")
            raise

    @staticmethod
    async def _read_error_body(response: aiohttp.ClientResponse) -> tuple[Any, str]:
        """Return the engine's error payload and the media type to answer with.

        A JSON body keeps its (parameter-stripped) media type. A non-JSON body is wrapped in the
        OpenAI error schema, so the response must be labeled ``application/json``.
        """
        try:
            return await response.json(content_type=None), _media_type(
                response.headers.get("Content-Type"))
        except (TypeError, ValueError):
            text = await response.text()
            return {
                "error": {
                    "message": text[:2000],
                    "type": response.headers.get("Content-Type", "text/plain"),
                    "code": response.status,
                }
            }, "application/json"

    async def health_check(
            self, model_name: str
    ) -> Union[Dict[str, bool], Dict[str, Dict[str, bool]]]:
        """Return endpoint health for one model or a mapping by model."""
        if model_name == "all":
            return {name: await self._model_health(name) for name in self.models}
        return await self._model_health(model_name)

    async def _model_health(self, model_name: str) -> Dict[str, bool]:
        if model_name not in self.models:
            return {}

        model_config = self.models[model_name]
        health_status = {}

        if self.session is None or self.session.closed:
            raise Exception("Session not initialized")

        endpoint = model_config.endpoint

        async def check_awake() -> bool:
            # Skip ordinary probes, but let SleepManager identify a replacement
            # before treating a sleeping SGLang endpoint as unavailable.
            if self.sleep_manager.is_model_sleeping_or_transitioning(model_name):
                return False
            url = f"{endpoint.base_url}{endpoint.health_check_path}"
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as response:
                return response.status == 200

        try:
            health_status[endpoint.base_url] = await self.sleep_manager.check_model_health(
                model_name, check_awake)
        except Exception as e:
            logger.warning(f"Health check failed for {endpoint.base_url}: {e}")
            health_status[endpoint.base_url] = False

        return health_status

    async def close(self):
        """Close the HTTP session"""
        if self.session and not self.session.closed:
            await self.session.close()
        if not self._connector.closed:
            await self._connector.close()

    def list_models(self) -> List[str]:
        """List all configured models"""
        return list(self.models.keys())

    def get_model_endpoint(self, model_name: str) -> Optional[str]:
        """Get the endpoint for a specific model"""
        if model_name not in self.models:
            return None

        return self.models[model_name].endpoint.base_url
