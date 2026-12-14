# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the controller proxy's streaming error path (#610).

Once ``StreamResponse.prepare()`` has written the status line and headers, a
second HTTP response can no longer be sent. Returning a fresh
``web.Response(status=500)`` after an upstream stream failure appends a new
status line and headers to the unfinished chunked body, which clients fail to
parse: aiohttp C-parser clients hang until their own timeout and Python-parser
clients report invalid chunk framing. The proxy must instead truncate the
committed stream and let the client observe the failure.
"""

import asyncio
import functools
import json
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.abc import AbstractResolver
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "controller"))

import frontend as frontend_module  # noqa: E402

COMPLETION_ENDPOINTS = ["/v1/completions", "/v1/chat/completions"]


class _FakeContent:
    """Stand-in for ``aiohttp.StreamReader`` exposed by a backend response."""

    def __init__(self, chunks, error=None):
        self._chunks = list(chunks)
        self._error = error

    async def iter_chunked(self, size):
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error


class _FakeUpstreamResponse:
    """Minimal aiohttp ``ClientResponse`` the router would hand back."""

    status = 200
    headers = {"Content-Type": "text/event-stream"}

    def __init__(self, chunks, error=None):
        self.content = _FakeContent(chunks, error)
        self.released = False

    async def release(self):
        self.released = True


class _FakeRouter:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error
        self.calls = []

    async def route_request(self, model, data, path):
        self.calls.append((model, path))
        if self._error is not None:
            raise self._error
        return self._result


@asynccontextmanager
async def _running_frontend(router):
    """Serve the two completion handlers over a real aiohttp socket."""
    frontend = object.__new__(frontend_module.MultiLLMFrontend)
    frontend.router = router

    app = web.Application()
    app.router.add_post("/v1/completions", frontend.handle_completion)
    app.router.add_post("/v1/chat/completions", frontend.handle_chat_completion)

    server = TestServer(app)
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


async def _post_raw(port, path, payload, timeout=5.0):
    """POST with a hand-written HTTP request and return the raw response bytes."""
    body = json.dumps(payload).encode()
    head = (f"POST {path} HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Connection: close\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(head + body)
    await writer.drain()

    raw = b""
    try:
        while True:
            chunk = await asyncio.wait_for(reader.read(65536), timeout=timeout)
            if not chunk:
                break
            raw += chunk
    except (asyncio.TimeoutError, ConnectionResetError):
        pass
    writer.close()
    return raw


@pytest.mark.parametrize("path", COMPLETION_ENDPOINTS)
async def test_upstream_failure_after_headers_emits_one_response(path):
    """A failed upstream stream must not append a second HTTP response."""
    upstream = _FakeUpstreamResponse([b'data: {"choices": []}\n\n'],
                                     error=ConnectionResetError("upstream closed"))
    async with _running_frontend(_FakeRouter(upstream)) as port:
        raw = await _post_raw(port, path, {"model": "m", "prompt": "hi"})

    assert raw.count(b"HTTP/1.1 ") == 1, raw
    assert b"200 OK" in raw
    assert b"500 Internal Server Error" not in raw
    assert b'data: {"choices": []}' in raw
    # The body stays truncated: completing the chunked encoding would make
    # clients mistake a partial answer for a finished one.
    assert not raw.endswith(b"0\r\n\r\n"), raw
    assert upstream.released, "the upstream response must be released"


@pytest.mark.parametrize("path", COMPLETION_ENDPOINTS)
async def test_successful_stream_is_relayed_and_terminated(path):
    """The healthy path still relays every chunk and ends the chunked body."""
    upstream = _FakeUpstreamResponse([b"data: 1\n\n", b"data: 2\n\n"])
    async with _running_frontend(_FakeRouter(upstream)) as port:
        raw = await _post_raw(port, path, {"model": "m", "prompt": "hi"})

    assert raw.count(b"HTTP/1.1 ") == 1, raw
    assert b"data: 1" in raw and b"data: 2" in raw
    assert raw.endswith(b"0\r\n\r\n"), raw
    assert upstream.released


async def test_failure_before_headers_still_returns_json_error():
    """Errors raised before prepare() keep the ordinary JSON error response."""
    router = _FakeRouter(error=RuntimeError("routing failed"))
    async with _running_frontend(router) as port:
        raw = await _post_raw(port, "/v1/completions", {"model": "m", "prompt": "hi"})

    assert raw.count(b"HTTP/1.1 ") == 1, raw
    assert b"500 Internal Server Error" in raw
    assert b"routing failed" in raw


async def test_missing_model_is_rejected_before_routing():
    """A request without a model never reaches the router or a stream."""
    router = _FakeRouter(_FakeUpstreamResponse([]))
    async with _running_frontend(router) as port:
        raw = await _post_raw(port, "/v1/completions", {"prompt": "hi"})

    assert b"400 Bad Request" in raw
    assert b"model parameter is required" in raw
    assert router.calls == []


# --- Request lifetime for streaming responses -------------------------------
#
# ``session.post()`` resolves when the response headers arrive, not when the
# body ends. A streaming request is therefore only half over when the router
# returns it, and the model is still generating while the proxy relays. The
# request must stay in flight until the relay finishes: the sleep manager
# nominates idle models for a sleep call, and vLLM's sleep in abort mode kills
# whatever is running.

from router import LLMRouter  # noqa: E402
from sleep_manager import SleepConfig, SleepManager  # noqa: E402
from traffic_monitor import TrafficMonitor  # noqa: E402


class _ObservingContent:
    """Streams chunks while reporting the monitor's view of the request."""

    def __init__(self, chunks, observe, error=None):
        self._chunks = chunks
        self._observe = observe
        self._error = error

    async def iter_chunked(self, size):
        for chunk in self._chunks:
            self._observe()
            yield chunk
        if self._error is not None:
            raise self._error
        self._observe()


class _FakeBackendResponse(_FakeUpstreamResponse):
    """A backend response whose body is the observing content above."""

    def __init__(self, content):
        self.content = content
        self.released = False


class _FakeSession:
    """Stands in for ``aiohttp.ClientSession`` so the router wraps its own
    ``StreamedResponse`` around a body we control chunk by chunk."""

    closed = False

    def __init__(self, response):
        self._response = response

    async def post(self, url, json=None, timeout=None):
        return self._response


@asynccontextmanager
async def _live_router_frontend(monitor, backend_response):
    """A real LLMRouter and the real proxy, over a fake backend connection."""
    sleep_manager = SleepManager(SleepConfig(idle_threshold_seconds=0),
                                 traffic_monitor=monitor)
    router = LLMRouter(
        {"models": {"m": {"endpoint": {"host": "127.0.0.1", "port": 1}}}},
        sleep_manager=sleep_manager,
        traffic_monitor=monitor,
    )
    real_session = router.session
    router.session = _FakeSession(backend_response)

    frontend = object.__new__(frontend_module.MultiLLMFrontend)
    frontend.router = router
    app = web.Application()
    app.router.add_post("/v1/completions", frontend.handle_completion)
    server = TestServer(app)
    await server.start_server()
    try:
        yield router, server.port, sleep_manager
    finally:
        await server.close()
        router.session = real_session
        await router.close()


async def _post_stream(port, path="/v1/completions"):
    """POST a streaming request; a truncated body is reported, not raised."""
    url = f"http://127.0.0.1:{port}{path}"
    chunks = []
    error = None
    async with aiohttp.ClientSession() as session:
        async with session.post(url, json={"model": "m", "stream": True}) as resp:
            status = resp.status
            try:
                async for chunk in resp.content.iter_chunked(1024):
                    chunks.append(chunk)
            except aiohttp.ClientPayloadError as exc:
                error = exc
    return status, b"".join(chunks), error


async def test_streaming_request_stays_in_flight_until_the_relay_ends():
    """While the body is relayed the model is busy; only the relay ends it."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)
    seen: "list[tuple[int, int]]" = []

    def observe():
        stats = monitor.get_model_stats("m")
        # (-1, -1) means the model is not tracked at all.
        seen.append((-1, -1) if stats is None
                    else (stats.inflight_requests, stats.total_requests))

    content = _ObservingContent([b"data: 1\n\n", b"data: 2\n\n"], observe)
    backend = _FakeBackendResponse(content)

    async with _live_router_frontend(monitor, backend) as (_, port, _sleep):
        status, body, error = await _post_stream(port)

    assert status == 200
    assert error is None
    assert body == b"data: 1\n\ndata: 2\n\n"

    # Every mid-relay observation: in flight, not yet completed. Recording the
    # end at header time would show (0, 1) here.
    assert seen, "the body must have been relayed in chunks"
    assert set(seen) == {(1, 0)}, seen

    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert stats.total_requests == 1
    assert stats.successful_requests == 1
    assert stats.failed_requests == 0
    assert backend.released, "the upstream connection must be released"


async def test_a_sleep_candidate_is_never_a_streaming_model():
    """The candidate list stays empty for as long as a stream is running."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)
    candidates = []

    def observe():
        candidates.append(monitor.get_idle_models(0))

    content = _ObservingContent([b"data: 1\n\n", b"data: 2\n\n"], observe)
    backend = _FakeBackendResponse(content)

    async with _live_router_frontend(monitor, backend) as (_, port, sleep_manager):
        await _post_stream(port)
        # A zero-second threshold: the model becomes a candidate immediately
        # after the stream finishes, and only then.
        assert sleep_manager.get_sleep_candidates() == ["m"]

    assert candidates and all(c == [] for c in candidates), candidates


async def test_failed_stream_records_a_failure_and_clears_the_in_flight_count():
    """A stream that breaks mid-body is a failed request, not a silent one."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)

    def observe():
        pass

    content = _ObservingContent([b"data: 1\n\n"], observe,
                                error=ConnectionResetError("upstream closed"))
    backend = _FakeBackendResponse(content)

    async with _live_router_frontend(monitor, backend) as (_, port, _):
        status, body, error = await _post_stream(port)

    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert stats.total_requests == 1
    assert stats.successful_requests == 0
    assert stats.failed_requests == 1
    assert backend.released
    # Headers were already committed, so the client observes a truncated body
    # rather than a second HTTP response.
    assert status == 200
    assert body == b"data: 1\n\n"
    assert error is not None


async def test_a_cancelled_relay_is_recorded_as_a_failure():
    """Cancelling the relay must not look like a completed request."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)

    def observe():
        pass

    content = _ObservingContent([b"data: 1\n\n"], observe,
                                error=asyncio.CancelledError())
    backend = _FakeBackendResponse(content)

    async with _live_router_frontend(monitor, backend) as (_, port, _):
        status, body, error = await _post_stream(port)

    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert stats.total_requests == 1
    assert stats.successful_requests == 0
    assert stats.failed_requests == 1
    assert backend.released
    assert status == 200
    assert body == b"data: 1\n\n"
    assert error is not None


async def test_a_relay_that_never_starts_leaves_no_request_in_flight(
        monkeypatch):
    """A failure between routing and the relay must still release the stream."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)

    def boom(*args, **kwargs):
        raise RuntimeError("downstream header construction failed")

    backend = _FakeBackendResponse(_ObservingContent([b"data: 1\n\n"], lambda: None))
    monkeypatch.setattr(frontend_module.web, "StreamResponse", boom)

    async with _live_router_frontend(monitor, backend) as (_, port, sleep_manager):
        status, _body, _error = await _post_stream(port)
        # Released, so the model is not pinned busy for the rest of its life.
        assert sleep_manager.get_sleep_candidates() == ["m"]

    assert status == 500
    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert backend.released


async def test_an_aborted_generation_is_recorded_as_a_failure():
    """``finish_reason: "abort"`` is a killed generation, not a success."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)
    chunks = [
        b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n',
        b'data: {"choices": [{"delta": {}, "finish_reason": "abort"}]}\n\n',
    ]
    backend = _FakeBackendResponse(_ObservingContent(chunks, lambda: None))

    async with _live_router_frontend(monitor, backend) as (_, port, _):
        status, body, error = await _post_stream(port)

    assert status == 200
    assert error is None
    # The client still gets exactly what the engine sent.
    assert body == b"".join(chunks)

    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert stats.total_requests == 1
    assert stats.successful_requests == 0
    assert stats.failed_requests == 1


async def test_a_split_abort_event_is_still_recorded_as_a_failure():
    """The abort marker may straddle two reads; detect it on the full event."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)
    chunks = [
        b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n',
        b'data: {"choices": [{"delta": {}, "finish_reas',
        b'on": "abort"}]}\n\n',
    ]
    backend = _FakeBackendResponse(_ObservingContent(chunks, lambda: None))

    async with _live_router_frontend(monitor, backend) as (_, port, _):
        status, body, error = await _post_stream(port)

    assert status == 200
    assert error is None
    assert body == b"".join(chunks)

    stats = monitor.get_model_stats("m")
    assert stats.inflight_requests == 0
    assert stats.total_requests == 1
    assert stats.successful_requests == 0
    assert stats.failed_requests == 1


async def test_abort_mentioned_inside_generated_text_is_not_a_failure():
    """Only the structural field counts; escaped content is just text."""
    monitor = TrafficMonitor(idle_threshold_seconds=0)
    chunks = [
        b'data: {"choices": [{"delta": {"content": '
        b'"\\"finish_reason\\": \\"abort\\""}}]}\n\n',
        b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n',
    ]
    backend = _FakeBackendResponse(_ObservingContent(chunks, lambda: None))

    async with _live_router_frontend(monitor, backend) as (_, port, _):
        await _post_stream(port)

    stats = monitor.get_model_stats("m")
    assert stats.successful_requests == 1
    assert stats.failed_requests == 0


def test_crlf_event_is_consumed_and_detected():
    """A CRLF-terminated event is consumed at its blank line."""
    buffer = bytearray(
        b'data: {"choices": [{"finish_reason": "abort"}]}\r\n\r\n')
    assert frontend_module._events_aborted(buffer)
    assert not buffer


def test_split_crlf_blank_line_is_consumed():
    """A CRLF blank line split across reads is still consumed."""
    buffer = bytearray(
        b'data: {"choices": [{"finish_reason": "abort"}]}\r')
    aborted, scan = frontend_module._consume_events(buffer, 0)
    assert not aborted
    buffer.extend(b'\n\r\n')
    aborted, _ = frontend_module._consume_events(buffer, scan)
    assert aborted
    assert not buffer


def test_cr_only_event_is_consumed_and_detected():
    """A CR-terminated event is consumed at its blank line."""
    buffer = bytearray(
        b'data: {"choices": [{"finish_reason": "abort"}]}\r\r')
    assert frontend_module._events_aborted(buffer)
    assert not buffer


def test_whitespace_after_finish_reason_colon_is_still_abort():
    """JSON whitespace after the colon must not change the result."""
    buffer = bytearray(
        b'data: {"choices": [{"finish_reason":\t"abort"}]}\n\n')
    assert frontend_module._events_aborted(buffer)
    assert not buffer


def test_multiple_data_lines_are_joined_before_parsing():
    """Multiple data lines in one event are joined before decoding."""
    buffer = bytearray(
        b'data: {"choices": [{"finish_reason":\n'
        b'data: "abort"}]}\n\n')
    assert frontend_module._events_aborted(buffer)
    assert not buffer


# --- Stream timeout ----------------------------------------------------------
#
# aiohttp's total timeout also covers reading the body, so the router's
# 5-minute total cut off any stream that was still generating at 5 minutes.
# Bound the time to response headers, then the gaps between chunks.

import router as router_module  # noqa: E402


@asynccontextmanager
async def _engine_stream(gaps, host="127.0.0.1", status=200):
    """A real engine that sends one event after each gap, in seconds."""

    async def generate(request):
        await request.read()
        response = web.StreamResponse(
            status=status, headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for i, gap in enumerate(gaps):
            await asyncio.sleep(gap)
            await response.write(f"data: {i}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/completions", generate)
    server = TestServer(app)
    await server.start_server()
    router = LLMRouter(
        {"models": {"m": {"endpoint": {"host": host,
                                       "port": server.port}}}},
        sleep_manager=SleepManager(SleepConfig(),
                                   traffic_monitor=TrafficMonitor()),
        traffic_monitor=TrafficMonitor(),
    )
    try:
        yield router
    finally:
        await router.close()
        await server.close()


async def test_a_stream_may_outlast_the_request_timeout(monkeypatch):
    monkeypatch.setattr(router_module, "REQUEST_TIMEOUT_SECONDS", 0.3)
    # 0.9 s in all, but never quiet for 0.3 s.
    async with _engine_stream([0.03] * 30) as router:
        stream = await router.route_request("m", {"model": "m", "stream": True})
        body = b"".join([c async for c in stream.content.iter_chunked(1024)])
        await stream.aclose()

    assert body.endswith(b"data: 29\n\ndata: [DONE]\n\n")


async def test_a_quiet_stream_still_times_out(monkeypatch):
    monkeypatch.setattr(router_module, "REQUEST_TIMEOUT_SECONDS", 0.3)
    async with _engine_stream([0, 1.0]) as router:
        stream = await router.route_request("m", {"model": "m", "stream": True})
        with pytest.raises(asyncio.TimeoutError):
            async for _ in stream.content.iter_chunked(1024):
                pass
        await stream.aclose(success=False)


async def test_stream_error_body_keeps_the_request_deadline(monkeypatch):
    monkeypatch.setattr(router_module, "REQUEST_TIMEOUT_SECONDS", 0.3)
    # Errors are buffered before the frontend can reply to the caller.
    async with _engine_stream([0.03] * 30, status=503) as router:
        with pytest.raises(router_module.GatewayTimeoutError):
            await router.route_request("m", {"model": "m", "stream": True})


async def test_cancellation_as_stream_headers_arrive(monkeypatch):
    monitor = TrafficMonitor()
    started = asyncio.Event()
    headers = asyncio.get_running_loop().create_future()

    async def post(self, *args, **kwargs):
        started.set()
        return await headers

    monkeypatch.setattr(_FakeSession, "post", post)
    async with _live_router_frontend(monitor, None) as (router, _, _):
        task = asyncio.create_task(
            router.route_request("m", {"model": "m", "stream": True}))
        await asyncio.wait_for(started.wait(), timeout=5)
        headers.set_result(_FakeUpstreamResponse([]))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        stats = monitor.get_model_stats("m")
        assert stats is not None and stats.failed_requests == 1
        assert stats.inflight_requests == 0


async def test_stalled_stream_upload_times_out_before_headers(monkeypatch):
    monkeypatch.setattr(router_module, "REQUEST_TIMEOUT_SECONDS", 0.3)
    uploading = asyncio.Event()

    async def stall_upload(session, context, params):
        # The connection is established, but aiohttp hasn't started its
        # socket read timer yet. Hold the body until the router cancels it.
        uploading.set()
        await asyncio.sleep(1.0)

    trace = aiohttp.TraceConfig()
    trace.on_request_chunk_sent.append(stall_upload)
    monkeypatch.setattr(
        aiohttp, "ClientSession",
        functools.partial(aiohttp.ClientSession, trace_configs=[trace]))
    async with _engine_stream([0]) as router:
        with pytest.raises(router_module.GatewayTimeoutError):
            await router.route_request("m", {"model": "m", "stream": True})
        assert uploading.is_set()
        stats = router.traffic_monitor.get_model_stats("m")
        assert stats is not None and stats.failed_requests == 1
        assert stats.inflight_requests == 0


class _SlowResolver(AbstractResolver):
    """Resolves any hostname to 127.0.0.1, after a delay in seconds."""

    def __init__(self, delay):
        self._delay = delay

    async def resolve(self, host, port=0, family=socket.AF_INET):
        await asyncio.sleep(self._delay)
        return [{"hostname": host, "host": "127.0.0.1", "port": port,
                 "family": socket.AF_INET, "proto": 0,
                 "flags": socket.AI_NUMERICHOST}]

    async def close(self):
        pass


async def test_a_slow_hostname_lookup_still_times_out(monkeypatch):
    monkeypatch.setattr(router_module, "REQUEST_TIMEOUT_SECONDS", 0.3)
    # The router's connector resolves hostnames with this resolver.
    monkeypatch.setattr(
        aiohttp, "TCPConnector",
        functools.partial(aiohttp.TCPConnector, resolver=_SlowResolver(1.0)))
    async with _engine_stream([0], host="engine.test") as router:
        with pytest.raises(router_module.GatewayTimeoutError):
            await router.route_request("m", {"model": "m", "stream": True})
