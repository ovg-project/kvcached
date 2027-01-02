# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Bind SGLang memory operations to one HTTP server lifetime."""

import asyncio
from functools import wraps
from types import ModuleType
from uuid import uuid4

INSTANCE_HEADER = "X-KVCached-Instance-ID"
_HEADER = INSTANCE_HEADER.lower().encode()
_STATE_HEADER = b"x-kvcached-memory-state"
_RELEASED_HEADER = b"x-kvcached-memory-released"
_pending_probes: set = set()


def _route_path(scope: dict) -> str:
    """Uvicorn may include the ASGI root path in the request path."""
    path = scope.get("path", "")
    root_path = scope.get("root_path", "")
    # Uvicorn concatenates the root and route even when both supply a slash.
    if root_path.endswith("/") and path.startswith(root_path + "/"):
        return path[len(root_path):]
    prefix = root_path.rstrip("/")
    if prefix and (path == prefix or path.startswith(prefix + "/")):
        return path[len(prefix):] or "/"
    return path


def patch_http_server(server: ModuleType) -> None:
    setup = server._setup_and_run_http_server

    @wraps(setup)
    def setup_with_id(server_args, tokenizer_manager, template_manager, port_args,
                      scheduler_infos, *args, **kwargs):
        # SGLang passes this dict to every tokenizer worker, including spawned
        # workers. Generate a fallback once here, never in a worker or request.
        instance_id = getattr(port_args, "instance_id", None) or uuid4().hex
        scheduler_infos[0]["kvcached_instance_id"] = instance_id
        return setup(server_args, tokenizer_manager, template_manager, port_args,
                     scheduler_infos, *args, **kwargs)

    setattr(server, "_setup_and_run_http_server", setup_with_id)

    def instance_headers(app):
        async def middleware(scope, receive, send):
            path = _route_path(scope)
            restore = path in ("/resume_memory_occupation", "/update_weights_from_disk")
            known = restore or path in ("/release_memory_occupation", "/model_info",
                                         "/health", "/health_generate", "/ready")
            if not known and scope.get("method") != "GET":
                return await app(scope, receive, send)
            expected = next((value for name, value in scope.get("headers", ())
                             if name.lower() == _HEADER), None)
            # A custom health path is identified by the controller's expected ID.
            if not known and expected is None:
                return await app(scope, receive, send)

            state = server.get_global_state()
            instance = state.scheduler_info["kvcached_instance_id"].encode()
            # The process can change again before a health check or restore.
            if expected is not None and expected != instance:
                return await server.Response(status_code=409)(scope, receive, send)
            if restore:
                return await app(scope, receive, send)

            # A released engine may be UnHealthy precisely because it cannot
            # generate. Keep its identity available so it can be resumed.
            manager = state.tokenizer_manager
            if path == "/model_info" and (
                manager.server_status == server.ServerStatus.Starting or manager.gracefully_exit
            ):
                return await app(scope, receive, send)
            released = None
            asked = any(name.lower() == _STATE_HEADER for name, _ in scope.get("headers", ()))
            get_state = getattr(manager, "get_internal_state", None)
            if path == "/model_info" and asked and get_state is not None:
                try:
                    probe = asyncio.create_task(get_state())
                    _pending_probes.add(probe)
                    probe.add_done_callback(_pending_probes.discard)
                    probe.add_done_callback(lambda t: None if t.cancelled() else t.exception())
                    states = await asyncio.wait_for(asyncio.shield(probe), 1)
                    released = "1" if any(s.get("offload_tags") for s in states) else "0"
                except Exception:
                    released = "unknown"

            async def send_with_id(message):
                if message["type"] == "http.response.start" and message["status"] == 200:
                    headers = list(message.get("headers") or ())
                    headers.append((_HEADER, instance))
                    if released is not None:
                        headers.append((_RELEASED_HEADER, released.encode()))
                    message = {**message, "headers": headers}
                await send(message)

            return await app(scope, receive, send_with_id)

        return middleware

    server.app.add_middleware(instance_headers)
