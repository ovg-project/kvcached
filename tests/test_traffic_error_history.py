# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Request history keeps a bounded copy of upstream error bodies."""

import sys
from contextlib import nullcontext
from importlib.util import find_spec
from types import ModuleType
from unittest.mock import patch


def test_request_history_bounds_error_message():
    # Keep the torch stub and modules that import it local to this test.
    missing_torch = "torch" not in sys.modules and find_spec("torch") is None
    imports = (patch.dict(sys.modules, torch=ModuleType("torch"))
               if missing_torch else nullcontext())
    with imports:
        from controller.traffic_monitor import TrafficMonitor

    monitor = TrafficMonitor()
    stats = monitor.record_request_start("model", "/v1/completions")
    monitor.record_request_end(
        stats, success=False, error_message="HTTP 400: " + "x" * 100_000)
    assert stats.error_message is not None
    assert len(stats.error_message) <= 2000
    assert stats.error_message.startswith("HTTP 400: ")

    short = monitor.record_request_start("model", "/v1/completions")
    monitor.record_request_end(
        short, success=False, error_message="HTTP 500: boom")
    assert short.error_message == "HTTP 500: boom"
