# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Request history keeps a bounded copy of upstream error bodies."""

import sys
import types

try:
    import torch  # noqa: F401
except ImportError:
    # The traffic monitor only needs kvcached's logger, not torch itself.
    sys.modules["torch"] = types.ModuleType("torch")

from controller.traffic_monitor import TrafficMonitor


def test_request_history_bounds_error_message():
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
