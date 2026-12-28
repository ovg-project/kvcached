# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Example 05 must use the model's own chat template."""

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/05_multi_agents/multi_agent_example.py"


def test_client_does_not_override_chat_template(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    stubs = {
        "requests": types.ModuleType("requests"),
        "langchain": types.ModuleType("langchain"),
        "langchain.agents": types.SimpleNamespace(create_agent=lambda *a, **k: None),
        "langchain_core": types.ModuleType("langchain_core"),
        "langchain_core.runnables": types.SimpleNamespace(RunnableLambda=lambda fn: fn),
        "langchain_openai": types.SimpleNamespace(ChatOpenAI=FakeChatOpenAI),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("multi_agent_example", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LangChainAgent("ResearchAgent", 12346, "test-model", "test")
    assert "model_kwargs" not in captured
