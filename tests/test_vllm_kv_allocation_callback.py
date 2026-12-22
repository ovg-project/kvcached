# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Exercise the runner boundary without installing vLLM or CUDA."""

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from kvcached.integration.vllm import model_runner_v2 as adapter


@pytest.mark.parametrize("packed,callback", [(True, True), (False, True), (True, False)])
def test_runner_selects_one_allocation_hook(monkeypatch, packed, callback):
    def shared(*args, allocate=None):
        return allocate(512) if allocate is not None else "native"

    attention = SimpleNamespace(allocate_kv_cache=shared)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", SimpleNamespace(attn_utils=attention))
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setattr(adapter, "CONTIGUOUS_LAYOUT", packed)
    monkeypatch.setattr(adapter, "allocate_kv_cache", lambda *_: "legacy")
    events = []

    @contextmanager
    def pool():
        events.append("enter")
        try:
            yield
        finally:
            events.append("leave")

    def reserve(config, device, layout, sizes, size):
        assert (config, device, layout, sizes, size) == ("config", "gpu", "BLNHC", [16], 512)
        events.append("reserve")
        return "packed"

    monkeypatch.setattr(adapter, "_allocate_packed_buffer", reserve)

    def init(*args, kv_cache_allocation_context, allocate=None):
        with kv_cache_allocation_context:
            return attention.allocate_kv_cache(*args, allocate=allocate)

    class Runner:
        def initialize_kv_cache(self, config, is_profiling=False, kv_cache_allocation_context=None, **kwargs):
            engine = SimpleNamespace(cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: "BLNHC"))
            return module.init_kv_cache(
                {}, config, "gpu", [16], engine,
                kv_cache_allocation_context=kv_cache_allocation_context or nullcontext(), **kwargs,
            )

    module = SimpleNamespace(
        GPUModelRunner=Runner, init_attn_backend=lambda: None,
        init_kv_cache=init if callback else lambda *args, **kwargs: attention.allocate_kv_cache(*args),
    )
    runner = Runner()
    assert adapter.ModelRunnerV2Patch().apply(module)
    assert (attention.allocate_kv_cache is shared) == (packed and callback)
    assert runner.initialize_kv_cache("profile", is_profiling=True) == "native"
    if callback:
        with pytest.raises(adapter.KVCachedConfigError, match="second allocator"):
            runner.initialize_kv_cache("config", allocate=shared)
    assert attention.allocate_kv_cache() == "native"
    if packed and callback:
        def fail(*args):
            raise RuntimeError("reservation failed")

        with monkeypatch.context() as patch:
            patch.setattr(adapter, "_allocate_packed_buffer", fail)
            with pytest.raises(RuntimeError, match="reservation failed"):
                runner.initialize_kv_cache("config", kv_cache_allocation_context=pool())
        assert events == ["enter", "leave"]
        events.clear()
    result = runner.initialize_kv_cache("config", kv_cache_allocation_context=pool())
    assert result == ("packed" if packed and callback else "legacy")
    if packed and callback:
        assert events == ["enter", "reserve", "leave"]
    monkeypatch.setenv("ENABLE_KVCACHED", "false")
    assert runner.initialize_kv_cache("disabled") == "native"
