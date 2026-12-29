# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Public vLLM storage interface. No adaptation hooks, model or vLLM install required."""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("KVCACHED_RUN_ASCEND_TESTS") != "1",
    reason="Ascend hardware tests require KVCACHED_RUN_ASCEND_TESTS=1",
)


@pytest.mark.parametrize("device", [None, "npu", "npu:0"])
def test_public_allocator_keeps_live_blocks(device, monkeypatch, tmp_path):
    assert all(s.isdigit() for s in os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(","))
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", str(tmp_path))
    import torch

    from kvcached import kv_cache_manager, vmm_ops
    from kvcached.integration.vllm import interfaces as api

    torch.npu.set_device(0)
    page = 16 << 20
    monkeypatch.setattr(api, "PAGE_SIZE", page)
    monkeypatch.setattr(api, "_contiguous_layout", False)
    monkeypatch.setattr(kv_cache_manager, "PAGE_PREALLOC_ENABLED", False)
    api.init_kvcached(is_worker=True, device=device)
    try:
        assert api._kvcached_device == "npu:0"
        # Each 128-token K or V block takes 128 KiB per layer.
        tensors = api.alloc_kv_cache(
            (2, 1024, 128, 4, 128), 128, torch.float16, "npu:0", 2, attention_type="GQA"
        )
        assert len(tensors) == 2 and all(t.device.type == "npu" for t in tensors)
        pointers = [t.data_ptr() for t in tensors]
        manager = api.get_kv_cache_manager(1024, 128, 1024, 2, num_kv_buffers=2)
        manager.wait_ready(timeout=30)

        def charge():
            return vmm_ops.physical_budget_state()["instance_charged_bytes"]

        # One page per K/V buffer and layer already backs the permanent null block.
        floor = charge()
        assert floor == 4 * page
        blocks = manager.alloc(383)
        assert blocks is not None and len(set(blocks)) == 383 and 0 not in blocks
        live = [b for b in blocks if b < 128]
        cold = [b for b in blocks if b >= 128]
        assert len(live) == 127 and charge() == 3 * floor
        for layer, tensor in enumerate(tensors):
            for side in range(2):
                tensor[side, live[-1]].fill_(1 + 2 * layer + side)
        torch.npu.synchronize()
        manager.free(cold)
        manager.trim()
        assert charge() == floor
        fresh = manager.alloc(len(cold))
        assert fresh is not None and not set(fresh).intersection(live)
        assert charge() == 3 * floor
        tensors[0][0, fresh[0]].fill_(17)
        assert [t.data_ptr() for t in tensors] == pointers
        for layer, tensor in enumerate(tensors):
            for side in range(2):
                assert tensor[side, live[-1]].cpu().eq(1 + 2 * layer + side).all()
        assert tensors[0][0, fresh[0]].cpu().eq(17).all()
        torch.npu.synchronize()
        manager.free(live + fresh)
        manager.trim()
        assert charge() == floor and manager.available_size() == 1023
    finally:
        torch.npu.synchronize()
        assert api.shutdown_kvcached()
