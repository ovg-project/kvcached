# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Real two-GPU regression tests for shared-ledger accounting, priority reclaim,
and runtime memory limits across multi-rank and mixed shrinkable/fixed pools."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import uuid
from typing import Any

import pytest

PAGE_BYTES = 2 * 1024 * 1024


def _require_two_cuda_gpus() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("two visible CUDA devices required")
    if torch.version.hip:
        pytest.skip("CUDA runtime regression")


_WORKER_SCRIPT = r'''
import contextlib
import json
import sys
import torch
from kvcached import _C
from kvcached import kv_cache_manager as kcm
from kvcached import vmm_ops as native
from kvcached.runtime_control import RuntimeControl

cfg = json.loads(sys.argv[1])
gpu_idx = int(cfg["gpu"])
page = int(cfg["page_bytes"])
instance = cfg["instance"]
expected = int(cfg["expected_participants"])
pool_specs = cfg["pools"]

torch.cuda.set_device(gpu_idx)
native.init_kvcached(f"cuda:{gpu_idx}", page, True, instance)

pools = {}
tensors = {}
held_blocks = {}
fills = {}

try:
    for spec in pool_specs:
        gid = int(spec["group_id"])
        cap_pages = int(spec["capacity_pages"])
        can_shrink = bool(spec["can_shrink"])
        t = native.create_kv_tensors(
            cap_pages * page, 1, f"cuda:{gpu_idx}", 1, 1, gid, False, page
        )
        assert t[0].device.index == gpu_idx, (t[0].device.index, gpu_idx)
        mgr = kcm.KVCacheManager(
            num_blocks=cap_pages,
            block_size=1,
            cell_size=page,
            num_layers=1,
            world_size=1,
            num_kv_buffers=1,
            group_id=gid,
            pool_name=f"gpu{gpu_idx}-g{gid}",
            enable_page_prealloc=False,
            contiguous_layout=True,
        )
        mgr.wait_ready(timeout=10)
        mgr._runtime_control = RuntimeControl(
            mgr,
            worker_ipc=False,
            can_shrink=can_shrink,
            expected_participants=expected,
        )
        pools[gid] = mgr
        tensors[gid] = t
        held_blocks[gid] = []
        fills[gid] = None

    print("@@JSON@@" + json.dumps({
        "ready": True,
        "gpu": gpu_idx,
        "controls": {str(g): _C.local_instance_control(g) for g in pools},
    }), flush=True)

    for raw in sys.stdin:
        cmd = json.loads(raw)
        op = cmd["op"]
        if op == "stop":
            break
        gid = int(cmd.get("group_id", 0))
        mgr = pools[gid]
        if op == "alloc":
            n = int(cmd["pages"])
            blocks = mgr.alloc(n)
            assert blocks is not None and len(blocks) == n, (blocks, n)
            held_blocks[gid].extend(blocks)
            fill = cmd.get("fill")
            if fill is not None:
                fill_val = int(fill)
                fills[gid] = fill_val
                flat = tensors[gid][0].view(torch.uint8).view(-1)
                for b in blocks:
                    flat[b * page:b * page + 4096].fill_(fill_val)
                torch.cuda.synchronize(gpu_idx)
            resp = {
                "blocks": blocks,
                "held": len(held_blocks[gid]),
                "state": mgr.page_allocator.get_page_state(),
                "budget": native.physical_budget_state(gid),
            }
        elif op == "verify":
            fill_val = int(cmd["fill"])
            flat = tensors[gid][0].view(torch.uint8).view(-1)
            for b in held_blocks[gid]:
                chunk = flat[b * page:b * page + 4096]
                assert bool((chunk == fill_val).all().item()), f"corrupted page {b}"
            torch.cuda.synchronize(gpu_idx)
            resp = {"verified_pages": len(held_blocks[gid])}
        elif op == "post_reclaimable":
            mgr.post_reclaimable(
                int(cmd.get("empty_pages", 0)),
                int(cmd.get("cache_pages", 0)),
                int(cmd.get("releasing_pages", 0)),
            )
            resp = {"ok": True}
        elif op == "post_pool_reclaimable":
            local_ctrl = _C.local_instance_control(gid)
            levels = []
            for item in cmd["levels"]:
                item_ctrl = _C.local_instance_control(int(item["group_id"]))
                levels.append((
                    int(item_ctrl["pool_slot"]),
                    int(item_ctrl["pool_owner"]),
                    int(item["empty_bytes"]),
                    int(item["cache_bytes"]),
                    int(item["releasing_bytes"]),
                ))
            ok = _C._publish_pool_reclaimable(
                local_ctrl["gpu"],
                local_ctrl["instance"],
                local_ctrl["generation"],
                levels,
            )
            resp = {"ok": bool(ok)}
        elif op == "evict":
            n = int(cmd["pages"])
            assert len(held_blocks[gid]) >= n
            to_free = held_blocks[gid][-n:]
            del held_blocks[gid][-n:]
            mgr.free(to_free)
            trimmed = mgr.page_allocator.trim()
            torch.cuda.synchronize(gpu_idx)
            resp = {
                "freed": len(to_free),
                "trimmed": trimmed,
                "state": mgr.page_allocator.get_page_state(),
                "budget": native.physical_budget_state(gid),
            }
        elif op == "apply":
            mgr._runtime_control.poll(force=True)
            mgr.apply_resize_target()
            resp = {
                "in_shrink": bool(mgr.in_shrink),
                "state": mgr.page_allocator.get_page_state(),
                "control": _C.local_instance_control(gid),
            }
        elif op == "status":
            resp = {
                "state": mgr.page_allocator.get_page_state(),
                "budget": native.physical_budget_state(gid),
                "control": _C.local_instance_control(gid),
                "reclaim": native.kv_reclaim(gid),
            }
        else:
            raise ValueError(f"unknown op: {op}")
        print("@@JSON@@" + json.dumps(resp), flush=True)
finally:
    for gid, mgr in pools.items():
        if held_blocks.get(gid):
            try:
                mgr.free(held_blocks[gid])
            except Exception:
                pass
        try:
            mgr.page_allocator.trim()
            mgr.page_allocator.release_shared_segment()
        except Exception:
            pass
    tensors.clear()
    native.shutdown_kvcached()
'''


class _WorkerHandle:
    def __init__(self, env: dict[str, str], cfg: dict[str, Any]) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_SCRIPT, json.dumps(cfg)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.init_info = self._read_json("startup")
        assert self.init_info.get("ready") is True

    def _read_json(self, ctx: Any) -> dict[str, Any]:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"worker died during {ctx}: {err}")
            if line.startswith("@@JSON@@"):
                return json.loads(line[len("@@JSON@@"):])

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        return self._read_json(payload)

    def close(self) -> None:
        if self.proc.poll() is None:
            with contextlib.suppress(OSError, ValueError):
                assert self.proc.stdin is not None
                self.proc.stdin.write(json.dumps({"op": "stop"}) + "\n")
                self.proc.stdin.flush()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.proc.returncode not in (0, None):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise AssertionError(f"worker exited {self.proc.returncode}: {err}")


def _worker_env(lock_dir: str) -> dict[str, str]:
    return dict(
        os.environ,
        ENABLE_KVCACHED="false",
        KVCACHED_AUTOPATCH="0",
        KVCACHED_GPU_UTILIZATION="0.98",
        KVCACHED_MIN_RESERVED_PAGES="0",
        KVCACHED_MAX_RESERVED_PAGES="0",
        KVCACHED_PHYSICAL_GROWTH_LOCK_DIR=lock_dir,
    )


def _gpu_row(snapshot: dict[str, Any], gpu_path: str) -> dict[str, Any]:
    matches = [g for g in snapshot["gpus"] if g["gpu"] == gpu_path]
    assert len(matches) == 1, (gpu_path, snapshot)
    return matches[0]


def test_two_gpu_multi_rank_shrinkable_reclaim_and_limit(tmp_path, monkeypatch):
    """Existing supported two-GPU shrinkable multi-rank behavior stays intact."""
    _require_two_cuda_gpus()
    from kvcached import control

    lock_dir = str(tmp_path)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", lock_dir)
    env = _worker_env(lock_dir)
    tag = uuid.uuid4().hex[:8]
    low_name = f"low-tp2-{tag}"
    high_name = f"high-gpu1-{tag}"

    w0 = _WorkerHandle(env, {
        "gpu": 0, "page_bytes": PAGE_BYTES, "instance": low_name,
        "expected_participants": 2,
        "pools": [{"group_id": 0, "capacity_pages": 16, "can_shrink": True}],
    })
    w1 = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": low_name,
        "expected_participants": 2,
        "pools": [{"group_id": 0, "capacity_pages": 16, "can_shrink": True}],
    })
    wh = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": high_name,
        "expected_participants": 1,
        "pools": [{"group_id": 0, "capacity_pages": 16, "can_shrink": True}],
    })
    try:
        gpu0_path = w0.init_info["controls"]["0"]["gpu"]
        gpu1_path = w1.init_info["controls"]["0"]["gpu"]
        assert gpu0_path != gpu1_path, "test requires two distinct physical GPUs"

        snap = control.get_instance_memory_limit(low_name)
        assert snap["complete_membership"] is True
        assert len(snap["gpus"]) == 2

        assert control.set_instance_controls(instance_name=low_name, priority=0)["accepted"]
        assert control.set_instance_controls(instance_name=high_name, priority=10)["accepted"]

        w0.call({"op": "alloc", "group_id": 0, "pages": 6, "fill": 0x11})
        w1.call({"op": "alloc", "group_id": 0, "pages": 6, "fill": 0x22})
        w0.call({"op": "post_reclaimable", "group_id": 0, "cache_pages": 4})
        w1.call({"op": "post_reclaimable", "group_id": 0, "cache_pages": 4})

        # Create exact 3-page deficit on GPU 1 only.
        h_snap = control.get_instance_memory_limit(high_name)
        avail_gpu1 = _gpu_row(h_snap, gpu1_path)["available_bytes"]
        deficit = 3 * PAGE_BYTES
        assert control.set_instance_controls(
            instance_name=high_name, headroom_bytes=avail_gpu1 + deficit
        )["accepted"]

        low_snap = control.get_instance_memory_limit(low_name)
        row0 = _gpu_row(low_snap, gpu0_path)
        row1 = _gpu_row(low_snap, gpu1_path)
        assert row0["reclaim_bytes"] == 0
        assert row1["reclaim_cache_bytes"] == deficit
        assert row1["reclaim_bytes"] == deficit

        # Evict 3 cached pages on rank 1; verify real VMM refund and H allocation.
        evicted = w1.call({"op": "evict", "group_id": 0, "pages": 3})
        assert evicted["freed"] == 3
        assert evicted["state"]["inuse_pages"] == 3
        assert evicted["state"]["reserved_pages"] == 0
        after_evict = control.get_instance_memory_limit(low_name)
        assert _gpu_row(after_evict, gpu0_path)["charged_bytes"] == 6 * PAGE_BYTES
        assert _gpu_row(after_evict, gpu1_path)["charged_bytes"] == 3 * PAGE_BYTES
        assert _gpu_row(after_evict, gpu1_path)["reclaim_bytes"] == 0

        # Clear headroom so H can allocate real pages and verify data integrity.
        assert control.set_instance_controls(instance_name=high_name, headroom_bytes=0)["accepted"]
        wh.call({"op": "alloc", "group_id": 0, "pages": 2, "fill": 0x77})
        wh.call({"op": "verify", "group_id": 0, "fill": 0x77})

        # Lower limit across both GPUs to 3 pages; rank 0 evicts 3 pages, both converge.
        pub = control.set_instance_memory_limit(3 * PAGE_BYTES, instance_name=low_name)
        assert pub["accepted"] is True
        w0.call({"op": "evict", "group_id": 0, "pages": 3})
        w0.call({"op": "apply", "group_id": 0})
        w1.call({"op": "apply", "group_id": 0})

        final = control.get_instance_memory_limit(low_name)
        assert final["status"] == "converged", final
        assert final["converged"] is True
        assert _gpu_row(final, gpu0_path)["charged_bytes"] == 3 * PAGE_BYTES
        assert _gpu_row(final, gpu1_path)["charged_bytes"] == 3 * PAGE_BYTES
        w0.call({"op": "verify", "group_id": 0, "fill": 0x11})
        w1.call({"op": "verify", "group_id": 0, "fill": 0x22})
    finally:
        wh.close()
        w1.close()
        w0.close()


def test_two_gpu_mixed_shrinkable_and_fixed_pools_reclaim_and_limit(tmp_path, monkeypatch):
    """Mixed shrinkable target + fixed draft pools on two GPUs reclaim only
    target bytes, converge on feasible limits, and preserve fixed draft data."""
    _require_two_cuda_gpus()
    from kvcached import control

    lock_dir = str(tmp_path)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", lock_dir)
    env = _worker_env(lock_dir)
    tag = uuid.uuid4().hex[:8]
    mixed_name = f"mixed-tp2-{tag}"
    high_name = f"high-mixed-{tag}"

    # Two GPUs, each with target (group 0, can_shrink=True) and fixed draft (group 1, can_shrink=False).
    pools_cfg = [
        {"group_id": 0, "capacity_pages": 16, "can_shrink": True},
        {"group_id": 1, "capacity_pages": 8, "can_shrink": False},
    ]
    w0 = _WorkerHandle(env, {
        "gpu": 0, "page_bytes": PAGE_BYTES, "instance": mixed_name,
        "expected_participants": 4, "pools": pools_cfg,
    })
    w1 = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": mixed_name,
        "expected_participants": 4, "pools": pools_cfg,
    })
    wh = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": high_name,
        "expected_participants": 1,
        "pools": [{"group_id": 0, "capacity_pages": 16, "can_shrink": True}],
    })
    try:
        gpu0_path = w0.init_info["controls"]["0"]["gpu"]
        gpu1_path = w1.init_info["controls"]["0"]["gpu"]
        assert gpu0_path != gpu1_path

        snap = control.get_instance_memory_limit(mixed_name)
        assert snap["complete_membership"] is True
        assert [g["registered_participants"] for g in snap["gpus"]] == [2, 2]

        assert control.set_instance_controls(instance_name=mixed_name, priority=0)["accepted"]
        assert control.set_instance_controls(instance_name=high_name, priority=10)["accepted"]

        # Allocate 8 target pages + 4 fixed draft pages on each GPU.
        w0.call({"op": "alloc", "group_id": 0, "pages": 8, "fill": 0x1A})
        w0.call({"op": "alloc", "group_id": 1, "pages": 4, "fill": 0x3A})
        w1.call({"op": "alloc", "group_id": 0, "pages": 8, "fill": 0x2B})
        w1.call({"op": "alloc", "group_id": 1, "pages": 4, "fill": 0x5C})

        # Post detailed per-pool reclaimable levels including bogus nonzero values on fixed draft pool.
        for w in (w0, w1):
            res = w.call({
                "op": "post_pool_reclaimable",
                "group_id": 0,
                "levels": [
                    {"group_id": 0, "empty_bytes": 0, "cache_bytes": 6 * PAGE_BYTES, "releasing_bytes": 0},
                    {"group_id": 1, "empty_bytes": 2 * PAGE_BYTES, "cache_bytes": 2 * PAGE_BYTES, "releasing_bytes": 0},
                ],
            })
            assert res["ok"] is True

        # Pressure GPU 1 with a 10-page deficit (> 8 target pages): reclaim must stay
        # bounded by target's 8 shrinkable pages and skip the fixed draft pool's levels.
        h_snap = control.get_instance_memory_limit(high_name)
        avail_gpu1 = _gpu_row(h_snap, gpu1_path)["available_bytes"]
        assert control.set_instance_controls(
            instance_name=high_name, headroom_bytes=avail_gpu1 + 10 * PAGE_BYTES
        )["accepted"]

        m_snap = control.get_instance_memory_limit(mixed_name)
        row0 = _gpu_row(m_snap, gpu0_path)
        row1 = _gpu_row(m_snap, gpu1_path)
        assert row0["reclaim_bytes"] == 0
        assert row1["charged_bytes"] == 12 * PAGE_BYTES
        assert row1["reclaim_limit_bytes"] == 8 * PAGE_BYTES
        assert row1["reclaim_empty_bytes"] == 0
        assert row1["reclaim_cache_bytes"] == 6 * PAGE_BYTES
        assert row1["reclaim_running_bytes"] == 2 * PAGE_BYTES
        assert row1["reclaim_bytes"] == 8 * PAGE_BYTES

        # Target pool on GPU 1 evicts 4 cached pages; fixed draft pool stays untouched.
        evicted = w1.call({"op": "evict", "group_id": 0, "pages": 4})
        assert evicted["freed"] == 4
        assert evicted["state"]["inuse_pages"] == 4
        assert evicted["state"]["reserved_pages"] == 0
        after_evict = control.get_instance_memory_limit(mixed_name)
        assert _gpu_row(after_evict, gpu1_path)["charged_bytes"] == 8 * PAGE_BYTES
        assert _gpu_row(after_evict, gpu0_path)["charged_bytes"] == 12 * PAGE_BYTES
        assert control.set_instance_controls(instance_name=high_name, headroom_bytes=0)["accepted"]
        w1.call({"op": "verify", "group_id": 1, "fill": 0x5C})

        # Feasible limit across both GPUs: 8 pages total (4 fixed draft + 4 target).
        # GPU 0 currently holds 8 target + 4 draft = 12 pages; GPU 1 holds 4 target + 4 draft = 8 pages.
        limit_feasible = 8 * PAGE_BYTES
        pub = control.set_instance_memory_limit(limit_feasible, instance_name=mixed_name)
        assert pub["accepted"] is True

        # Check per-pool targets on both GPUs: fixed draft keeps >= 4 pages, target gets 4 pages.
        for w in (w0, w1):
            st_target = w.call({"op": "status", "group_id": 0})["control"]
            st_draft = w.call({"op": "status", "group_id": 1})["control"]
            assert st_target["can_shrink"] is True
            assert st_draft["can_shrink"] is False
            assert st_draft["pool_target_bytes"] == 4 * PAGE_BYTES
            assert st_target["pool_target_bytes"] == 4 * PAGE_BYTES

        # Target pool on GPU 0 evicts 4 pages to meet its 4-page target; both pools apply & ack.
        w0.call({"op": "evict", "group_id": 0, "pages": 4})
        for w in (w0, w1):
            a0 = w.call({"op": "apply", "group_id": 0})
            a1 = w.call({"op": "apply", "group_id": 1})
            assert a0["in_shrink"] is False
            assert a1["in_shrink"] is False
            assert a1["state"]["inuse_pages"] == 4
            assert a1["state"]["total_pages"] == 4

        conv = control.get_instance_memory_limit(mixed_name)
        assert conv["status"] == "converged", conv
        assert conv["converged"] is True
        assert _gpu_row(conv, gpu0_path)["charged_bytes"] == 8 * PAGE_BYTES
        assert _gpu_row(conv, gpu1_path)["charged_bytes"] == 8 * PAGE_BYTES

        # Unfeasible limit (below fixed draft pool's 4 charged pages) must report unsupported
        # and leave fixed draft pools intact.
        pub_low = control.set_instance_memory_limit(2 * PAGE_BYTES, instance_name=mixed_name)
        assert pub_low["accepted"] is True
        unsup = control.get_instance_memory_limit(mixed_name)
        assert unsup["status"] == "unsupported", unsup
        for w in (w0, w1):
            a1 = w.call({"op": "apply", "group_id": 1})
            assert a1["in_shrink"] is False
            assert a1["state"]["inuse_pages"] == 4

        # Raising limit back to full capacity converges cleanly on both GPUs.
        pub_full = control.set_instance_memory_limit(24 * PAGE_BYTES, instance_name=mixed_name)
        assert pub_full["accepted"] is True
        for w in (w0, w1):
            w.call({"op": "apply", "group_id": 0})
            w.call({"op": "apply", "group_id": 1})
        restored = control.get_instance_memory_limit(mixed_name)
        assert restored["status"] == "converged", restored

        # Verify both fixed draft pools' GPU memory contents were preserved throughout.
        w0.call({"op": "verify", "group_id": 1, "fill": 0x3A})
        w1.call({"op": "verify", "group_id": 1, "fill": 0x5C})
    finally:
        wh.close()
        w1.close()
        w0.close()


def test_two_gpu_all_fixed_pools_stay_unsupported_and_no_reclaim(tmp_path, monkeypatch):
    """All-fixed multi-rank instances keep existing no-reclaim and unsupported semantics."""
    _require_two_cuda_gpus()
    from kvcached import control

    lock_dir = str(tmp_path)
    monkeypatch.setenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR", lock_dir)
    env = _worker_env(lock_dir)
    tag = uuid.uuid4().hex[:8]
    fixed_name = f"fixed-tp2-{tag}"
    high_name = f"high-fixed-{tag}"

    w0 = _WorkerHandle(env, {
        "gpu": 0, "page_bytes": PAGE_BYTES, "instance": fixed_name,
        "expected_participants": 2,
        "pools": [{"group_id": 0, "capacity_pages": 8, "can_shrink": False}],
    })
    w1 = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": fixed_name,
        "expected_participants": 2,
        "pools": [{"group_id": 0, "capacity_pages": 8, "can_shrink": False}],
    })
    wh = _WorkerHandle(env, {
        "gpu": 1, "page_bytes": PAGE_BYTES, "instance": high_name,
        "expected_participants": 1,
        "pools": [{"group_id": 0, "capacity_pages": 16, "can_shrink": True}],
    })
    try:
        gpu0_path = w0.init_info["controls"]["0"]["gpu"]
        gpu1_path = w1.init_info["controls"]["0"]["gpu"]
        assert gpu0_path != gpu1_path

        assert control.set_instance_controls(instance_name=fixed_name, priority=0)["accepted"]
        assert control.set_instance_controls(instance_name=high_name, priority=10)["accepted"]

        w0.call({"op": "alloc", "group_id": 0, "pages": 2, "fill": 0x44})
        w1.call({"op": "alloc", "group_id": 0, "pages": 2, "fill": 0x55})
        w1.call({"op": "post_reclaimable", "group_id": 0, "cache_pages": 2})

        h_snap = control.get_instance_memory_limit(high_name)
        avail_gpu1 = _gpu_row(h_snap, gpu1_path)["available_bytes"]
        assert control.set_instance_controls(
            instance_name=high_name, headroom_bytes=avail_gpu1 + 4 * PAGE_BYTES
        )["accepted"]

        f_snap = control.get_instance_memory_limit(fixed_name)
        assert _gpu_row(f_snap, gpu0_path)["reclaim_bytes"] == 0
        assert _gpu_row(f_snap, gpu1_path)["reclaim_bytes"] == 0

        # Even above current charge (4 pages > 2 charged, < 8 capacity), an all-fixed
        # instance must continue reporting unsupported.
        pub = control.set_instance_memory_limit(4 * PAGE_BYTES, instance_name=fixed_name)
        assert pub["accepted"] is True
        unsup = control.get_instance_memory_limit(fixed_name)
        assert unsup["status"] == "unsupported", unsup
        assert _gpu_row(unsup, gpu0_path)["status"] == "unsupported"
        assert _gpu_row(unsup, gpu1_path)["status"] == "unsupported"

        w0.call({"op": "verify", "group_id": 0, "fill": 0x44})
        w1.call({"op": "verify", "group_id": 0, "fill": 0x55})
    finally:
        wh.close()
        w1.close()
        w0.close()
