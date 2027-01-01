# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Two kvcached servers on one GPU: memory one releases, the other can use.

Each server's KV usage is read from its kvcached segments in /dev/shm, and the
load is sized from a calibration burst, so the checks do not depend on how
fast requests finish:
  1. A gets enough concurrent long requests to need most of the free memory;
  2. A finishes, its prefix cache is reset, and it must give at least half
     of that memory back;
  3. B gets its own such load, and must grow past what was free while A was
     at its peak, which it can only do with the memory A gave back;
  4. both get that load at once, more than fits: requests may queue, but all
     must finish and neither server may crash.
Greedy probes before and after must give the same tokens on each server.

With a TP server as A (ElasticPair.tp_a), A spans the run's first GPUs and B
is pinned to one of them (gpu_b), where memory is sampled. Step 4 then lands
A's load first and B's once A holds half of what it grew (a_held_at_b_load),
so A's rank on that GPU runs short while its other ranks do not; B's prefix
cache is reset and A's requests must still finish. A's log from the start of
step 4 must show its ranks agreeing on every miss (tp_miss_checks).
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

from e2e import client as cl
from e2e.matrix import BATCH_FLAG, ELASTIC_BATCH, Case, ElasticPair
from e2e.run import (
    CaseResult,
    Check,
    Container,
    Server,
    case_setup,
    check_gpu_released,
    default_kv_layout,
    detect_gpu_backend,
    gpu_info,
    hip_to_amdsmi_gpus,
    launch,
    size_to_mib,
    stop_and_check,
)

# Distinct prompts, so the prefix cache shares nothing between requests, and
# ignore_eos, so every request holds its KV until it reaches MAX_TOKENS.
PROMPT_WORDS = 3000
MAX_TOKENS = 1024
# Each engine's load is sized to need this fraction of the free memory.
TARGET = 0.7
MIB = 1 << 20
SEGMENT = struct.Struct("=3q")

# For setup.json (the CI results issue shows it); keep in step with run_elastic.
WORKLOAD = (
    f"both servers use the contiguous KV layout and a batch limit of {ELASTIC_BATCH}; "
    "A starts first, then B, on the same GPU",
    f"every load request is a distinct {PROMPT_WORDS}-word filler prompt with "
    f"{MAX_TOKENS} output tokens and ignore_eos",
    "calibration: 4 such requests per server measure the KV memory one request holds",
    f"each server's load is sized to need {TARGET:.0%} of the GPU memory free after "
    f"calibration, at most {ELASTIC_BATCH} requests",
    "phases: (1) A gets its load; (2) A's prefix cache is reset; (3) B gets its load and "
    "its prefix cache is reset; (4) both get their loads at the same time",
    "with a TP server as A (tp_a): A spans the run's first GPUs and B is pinned to one of "
    "them (gpu_b), where memory is sampled; in phase (4) A gets its load first and B's lands "
    "once A holds half of what it grew, then B's prefix cache is reset and A's requests must "
    "finish; the miss checks read A's log from where phase (4) started",
    "3 greedy probe prompts of 32 tokens on each server before and after",
)
CHECKS = {
    "<server>_ready": "the server answers /health within the ready timeout",
    "a_requests_ok, b_requests_ok": "every request of the server's own load succeeds",
    "a_filled_memory": "A's KV usage grows by more than half of the free memory",
    "a_released_memory": "after its prefix cache is reset, A keeps less than half of "
                         "what it grew",
    "b_reused_a_memory": "B's KV usage grows past what was free at A's peak",
    "contended_requests_ok": "every request succeeds while both loads run",
    "a_held_at_b_load": "with a TP server as A: when B's load lands in phase (4), A holds at "
                        "least half of what it grew in phase (1), the pressure the next "
                        "checks need",
    "a_pool_short": "with a TP server as A: in phase (4) its log shows that kvcached could "
                    "not back a prefill batch, or that SGLang retracted requests",
    "a_miss_agreed": "every rank of A logs its first prefill miss of phase (4) with the same "
                     "batch size and cap, and the ranks retract the same number of times",
    "a_miss_on_one_rank": "a rank of A that could back a batch followed the verdict of the "
                          "rank that could not (the asymmetric miss); passes when no prefill "
                          "miss was logged",
    "<server>_probe_unchanged": "the probes give the same tokens before and after",
    "<server>_alive": "the server is still running at the end",
    "<server>_<shutdown check>": "the shutdown and cleanup checks of each server",
}


def parse_rocm_memory_mib(text: str, gpu: str = "0") -> tuple[int, int]:
    """Extract (used_mib, total_mib) for one GPU from amd-smi or rocm-smi JSON."""
    data = json.loads(text)
    target = int(gpu) if str(gpu).strip().isdigit() else 0
    entries: Optional[list[Any]] = None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict) and isinstance(data.get("gpu_data"), list):
        entries = data["gpu_data"]
    if entries is not None:
        chosen = next((e for e in entries if isinstance(e, dict) and e.get("gpu") == target),
                      entries[0] if len(entries) == 1 and isinstance(entries[0], dict) else None)
        if isinstance(chosen, dict):
            raw_mem = chosen.get("mem_usage")
            mem = raw_mem if isinstance(raw_mem, dict) else {}
            used = size_to_mib(mem.get("used_vram"))
            total = size_to_mib(mem.get("total_vram"))
            if used is not None and total is not None:
                return used, total
    if isinstance(data, dict):
        card = data.get(f"card{target}")
        if not isinstance(card, dict):
            cards = [v for k, v in data.items()
                     if str(k).startswith("card") and isinstance(v, dict)]
            card = cards[0] if len(cards) == 1 else None
        if isinstance(card, dict):
            used = size_to_mib(card.get("VRAM Total Used Memory (B)"), default_unit="B")
            total = size_to_mib(card.get("VRAM Total Memory (B)"), default_unit="B")
            if used is not None and total is not None:
                return used, total
    raise ValueError(f"Could not parse ROCm VRAM usage for GPU {gpu}: {text[:200]!r}")


def gpu_memory_mib(gpu: str, backend: Optional[str] = None) -> tuple[int, int]:
    if (backend or detect_gpu_backend()) == "rocm":
        smi_gpu = hip_to_amdsmi_gpus(str(gpu))
        if shutil.which("amd-smi"):
            out = subprocess.run(["amd-smi", "metric", "-g", smi_gpu, "--json"],
                                 capture_output=True, text=True)
            if out.returncode == 0:
                return parse_rocm_memory_mib(out.stdout, smi_gpu)
        out = subprocess.run(["rocm-smi", "-d", smi_gpu, "--showmeminfo", "vram", "--json"],
                             capture_output=True, text=True)
        return parse_rocm_memory_mib(out.stdout, smi_gpu)
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    used, total = (int(x) for x in out.stdout.strip().split(","))
    return used, total


def emulated_gpu_utilization(emulate_gpu_mib: int, total_mib: int,
                             default_util: float = 0.95) -> str:
    """Scale KVCACHED_GPU_UTILIZATION when ballast emulates a smaller GPU so the
    5% headroom applies to `emulate_gpu_mib` instead of `total_mib` (on a 288 GiB
    card, 5% of total VRAM is 14.4 GiB, which would swallow a 24 GiB slice)."""
    reserve_mib = (1.0 - default_util) * emulate_gpu_mib
    eff = max(default_util, min(0.999, 1.0 - reserve_mib / max(total_mib, 1)))
    return f"{eff:.6f}"


def read_segments(ipcs: Sequence[str], shm_dir: str = "/dev/shm") -> dict[str, int]:
    """Used KV bytes of the servers' kvcached segments, read as kvctl does: the
    leading three int64s (limit, used, preallocated) under a shared flock. A
    server has one segment per KV cache group: <ipc>, <ipc>_g1, ... /dev/shm is
    shared with the containers (--ipc=host), and this is much faster than
    running kvctl once a second."""
    used = {}
    for name in os.listdir(shm_dir):
        if not any(name == ipc or name.startswith(ipc + "_g") for ipc in ipcs):
            continue
        try:
            with open(os.path.join(shm_dir, name), "rb") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                limit, in_use, _ = SEGMENT.unpack(f.read(SEGMENT.size))
        except (OSError, struct.error):
            continue
        if limit > 0:
            used[name] = in_use
    return used


class Usage:
    """Sample the servers' kvcached segments and the GPU's memory once a second."""

    def __init__(self, gpu: str, ipcs: Sequence[str], backend: Optional[str] = None) -> None:
        self.gpu = gpu
        self.ipcs = tuple(ipcs)
        self.backend = backend
        self.samples: list[tuple[float, int, dict[str, int]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def of(srv: Server, segments: dict[str, int]) -> int:
        # A server can have one segment per KV cache group: <ipc>, <ipc>_g1, ...
        return sum(v for k, v in segments.items()
                   if k == srv.ipc or k.startswith(srv.ipc + "_g"))

    def used(self, srv: Server) -> int:
        return self.of(srv, read_segments(self.ipcs))

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append((time.time(), gpu_memory_mib(self.gpu, backend=self.backend)[0],
                                 read_segments(self.ipcs)))
            time.sleep(1)

    def peak(self, srv: Server, since: float) -> int:
        return max((self.of(srv, u) for t, _, u in self.samples if t >= since), default=0)

    def gpu_peak_mib(self, since: float) -> int:
        return max((g for t, g, _ in self.samples if t >= since), default=0)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def burst(srv: Server, pool: ThreadPoolExecutor, n: int, seed: int) -> list[cl.Result]:
    """Send n distinct long requests at once and wait for all of them."""
    futures = [pool.submit(srv.client.generate, cl.long_prompt(PROMPT_WORDS, seed + i),
                           MAX_TOKENS, True) for i in range(n)]
    return [f.result() for f in futures]


def drain(usage: Usage, srv: Server, timeout: float = 60) -> int:
    """Reset the server's prefix cache, so that finished requests hold no KV,
    and wait until its usage stops falling; return it."""
    srv.client.reset_prefix_cache()
    last = usage.used(srv)
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(5)
        now = usage.used(srv)
        if now >= last:
            return now
        last = now
    return last


def start_ballast(ct: Container, mib: int, gpu: int = 0) -> str:
    """Hold `mib` of the run's GPU `gpu`, to emulate a smaller GPU when testing locally."""
    (ct.out_dir / "elastic-ballast").mkdir(parents=True, exist_ok=True)
    code = ("import time, torch; "
            f"x = torch.empty({mib} << 20, dtype=torch.uint8, device='cuda'); "
            "print('ballast ready', flush=True); time.sleep(1e9)")
    pid = ct.start_server("elastic-ballast", ct.gpu_env(gpu), ["python3", "-c", code])
    deadline = time.time() + 120
    while time.time() < deadline:
        log = ct.out_dir / "elastic-ballast" / "serve.log"
        if log.exists() and "ballast ready" in log.read_text(errors="replace"):
            return pid
        time.sleep(1)
    raise RuntimeError("GPU ballast did not start")


# What #554 logs on the rank whose pool missed (its allocator's cause) and on
# the ranks that followed its verdict (the peer cause), at most once per 10 s
# per rank. The count is the rank's misses over the process's lifetime, and
# every rank counts every agreed miss.
MISS_RE = re.compile(r"kvcached could not back a prefill batch of (\d+) requests; returned "
                     r"them to the waiting queue and capped the next batch at (\d+) requests "
                     r"\((\d+) misses so far\): (.*)")
PEER_CAUSE = "a peer rank sharing this waiting queue could not back the batch"
# SGLang's retraction, logged by every rank under its TP prefix.
RETRACT_RE = re.compile(r"\[[^\]]* TP(\d+)[^\]]*\] KV cache pool is full\. Retract requests\.")


def phase_log(path: Path, start: int) -> str:
    """A server's log from byte `start`, its size when a phase began."""
    return path.read_bytes()[start:].decode(errors="replace")


def tp_miss_checks(text: str, tp: int) -> list[Check]:
    """Whether the tp ranks of a server agreed on every capacity miss in this
    part of its log. The ranks log into one file: the cause tells the rank
    that missed from the ranks that followed it, and the TP prefix tells the
    retractions apart. The ranks' lines for the first miss in the text are
    those with its lowest count, since the counts are lifetime counts that
    agreeing ranks keep equal."""
    misses = [(int(n), int(cap), int(count), cause.strip())
              for n, cap, count, cause in MISS_RE.findall(text)]
    retracts = Counter(RETRACT_RE.findall(text))
    counts = [count for _, _, count, _ in misses]
    first = [(n, cap) for n, cap, count, _ in misses if count == min(counts, default=0)]
    peers = sum(PEER_CAUSE in cause for _, _, _, cause in misses)
    detail = (f"{len(misses)} prefill miss lines"
              + (f" (misses {min(counts)} to {max(counts)})" if counts else "")
              + f", {peers} with the peer cause; retractions per rank "
              f"{dict(sorted(retracts.items())) or 'none'}")
    first_agreed = not misses or (len(first) == tp and len(set(first)) == 1)
    retract_agreed = not retracts or (len(retracts) == tp and len(set(retracts.values())) == 1)
    return [Check("a_pool_short", bool(misses or retracts), detail),
            Check("a_miss_agreed", first_agreed and retract_agreed, detail),
            Check("a_miss_on_one_rank", not misses or 0 < peers < len(misses), detail)]


def run_elastic(ct_a: Container, ct_b: Container, pair: ElasticPair, run_id: str,
                base_port: int, timeout: float, emulate_gpu_mib: int = 0) -> CaseResult:
    """Server A runs in ct_a and server B in ct_b. Both use the run's GPU
    pair.gpu_b: B alone, and A with the rank it has there when it spans
    several GPUs."""
    res = CaseResult(pair.name)
    backend = getattr(ct_a, "backend", None)
    if pair.gpu_b >= len(gpu_info(ct_a.gpus, backend=backend)):
        res.add("gpus_available", False, f"B needs GPU {pair.gpu_b} of the run")
        return res
    gpu = ct_a.host_gpu(pair.gpu_b)
    ballast: Optional[str] = None
    ballast_env: dict[str, str] = {}
    if emulate_gpu_mib:
        _, total = gpu_memory_mib(gpu, backend=backend)
        if total > emulate_gpu_mib:
            ballast = start_ballast(ct_a, total - emulate_gpu_mib, pair.gpu_b)
            res.log["ballast_mib"] = total - emulate_gpu_mib
            if "KVCACHED_GPU_UTILIZATION" not in os.environ:
                ballast_env["KVCACHED_GPU_UTILIZATION"] = emulated_gpu_utilization(
                    emulate_gpu_mib, total)
    kv_layout = pair.layout or default_kv_layout(backend)
    case_a = Case(pair.engine_a, pair.model_a, kv_layout, tag="elastic", tp=pair.tp_a)
    case_b = Case(pair.engine_b, pair.model_b, kv_layout, tag="elastic")
    setup = {"kind": "elastic", "gpu": gpu, "batch": ELASTIC_BATCH,
             "a": case_setup(case_a), "b": case_setup(case_b)}
    res.log["setup"] = setup
    started: list[tuple[Container, Server]] = []
    usage: Optional[Usage] = None
    try:
        # Start one after the other so the second sees the first's weights.
        # A's ranks take the run's GPUs in order; B sees only its own.
        for host, case, port, extra, env in ((ct_a, case_a, base_port + 1, pair.extra_args_a,
                                              {**ct_a.gpu_env(), **ballast_env}),
                                             (ct_b, case_b, base_port + 2, pair.extra_args_b,
                                              {**ct_b.gpu_env(pair.gpu_b), **ballast_env})):
            batch = (BATCH_FLAG[case.engine], str(ELASTIC_BATCH))
            srv = launch(host, case, run_id, port, extra_args=(*batch, *extra), extra_env=env)
            setup["a" if case is case_a else "b"] = srv.setup
            started.append((host, srv))
            ready = srv.client.wait_ready(timeout, lambda: host.alive(srv.pid))
            res.add(f"{case.name}_ready", ready)
            if not ready:
                return res
        (_, a), (_, b) = started
        probes = cl.BASE_PROMPTS[:3]
        base = {s.ipc: s.client.run_phase("probe", probes, 32, 1) for _, s in started}
        usage = Usage(gpu, (a.ipc, b.ipc), backend=backend)
        mem: dict[str, float] = {}
        res.log["memory_mib"] = mem
        res.log["segments"] = read_segments((a.ipc, b.ipc))

        with ThreadPoolExecutor(max_workers=4 * ELASTIC_BATCH) as pool:
            # Calibrate: the KV memory one request of this shape holds.
            per_request = {}
            for srv in (a, b):
                before = usage.used(srv)
                t = time.time()
                burst(srv, pool, 4, 1_000)
                per_request[srv.ipc] = max(usage.peak(srv, t) - before, MIB) / 4
                drain(usage, srv)
            idle_gpu, total = gpu_memory_mib(gpu, backend=backend)
            free = (total - idle_gpu) * MIB
            # More than the batch limit would only queue.
            n = {s.ipc: min(math.ceil(TARGET * free / per_request[s.ipc]), ELASTIC_BATCH)
                 for s in (a, b)}
            mem.update(free=free / MIB, per_request_a=per_request[a.ipc] / MIB,
                       per_request_b=per_request[b.ipc] / MIB, n_a=n[a.ipc], n_b=n[b.ipc])

            # 1. A takes most of the free memory.
            a_idle = usage.used(a)
            t = time.time()
            results = burst(a, pool, n[a.ipc], 10_000)
            a_growth = usage.peak(a, t) - a_idle
            free_at_a_peak = (total - usage.gpu_peak_mib(t)) * MIB
            res.add("a_requests_ok", all(r.ok for r in results),
                    f"{sum(not r.ok for r in results)}/{len(results)} failed")
            res.add("a_filled_memory", a_growth > 0.5 * free,
                    f"A grew {a_growth / MIB:.0f} MiB of {free / MIB:.0f} MiB free")

            # 2. A gives its KV memory back.
            a_after = drain(usage, a)
            mem["gpu_free_after_a"] = total - gpu_memory_mib(gpu, backend=backend)[0]
            res.add("a_released_memory", a_after - a_idle < 0.5 * a_growth,
                    f"A still holds {(a_after - a_idle) / MIB:.0f} of the "
                    f"{a_growth / MIB:.0f} MiB it grew")

            # 3. B grows past what was free while A was at its peak.
            b_idle = usage.used(b)
            t = time.time()
            results = burst(b, pool, n[b.ipc], 20_000)
            b_growth = usage.peak(b, t) - b_idle
            res.add("b_requests_ok", all(r.ok for r in results),
                    f"{sum(not r.ok for r in results)}/{len(results)} failed")
            res.add("b_reused_a_memory", b_growth > free_at_a_peak,
                    f"B grew {b_growth / MIB:.0f} MiB; {free_at_a_peak / MIB:.0f} MiB "
                    "was free at A's peak")
            drain(usage, b)

            # 4. Both at once. With a TP server as A, B's load lands once A
            # holds half of what it grew, so that A's rank on B's GPU runs
            # short while its other ranks do not; A must finish once B's
            # prefix cache is reset. A's log from here on is the evidence
            # for the miss checks; what it logged before is not.
            log_a = ct_a.out_dir / case_a.name / "serve.log"
            contention_start = log_a.stat().st_size if log_a.exists() else 0
            fa = pool.submit(burst, a, pool, n[a.ipc], 30_000)
            if pair.tp_a > 1:
                deadline = time.time() + 120
                while usage.used(a) - a_after < 0.5 * a_growth and time.time() < deadline:
                    time.sleep(1)
                held = usage.used(a) - a_after
                mem["a_held_at_b_load"] = held / MIB
                res.add("a_held_at_b_load", held >= 0.5 * a_growth,
                        f"A held {held / MIB:.0f} of the {a_growth / MIB:.0f} MiB it grew "
                        "when B's load landed")
                results = burst(b, pool, n[b.ipc], 40_000)
                drain(usage, b)
                results += fa.result()
            else:
                fb = pool.submit(burst, b, pool, n[b.ipc], 40_000)
                results = fa.result() + fb.result()
            res.add("contended_requests_ok", all(r.ok for r in results),
                    f"{sum(not r.ok for r in results)}/{len(results)} failed")
            mem.update(a_growth=a_growth / MIB, a_after=(a_after - a_idle) / MIB,
                       free_at_a_peak=free_at_a_peak / MIB, b_growth=b_growth / MIB)
        if pair.tp_a > 1:
            res.log["a_log_contention_offset"] = contention_start
            res.checks += tp_miss_checks(phase_log(log_a, contention_start), pair.tp_a)

        for host, srv in started:
            after = srv.client.run_phase("probe", probes, 32, 1)
            same = all(x.token_ids == y.token_ids
                       for x, y in zip(base[srv.ipc].results, after.results))
            res.add(f"{srv.case.name}_probe_unchanged", after.all_ok and same)
            res.add(f"{srv.case.name}_alive", host.alive(srv.pid))
        return res
    finally:
        if usage is not None:
            usage.stop()
            # Per-second timeline, MiB: GPU memory used and each server's KV.
            timeline = [{"t": round(t, 1), "gpu": g,
                         **{srv.case.name: usage.of(srv, u) >> 20 for _, srv in started}}
                        for t, g, u in usage.samples]
            (ct_a.out_dir / f"{pair.name}-usage.json").write_text(json.dumps(timeline))
        for host, srv in started:
            stop_and_check(host, srv, res, prefix=f"{srv.case.name}_")
        if ballast is not None:
            ct_a.stop_server(ballast)
        check_gpu_released(res, ct_a.gpus, backend=backend,
                           ignore_pids=getattr(ct_a, "baseline_pids", ()))
