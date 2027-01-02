# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Two kvcached servers with different priorities on one GPU: the lower one
gives its memory back once the higher one posts its demand (#585).

L, the lower priority, fills the GPU with prefix cache and goes idle; H, the
higher priority, then gets a burst it does not have the memory for. The
watermark and reclaim must move the memory with no outside control, where
the limit case needs an operator's `kvctl limit`:
  1. `kvctl priority` sets L below H, before any load;
  2. L's load fills most of the free memory with prefix cache, which it
     keeps while idle (its retention cap is lifted at startup);
  3. H gets enough concurrent long requests to need most of what L holds on
     top of what is free: the ledger must show H's shortfall and L's
     watermark, L must release most of what it grew, and H must grow past
     what was free when its burst landed, which it can only do with the
     memory L gave back; the charges must move with the pages, one ledger
     sample showing both, L's charge below its pre-burst baseline and H's
     past its own by more than was free, since usage alone can rise on
     H's own preallocated pages;
  4. every request of both servers must finish, and greedy probes before
     and after must give the same tokens on each server.
The ledger evidence comes from `kvctl list --json` sampled during the burst,
the reader kvcached provides; the file layout stays private to kvcached.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Optional, Sequence

from e2e import client as cl
from e2e.elastic import (
    MAX_TOKENS,
    MIB,
    PROMPT_WORDS,
    TARGET,
    Usage,
    burst,
    drain,
    emulated_gpu_utilization,
    gpu_memory_mib,
    start_ballast,
)
from e2e.limit import failures, load
from e2e.matrix import BATCH_FLAG, ELASTIC_BATCH, Case, PriorityPair
from e2e.run import (
    CaseResult,
    Check,
    Container,
    Server,
    case_setup,
    check_gpu_released,
    default_kv_layout,
    gpu_info,
    launch,
    stop_and_check,
)

# Larger is more important; the values go to `kvctl priority`.
PRIORITY_L = 0
PRIORITY_H = 1
# The fill runs 8 requests at a time, like the limit case's, so L's cache,
# not its running requests, holds the memory. It can need more requests than
# the batch limit, since every finished prompt stays cached; the cap only
# bounds a miscalibrated run, and the ballast emulates a smaller GPU.
FILL_CONCURRENCY = 8
FILL_CAP = 4 * ELASTIC_BATCH
# Seconds between ledger samples. A higher priority's demand is rewritten
# every scheduling step, so it can be up for well under a second; the lower
# priority's own reclaim watcher polls the ledger this often while it
# releases (kvcached/integration/vllm/patches.py).
LEDGER_POLL = 0.05
# Bounds a sampler the harness failed to stop; longer than any burst.
LEDGER_DEADLINE = 3600
# One process next to the servers runs kvctl's `list --json` every
# LEDGER_POLL seconds and prints one [time, output] JSON line per sample.
# A kvctl run per sample takes about 2.3 s (docker exec, Python and kvcached
# start-up), longer than one step's demand lasts.
LEDGER_SAMPLER = """\
import contextlib, io, json, sys, time
from kvcached.cli.kvctl import cmd_list
period, deadline = float(sys.argv[1]), time.time() + float(sys.argv[2])
ipcs = sys.argv[3:]
try:
    while time.time() < deadline:
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                cmd_list(ipcs, json_out=True)
        except Exception as error:
            print(repr(error), file=sys.stderr, flush=True)
            out = io.StringIO()
        print(json.dumps([time.time(), out.getvalue()]), flush=True)
        time.sleep(period)
except KeyboardInterrupt:
    pass
"""

# For setup.json (the CI results issue shows it); keep in step with run_priority.
WORKLOAD = (
    "two kvcached servers on one GPU, contiguous KV layout and a batch limit of "
    f"{ELASTIC_BATCH}; L starts first, then H",
    "L keeps every finished prompt: it starts with KVCACHED_MAX_CACHED_TOKENS=-1",
    f"`kvctl priority` sets L to {PRIORITY_L} and H to {PRIORITY_H} before any load",
    "calibration: 4 fill-shaped requests on L and 4 burst-shaped requests on H "
    "measure the KV memory one request holds",
    f"fill: distinct {PROMPT_WORDS}-word filler prompts with 1 output token, "
    f"{FILL_CONCURRENCY} at a time, sized to {TARGET:.0%} of the free memory; "
    "L then idles",
    f"burst: distinct {PROMPT_WORDS}-word filler prompts with {MAX_TOKENS} output "
    f"tokens and ignore_eos, all at once, sized to {TARGET:.0%} of the free memory "
    "plus what L holds",
    "`kvctl list --json` is read once just before the burst for both servers' "
    f"charged-bytes baseline, then sampled every {LEDGER_POLL * 1000:.0f} ms during it "
    "by one kvctl process in the servers' container for "
    "H's shortfall, L's watermark and both charges; the charge handoff reads "
    "only samples that carry an explicit charge for both servers",
    "3 greedy probe prompts of 32 tokens on each server before and after",
)
CHECKS = {
    "<server>_ready": "the server answers /health within the ready timeout",
    "priority_set": "`kvctl priority` succeeds, for L and for H",
    "l_requests_ok, h_requests_ok": "every request of the server's own load succeeds",
    "l_filled_memory": "L's KV usage grows by more than half of the free memory",
    "l_held_at_burst": "when H's burst lands, L still holds at least half of what it "
                       "grew, the pressure the next checks need",
    "h_shortfall_posted": "a ledger sample during the burst shows a shortfall posted "
                          "by H",
    "l_watermark_raised": "a ledger sample during the burst shows a watermark on L",
    "l_released_for_h": "after the burst, L holds less than half of what it grew",
    "h_reused_l_memory": "H's KV usage grows past what was free when its burst "
                         "landed",
    "charges_handed_off": "one burst sample carries both servers' explicit "
                          "charges, L's below its pre-burst baseline and H's "
                          "more than the initial free bytes above its own",
    "<server>_probe_unchanged": "the probes give the same tokens before and after",
    "<server>_alive": "the server is still running at the end",
    "<server>_<shutdown check>": "the shutdown and cleanup checks of each server",
}


def set_priority(ct: Container, ipc: str, priority: int) -> str:
    """Run `kvctl priority` where the server runs: its segment and ledger
    belong to the server's user. kvctl prints the publish result and exits 0
    even when the publish was rejected, so only an accepted publish passes.
    Return the error, if any."""
    proc = ct.exec(f"kvctl priority {shlex.quote(ipc)} {int(priority)}")
    if proc.returncode != 0:
        return proc.stderr.decode(errors="replace")[-300:] or "kvctl failed"
    lines = proc.stdout.decode(errors="replace").strip().splitlines()
    try:
        result = json.loads(lines[-1]) if lines else {}
    except ValueError:
        result = {}
    if result.get("accepted") is True:
        return ""
    return lines[-1][-300:] if lines else "no kvctl output"


def ledger_stats(text: str, ipcs: Sequence[str]) -> dict[str, dict[str, int]]:
    """The case's ledger fields per instance, summed over its GPUs, from the
    JSON `kvctl list --json` prints. An instance the output does not carry (a
    dead server, a kvctl without these fields) is absent. A missing watermark
    or shortfall counts as 0, their checks need a positive sample, but a
    missing charge stays distinct from a measured zero: unless the GPU list
    is non-empty and every row carries charged_bytes, the key is left out,
    no observation, so a charge check can never read missing evidence as a
    real value."""
    try:
        entries = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(entries, list):
        return {}
    stats: dict[str, dict[str, int]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("ipc") not in ipcs:
            continue
        gpus = [g for g in entry.get("gpus") or () if isinstance(g, dict)]
        fields = {field: sum(int(g.get(field, 0)) for g in gpus)
                  for field in ("watermark_bytes", "shortfall_bytes")}
        if gpus and all(isinstance(g.get("charged_bytes"), int) for g in gpus):
            fields["charged_bytes"] = sum(g["charged_bytes"] for g in gpus)
        stats[entry["ipc"]] = fields
    return stats


def read_samples(text: str, ipcs: Sequence[str]) -> list[tuple[float, dict[str, dict[str, int]]]]:
    """The sampler's output as (time, ledger_stats) pairs. A line that is not
    one [time, output] pair, such as the last line cut off when the sampler
    stopped, is skipped."""
    samples = []
    for line in text.splitlines():
        try:
            t, out = json.loads(line)
            samples.append((float(t), ledger_stats(out, ipcs)))
        except (TypeError, ValueError):
            continue
    return samples


class Ledger:
    """Sample both servers' ledger state during the burst via `kvctl list
    --json`, run where the servers run, as `kvctl priority` is. The
    constructor takes one synchronous sample, the pre-burst baseline the
    charge checks compare against, then starts the sampler process and
    returns once its first sample is in its log, `<name>/serve.log`."""

    def __init__(self, ct: Container, ipcs: Sequence[str], name: str) -> None:
        self.ct = ct
        self.ipcs = tuple(ipcs)
        self.samples: list[tuple[float, dict[str, dict[str, int]]]] = []
        self.baseline = self._sample()
        self.log = ct.out_dir / name / "serve.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._pid: Optional[str] = ct.start_server(
            name, {}, ["python3", "-c", LEDGER_SAMPLER, str(LEDGER_POLL),
                       str(LEDGER_DEADLINE), *self.ipcs])
        deadline = time.time() + 120
        while time.time() < deadline and not self._read():
            time.sleep(0.2)

    def _sample(self) -> dict[str, dict[str, int]]:
        proc = self.ct.exec(f"kvctl list --json {shlex.join(self.ipcs)}", timeout=60)
        text = proc.stdout.decode(errors="replace") if proc.returncode == 0 else ""
        stats = ledger_stats(text, self.ipcs)
        self.samples.append((time.time(), stats))
        return stats

    def _read(self) -> list[tuple[float, dict[str, dict[str, int]]]]:
        text = self.log.read_text(errors="replace") if self.log.exists() else ""
        return read_samples(text, self.ipcs)

    def peak(self, ipc: str, field: str, since: float = 0.0) -> int:
        return max((s.get(ipc, {}).get(field, 0) for t, s in self.samples if t >= since),
                   default=0)

    def base(self, ipc: str, field: str) -> Optional[int]:
        """The baseline value, None when the pre-burst sample did not carry
        the instance or an explicit value of the field: missing evidence
        fails a check instead of passing."""
        return self.baseline.get(ipc, {}).get(field)

    def pairs(self, left: str, right: str, field: str,
              since: float = 0.0) -> list[tuple[int, int]]:
        """The field's (left, right) values from the samples that carry it
        explicitly for both instances, in sample order: the handoff must be
        shown by complete samples, never stitched together from one-sided
        extremes of split or partial rows."""
        return [(s[left][field], s[right][field]) for t, s in self.samples
                if t >= since and field in s.get(left, {})
                and field in s.get(right, {})]

    def timeline(self) -> list[dict[str, Any]]:
        """Per-sample ledger stats in MiB, for the case log, keeping only the
        samples that differ from the one before; every sample stays in the
        sampler's own log."""
        rows: list[dict[str, Any]] = []
        last = None
        for t, s in self.samples:
            stats = {ipc: {k: v >> 20 for k, v in s.get(ipc, {}).items()}
                     for ipc in self.ipcs}
            if stats != last:
                rows.append({"t": round(t, 2), **stats})
                last = stats
        return rows

    def stop(self) -> None:
        if self._pid is None:
            return
        self.ct.stop_server(self._pid, timeout=10)
        self._pid = None
        self.samples = sorted(self.samples + self._read(), key=lambda s: s[0])


def priority_checks(mem: Mapping[str, float], shortfall_h: int, watermark_l: int,
                    baselines: Mapping[str, Optional[int]],
                    burst_charges: Sequence[tuple[int, int]]) -> list[Check]:
    """Whether the memory and the ledger moved as #585's watermark semantics
    say. `mem` is in bytes: L's usage idle (l_idle), what the fill grew it
    (l_growth), at the burst (l_at_burst) and after it (l_after), H's growth
    during the burst (h_growth), and the GPU memory free when the burst
    landed (free_at_burst). The ledger peaks are H's posted shortfall and
    L's watermark during the burst, 0 when no sample carried one.
    `baselines` maps "l" and "h" to the server's explicit pre-burst charge,
    None when the baseline did not carry one, and `burst_charges` is the
    (L, H) charge pairs of the burst samples that carry both explicitly:
    usage can rise on H's own preallocated pages and one-sided extremes can
    stitch a handoff out of split rows, so the handoff needs one complete
    sample with L's charge below its baseline and H's more than the free
    bytes above its own."""
    held = mem["l_at_burst"] - mem["l_idle"]
    kept = mem["l_after"] - mem["l_idle"]
    grew = f"of the {mem['l_growth'] / MIB:.0f} MiB it grew"
    free = mem["free_at_burst"]
    l_base, h_base = baselines["l"], baselines["h"]
    witness: list[tuple[int, int]] = []
    if l_base is not None and h_base is not None:
        witness = [(low, high) for low, high in burst_charges
                   if low < l_base and high - h_base > free]

    def handoff() -> str:
        if l_base is None or h_base is None:
            gone = " and ".join(n for n, v in (("L", l_base), ("H", h_base))
                                if v is None)
            return f"no explicit pre-burst charge for {gone}"
        if not burst_charges:
            return "no burst sample carries an explicit charge for both servers"
        low, high = (witness or sorted(burst_charges,
                                       key=lambda p: p[0] - p[1]))[0]
        where = ("a complete burst sample" if witness else
                 f"the closest of {len(burst_charges)} complete burst samples")
        return (f"{where} has L charged {low / MIB:.0f} MiB against "
                f"{l_base / MIB:.0f} MiB just before the burst and H "
                f"{high / MIB:.0f} MiB from {h_base / MIB:.0f} MiB, with "
                f"{free / MIB:.0f} MiB free at its start")

    return [
        Check("l_held_at_burst", held >= 0.5 * mem["l_growth"],
              f"L held {held / MIB:.0f} MiB {grew} when H's burst landed"),
        Check("h_shortfall_posted", shortfall_h > 0,
              f"H's largest sampled shortfall is {shortfall_h / MIB:.0f} MiB"),
        Check("l_watermark_raised", watermark_l > 0,
              f"L's largest sampled watermark is {watermark_l / MIB:.0f} MiB"),
        Check("l_released_for_h", kept < 0.5 * mem["l_growth"],
              f"L still holds {kept / MIB:.0f} MiB {grew}"),
        Check("h_reused_l_memory", mem["h_growth"] > mem["free_at_burst"],
              f"H grew {mem['h_growth'] / MIB:.0f} MiB; {mem['free_at_burst'] / MIB:.0f} "
              "MiB was free when its burst landed"),
        Check("charges_handed_off", bool(witness), handoff()),
    ]


def latency_ms(results: Sequence[cl.Result]) -> dict[str, float]:
    """p50 and max request latency, for the per-server service record."""
    seconds = [r.latency_s for r in results] or [0.0]
    return {"p50": round(statistics.median(seconds) * 1000, 1),
            "max": round(max(seconds) * 1000, 1)}


def run_priority(ct_l: Container, ct_h: Container, pair: PriorityPair, run_id: str,
                 base_port: int, timeout: float, emulate_gpu_mib: int = 0) -> CaseResult:
    """Server L runs in ct_l and server H in ct_h, both on the run's GPU
    pair.gpu, where memory is sampled."""
    res = CaseResult(pair.name)
    backend = getattr(ct_l, "backend", None)
    if pair.gpu >= len(gpu_info(ct_l.gpus, backend=backend)):
        res.add("gpus_available", False, f"the case needs GPU {pair.gpu} of the run")
        return res
    gpu = ct_l.host_gpu(pair.gpu)
    ballast: Optional[str] = None
    ballast_env: dict[str, str] = {}
    if emulate_gpu_mib:
        _, total = gpu_memory_mib(gpu, backend=backend)
        if total > emulate_gpu_mib:
            ballast = start_ballast(ct_l, total - emulate_gpu_mib, pair.gpu)
            res.log["ballast_mib"] = total - emulate_gpu_mib
            if "KVCACHED_GPU_UTILIZATION" not in os.environ:
                ballast_env["KVCACHED_GPU_UTILIZATION"] = emulated_gpu_utilization(
                    emulate_gpu_mib, total)
    kv_layout = pair.layout or default_kv_layout(backend)
    case_l = Case(pair.engine_l, pair.model_l, kv_layout, tag="priority-lo")
    case_h = Case(pair.engine_h, pair.model_h, kv_layout, tag="priority-hi")
    setup: dict[str, Any] = {"kind": "priority", "gpu": gpu, "batch": ELASTIC_BATCH,
                             "priorities": {"l": PRIORITY_L, "h": PRIORITY_H},
                             "l": case_setup(case_l), "h": case_setup(case_h)}
    res.log["setup"] = setup
    started: list[tuple[Container, Server]] = []
    usage: Optional[Usage] = None
    ledger: Optional[Ledger] = None
    try:
        # Start one after the other so the second sees the first's weights.
        # L keeps every finished prompt: the fill, not a retention cap, must
        # decide how much its idle cache holds.
        for host, case, port, extra, env in (
                (ct_l, case_l, base_port + 1, pair.extra_args_l,
                 {**ct_l.gpu_env(pair.gpu), **ballast_env, "KVCACHED_MAX_CACHED_TOKENS": "-1"}),
                (ct_h, case_h, base_port + 2, pair.extra_args_h,
                 {**ct_h.gpu_env(pair.gpu), **ballast_env})):
            batch = (BATCH_FLAG[case.engine], str(ELASTIC_BATCH))
            srv = launch(host, case, run_id, port, extra_args=(*batch, *extra),
                         extra_env=env)
            setup["l" if case is case_l else "h"] = srv.setup
            started.append((host, srv))
            ready = srv.client.wait_ready(timeout, lambda: host.alive(srv.pid))
            res.add(f"{case.name}_ready", ready)
            if not ready:
                return res
        (_, low), (_, high) = started
        for (host, srv), prio in zip(started, (PRIORITY_L, PRIORITY_H)):
            error = set_priority(host, srv.ipc, prio)
            res.add("priority_set", not error, error)
            if error:
                return res
        probes = cl.BASE_PROMPTS[:3]
        base = {s.ipc: s.client.run_phase("probe", probes, 32, 1) for _, s in started}
        usage = Usage(gpu, (low.ipc, high.ipc), backend=backend)
        mem: dict[str, float] = {}
        res.log["memory_mib"] = mem
        lat: dict[str, dict[str, float]] = {}
        res.log["latency_ms"] = lat

        with ThreadPoolExecutor(max_workers=4 * ELASTIC_BATCH) as pool, \
                ThreadPoolExecutor(max_workers=FILL_CONCURRENCY) as fill_pool:
            # Calibrate L with the fill shape: a finished prompt stays in its
            # cache, so 4 requests' growth sizes one. H gets the burst shape,
            # requests that hold their KV until they finish.
            before = usage.used(low)
            load(low, fill_pool, 4, PROMPT_WORDS, 1, 1_000)
            per_fill = max(usage.used(low) - before, MIB) / 4
            drain(usage, low)
            before = usage.used(high)
            t = time.time()
            burst(high, pool, 4, 2_000)
            per_burst = max(usage.peak(high, t) - before, MIB) / 4
            drain(usage, high)

            # 1. L fills most of the free memory with prefix cache and idles.
            idle_gpu, total = gpu_memory_mib(gpu, backend=backend)
            free = (total - idle_gpu) * MIB
            l_idle = usage.used(low)
            n_fill = min(math.ceil(TARGET * free / per_fill), FILL_CAP)
            results = load(low, fill_pool, n_fill, PROMPT_WORDS, 1, 10_000)
            l_growth = usage.used(low) - l_idle
            lat["l_fill"] = latency_ms(results)
            res.add("l_requests_ok", all(r.ok for r in results), failures(results))
            res.add("l_filled_memory", l_growth > 0.5 * free,
                    f"L grew {l_growth / MIB:.0f} MiB of {free / MIB:.0f} MiB free")

            # 2. H's burst needs most of what L holds on top of what is
            # free. Its unfit requests post H's demand, the ledger shows it
            # as H's shortfall and L's watermark, and L, idle, must give its
            # cache back, which H maps. The burst-phase offsets locate this
            # phase in the servers' logs, as the elastic case's offset does.
            for name, case, ct in (("l", case_l, ct_l), ("h", case_h, ct_h)):
                log_path = ct.out_dir / case.name / "serve.log"
                res.log[f"{name}_log_burst_offset"] = (log_path.stat().st_size
                                                       if log_path.exists() else 0)
            burst_gpu, _ = gpu_memory_mib(gpu, backend=backend)
            free_at_burst = (total - burst_gpu) * MIB
            l_at_burst = usage.used(low)
            h_idle = usage.used(high)
            n_burst = min(math.ceil(
                TARGET * (free_at_burst + (l_at_burst - l_idle)) / per_burst),
                ELASTIC_BATCH)
            ledger = Ledger(ct_l, (low.ipc, high.ipc), f"{pair.name}-ledger")
            try:
                t_burst = time.time()
                results = burst(high, pool, n_burst, 20_000)
            finally:
                # The sampler is a process of its own: stop it even when the
                # burst raises.
                ledger.stop()
            h_growth = usage.peak(high, t_burst) - h_idle
            l_after = usage.used(low)
            lat["h_burst"] = latency_ms(results)
            res.add("h_requests_ok", all(r.ok for r in results), failures(results))
            mem.update(free=free / MIB, per_fill=per_fill / MIB,
                       per_burst=per_burst / MIB, n_fill=n_fill, n_burst=n_burst,
                       l_growth=l_growth / MIB, l_held=(l_at_burst - l_idle) / MIB,
                       l_kept=(l_after - l_idle) / MIB, h_growth=h_growth / MIB,
                       free_at_burst=free_at_burst / MIB)
            res.checks += priority_checks(
                {"l_idle": l_idle, "l_growth": l_growth, "l_at_burst": l_at_burst,
                 "l_after": l_after, "h_growth": h_growth,
                 "free_at_burst": free_at_burst},
                ledger.peak(high.ipc, "shortfall_bytes", t_burst),
                ledger.peak(low.ipc, "watermark_bytes", t_burst),
                {"l": ledger.base(low.ipc, "charged_bytes"),
                 "h": ledger.base(high.ipc, "charged_bytes")},
                ledger.pairs(low.ipc, high.ipc, "charged_bytes", t_burst))
            res.log["ledger_mib"] = ledger.timeline()
            drain(usage, high)

        for host, srv in started:
            after = srv.client.run_phase("probe", probes, 32, 1)
            same = all(x.token_ids == y.token_ids
                       for x, y in zip(base[srv.ipc].results, after.results))
            res.add(f"{srv.case.name}_probe_unchanged", after.all_ok and same)
            res.add(f"{srv.case.name}_alive", host.alive(srv.pid))
        return res
    finally:
        if ledger is not None:
            ledger.stop()
        if usage is not None:
            usage.stop()
            # Per-second timeline, MiB: GPU memory used and each server's KV.
            timeline = [{"t": round(t, 1), "gpu": g,
                         **{srv.case.name: usage.of(srv, u) >> 20 for _, srv in started}}
                        for t, g, u in usage.samples]
            (ct_l.out_dir / f"{pair.name}-usage.json").write_text(json.dumps(timeline))
        for host, srv in started:
            stop_and_check(host, srv, res, prefix=f"{srv.case.name}_")
        if ballast is not None:
            ct_l.stop_server(ballast)
        check_gpu_released(res, ct_l.gpus, backend=backend,
                           ignore_pids=getattr(ct_l, "baseline_pids", ()))
