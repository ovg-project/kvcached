# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""A kvcached server's memory limit is lowered while its prefix cache holds
most of its KV memory, then raised again.

The limit is set with `kvctl limit` next to the server:
  1. the prefix cache is filled with distinct long prompts;
  2. the limit is lowered to a quarter of what the cache grew, and the idle
     server must evict its prefix cache down to it;
  3. short and long requests must succeed without exceeding it;
  4. the limit is restored, and the server must grow past the lower one.
Greedy probes before and after must give the same tokens.

A server with speculative decoding (#773) goes on from there, with the second
fill in its prefix cache:
  5. the limit is lowered again while requests that fit under it are
     decoding, and the client cancels some of them;
  6. the prefix cache is reset, which must leave the server with its idle
     usage, and prompts that continue a shared document must then reuse the
     prefix cache and give the tokens they gave before step 1.
SGLang drafts n-grams from everything the server has decoded, and a prefix
cache reset clears that too. So with speculative decoding every request whose
tokens are compared follows a reset.
"""

from __future__ import annotations

import fcntl
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from e2e import client as cl
from e2e.elastic import MIB, SEGMENT, Usage
from e2e.matrix import Case, LimitTest
from e2e.run import (
    CaseResult,
    Container,
    Server,
    check_gpu_released,
    check_spec_decode,
    launch,
    stop_and_check,
)

FILL_REQUESTS = 24
FILL_WORDS = 1500
SHORT_REQUESTS = 100
SHORT_WORDS = 150
LONG_REQUESTS = 4
LONG_WORDS = 1200
# How long the idle server may take to evict down to a lowered limit.
IDLE_TIMEOUT = 30
# With speculative decoding: short requests, sent one after another on each of
# DECODE_WORKERS connections, keep the server decoding from before the limit
# is lowered until DECODE_SECONDS after. The streamed requests the client
# cancels ask for more tokens, so that they are still decoding then.
DECODE_WORKERS = 4
DECODE_WORDS = 150
DECODE_TOKENS = 64
DECODE_SECONDS = 5
CANCELLED_REQUESTS = 4
CANCELLED_TOKENS = 4096

# For setup.json (the CI results issue shows it); keep in step with run_limit.
WORKLOAD = (
    "one kvcached server, contiguous KV layout",
    f"fill: {FILL_REQUESTS} distinct {FILL_WORDS}-word filler prompts with 1 output token, "
    "8 at a time",
    "`kvctl limit` lowers the server's limit to its idle usage plus a quarter of what the "
    "fill added",
    f"load under the lower limit: {SHORT_REQUESTS} distinct {SHORT_WORDS}-word prompts with "
    f"16 output tokens, 8 at a time, then {LONG_REQUESTS} distinct {LONG_WORDS}-word prompts "
    "with 16 output tokens, one at a time",
    "the limit is restored and the fill is repeated with new prompts",
    "3 greedy probe prompts of 32 tokens before and after",
)
CHECKS = {
    "<server>_ready": "the server answers /health within the ready timeout",
    "limit_set": "`kvctl limit` succeeds, when lowering and when restoring the limit",
    "limit_cache_filled": "every fill request succeeds and the KV usage grows",
    "limit_released_idle": f"within {IDLE_TIMEOUT} s of lowering the limit, with no "
                           "requests, the KV usage is within it",
    "limit_requests_ok": "every request under the lower limit succeeds",
    "limit_held_under_load": "the KV usage stays within the lower limit under that load",
    "limit_raised_regrows": "after the limit is restored, the KV usage grows past the "
                            "lower one",
    "<server>_probe_unchanged": "the probes give the same tokens before and after",
    "<server>_alive": "the server is still running at the end",
    "<server>_<shutdown check>": "the shutdown and cleanup checks of the server",
}
# What a server with speculative decoding does and checks on top; setup.json
# lists these when the run has such a test. Keep in step with
# shrink_while_decoding.
SPEC_DECODE_WORKLOAD = (
    f"with speculative decoding, after the second fill: distinct {DECODE_WORDS}-word prompts "
    f"with {DECODE_TOKENS} output tokens, one after another on each of {DECODE_WORKERS} "
    f"connections, and {CANCELLED_REQUESTS} streamed ones asking for {CANCELLED_TOKENS} tokens",
    "once every streamed request has output, `kvctl limit` lowers the limit again and the "
    f"client drops the streamed requests' connections; the others go on for {DECODE_SECONDS} s",
    "the prefix cache is reset; 4 prompts that continue a shared 1300-word document, 32 "
    "output tokens, one at a time, twice, as before the first fill; the limit is restored",
    "the prefix cache is reset before those prompts and before the probes, each time",
)
SPEC_DECODE_CHECKS = {
    "spec_decode_active": "the server drafted tokens and accepted some of them during that "
                          "load",
    "limit_spec_cancelled": "every streamed request was cancelled after its first output, "
                            "once the limit was lowered",
    "limit_spec_requests_ok": "every other request of that load succeeds, and some of them "
                              "ended after the limit was lowered",
    "limit_spec_shrunk": "the KV usage was above the lower limit when it was set, and is "
                         "within it when the load ends",
    "limit_spec_reset_released": f"within {IDLE_TIMEOUT} s of the prefix cache reset after "
                                 "that load, the KV usage is no higher than the idle server's",
    "limit_spec_prefix_reused": "the second time, every one of the 4 prompts takes more than "
                                "half of its tokens from the prefix cache and reports the "
                                "cached tokens it did before the first fill, and more than "
                                "half of the prompts give the same tokens as then",
    "limit_spec_reset": "the other prefix cache resets succeed",
}


def read_limit(ipc: str) -> int:
    with open(f"/dev/shm/{ipc}", "rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        return SEGMENT.unpack(f.read(SEGMENT.size))[0]


def set_limit(ct: Container, ipc: str, limit: int) -> str:
    """Run `kvctl limit` where the server runs: its segment belongs to the
    server's user. Return the error, if any."""
    proc = ct.exec(f"kvctl limit {shlex.quote(ipc)} {int(limit)}")
    return "" if proc.returncode == 0 else proc.stderr.decode(errors="replace")[-300:]


def load(srv: Server, pool: ThreadPoolExecutor, n: int, words: int, max_tokens: int,
         seed: int) -> list[cl.Result]:
    futures = [pool.submit(srv.client.generate, cl.long_prompt(words, seed + i), max_tokens,
                           True) for i in range(n)]
    return [f.result() for f in futures]


def failures(results: list[cl.Result]) -> str:
    return f"{sum(not r.ok for r in results)}/{len(results)} failed"


def reuse_rounds(srv: Server) -> cl.Phase:
    """Prompts that continue a shared document, one at a time, twice. Return
    the second round, whose prompts are in the prefix cache."""
    prompts = cl.apc_prompts(copy_spans=True)
    srv.client.run_phase("reuse", prompts, 32, 1)
    return srv.client.run_phase("reuse", prompts, 32, 1)


def shrink_while_decoding(ct: Container, srv: Server, usage: Usage, pool: ThreadPoolExecutor,
                          res: CaseResult, idle: int, limit: int, original: int,
                          reference: cl.Phase) -> None:
    """Lower the limit while a speculative-decoding server decodes, and cancel
    requests it is decoding (#773). The server starts with its prefix cache
    full, which does not fit under the lower limit; the requests do.
    reference is what reuse_rounds gave before the test."""
    decoding, cancel, stop = threading.Semaphore(0), threading.Event(), threading.Event()

    def decode(worker: int) -> list[tuple[float, cl.Result]]:
        """Requests one after another until told to stop, each with the time it ended."""
        ended: list[tuple[float, cl.Result]] = []
        while not stop.is_set():
            prompt = cl.long_prompt(DECODE_WORDS, 90_000 + 1000 * worker + len(ended))
            result = srv.client.generate(prompt, DECODE_TOKENS, True)
            ended.append((time.time(), result))
        return ended

    counters = srv.client.spec_decode_counters()
    workers = [pool.submit(decode, worker) for worker in range(DECODE_WORKERS)]
    streams = [pool.submit(srv.client.cancel_while_decoding,
                           cl.long_prompt(DECODE_WORDS, 99_000 + i), CANCELLED_TOKENS,
                           decoding.release, cancel) for i in range(CANCELLED_REQUESTS)]
    for _ in streams:
        decoding.acquire()
    before = usage.used(srv)
    error = set_limit(ct, srv.ipc, limit)
    lowered = time.time()
    cancel.set()
    time.sleep(DECODE_SECONDS)
    stop.set()
    ends = [f.result() for f in streams]
    ended = [pair for f in workers for pair in f.result()]
    after = usage.used(srv)
    results = [r for _, r in ended]
    res.add("limit_set", not error, error)
    res.add("limit_spec_cancelled", all(end == "cancelled" for end in ends), ", ".join(ends))
    later = sum(t > lowered for t, _ in ended)
    res.add("limit_spec_requests_ok", all(r.ok for r in results) and later > 0,
            f"{failures(results)}; {later} ended after the limit was lowered")
    now = srv.client.spec_decode_counters()
    check_spec_decode(res, {name: now[name] - counters.get(name, 0) for name in now})
    res.add("limit_spec_shrunk", before > limit >= after,
            f"{before / MIB:.0f} MiB when the limit was lowered to {limit / MIB:.0f} MiB, "
            f"{after / MIB:.0f} MiB when the load ended")

    reset = srv.client.reset_prefix_cache()
    start = time.time()
    drained = usage.used(srv)
    while drained > idle and time.time() - start < IDLE_TIMEOUT:
        time.sleep(1)
        drained = usage.used(srv)
    res.add("limit_spec_reset_released", reset and drained <= idle,
            f"{drained / MIB:.0f} MiB after {time.time() - start:.0f} s, "
            f"idle {idle / MIB:.0f} MiB")
    # Prefix reuse under the lower limit, against the same before the test.
    warm = reuse_rounds(srv)
    error = set_limit(ct, srv.ipc, original)
    res.add("limit_set", not error, error)
    cached = [r.cached_tokens for r in warm.results]
    same = sum(w.token_ids == r.token_ids for w, r in zip(warm.results, reference.results))
    res.add("limit_spec_prefix_reused",
            warm.all_ok and reference.all_ok and 2 * same > len(warm.results)
            and all(2 * (r.cached_tokens or 0) > (r.prompt_tokens or 0) for r in warm.results)
            and cached == [r.cached_tokens for r in reference.results],
            f"cached tokens {cached} of {[r.prompt_tokens for r in warm.results]}, "
            f"{[r.cached_tokens for r in reference.results]} before the test; {same} of "
            f"{len(warm.results)} prompts give the same tokens")
    res.log["memory_mib"].update(decoding=before / MIB, decoded=after / MIB,
                                 after_reset=drained / MIB)


def run_limit(ct: Container, test: LimitTest, run_id: str, port: int,
              timeout: float) -> CaseResult:
    res = CaseResult(test.name)
    case = Case(test.engine, test.model, "c1", tag="limit", spec_decode=test.spec_decode)
    srv: Optional[Server] = None
    usage: Optional[Usage] = None
    try:
        srv = launch(ct, case, run_id, port)
        res.log["setup"] = {"kind": "limit", **srv.setup}
        ready = srv.client.wait_ready(timeout, lambda: ct.alive(srv.pid))
        res.add(f"{case.name}_ready", ready)
        if not ready:
            return res
        probes = cl.BASE_PROMPTS[:3]
        reference: Optional[cl.Phase] = None
        if test.spec_decode:
            reset = srv.client.reset_prefix_cache()
            reference = reuse_rounds(srv)
            res.add("limit_spec_reset", reset and srv.client.reset_prefix_cache())
        base = srv.client.run_phase("probe", probes, 32, 1)
        usage = Usage(ct.gpu, (srv.ipc,))
        mem: dict[str, float] = {}
        res.log["memory_mib"] = mem

        with ThreadPoolExecutor(max_workers=8) as pool:
            idle = usage.used(srv)
            results = load(srv, pool, FILL_REQUESTS, FILL_WORDS, 1, 50_000)
            filled = usage.used(srv)
            res.add("limit_cache_filled", all(r.ok for r in results) and filled > idle,
                    f"{failures(results)}; KV grew from {idle / MIB:.0f} to "
                    f"{filled / MIB:.0f} MiB")

            limit = idle + (filled - idle) // 4
            original = read_limit(srv.ipc)
            error = set_limit(ct, srv.ipc, limit)
            res.add("limit_set", not error, error)
            if error:
                return res
            start = time.time()
            released = usage.used(srv)
            while released > limit and time.time() - start < IDLE_TIMEOUT:
                time.sleep(1)
                released = usage.used(srv)
            res.add("limit_released_idle", released <= limit,
                    f"{released / MIB:.0f} MiB after {time.time() - start:.0f} s, "
                    f"limit {limit / MIB:.0f} MiB")

            start = time.time()
            results = load(srv, pool, SHORT_REQUESTS, SHORT_WORDS, 16, 60_000)
            with ThreadPoolExecutor(max_workers=1) as one:
                results += load(srv, one, LONG_REQUESTS, LONG_WORDS, 16, 70_000)
            # Samples are a second apart; a short load can end between two.
            peak = max(usage.peak(srv, start), usage.used(srv))
            res.add("limit_requests_ok", all(r.ok for r in results), failures(results))
            res.add("limit_held_under_load", peak <= limit,
                    f"peak {peak / MIB:.0f} MiB, limit {limit / MIB:.0f} MiB")

            error = set_limit(ct, srv.ipc, original)
            res.add("limit_set", not error, error)
            start = time.time()
            results = load(srv, pool, FILL_REQUESTS, FILL_WORDS, 1, 80_000)
            regrown = max(usage.peak(srv, start), usage.used(srv))
            res.add("limit_raised_regrows", all(r.ok for r in results) and regrown > limit,
                    f"{failures(results)}; peak {regrown / MIB:.0f} MiB")
            mem.update(idle=idle / MIB, filled=filled / MIB, limit=limit / MIB,
                       released=released / MIB, peak_under_limit=peak / MIB,
                       regrown=regrown / MIB)
            if reference is not None:
                shrink_while_decoding(ct, srv, usage, pool, res, idle, limit, original,
                                      reference)

        if reference is not None:
            res.add("limit_spec_reset", srv.client.reset_prefix_cache())
        after = srv.client.run_phase("probe", probes, 32, 1)
        same = all(x.token_ids == y.token_ids for x, y in zip(base.results, after.results))
        res.add(f"{case.name}_probe_unchanged", after.all_ok and same)
        res.add(f"{case.name}_alive", ct.alive(srv.pid))
        return res
    finally:
        if usage is not None:
            usage.stop()
        if srv is not None:
            stop_and_check(ct, srv, res, prefix=f"{case.name}_")
        check_gpu_released(res, ct.gpus)
