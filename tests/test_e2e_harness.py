# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""GPU-free checks of the e2e driver's parsing and comparison logic."""

import json
import subprocess
import sys
import time
import types

import pytest
from e2e import client as cl
from e2e.matrix import ENGINES, MODELS, PROFILES, Case, Group
from e2e.run import CaseResult, apc_prompts_for, compare_with_native, ipc_name, parse_log

VLLM_LOG = """\
[kvcached][INFO] Successfully patched vllm: nixl_connector_compat, elastic_block_pool, \
model_runner_v2, kv_layout_v2, gpu_worker
Using kvcached process-local KV capacity: budget=1 bytes, weights=2 bytes, available=4096 bytes
GPU KV cache size: 1,142,198 tokens
Setting attention block size to 1024 tokens (was 784) so the KV unit (4194304 bytes) tiles the \
4194304-byte kvcached page
"""

SGLANG_LOG = """\
[kvcached][INFO] Successfully patched sglang: elastic_allocator, elastic_memory_pool
KV Cache is allocated. #tokens: 5454455, K size: 39.61 GB, V size: 39.61 GB
max_total_num_tokens=5454455
Traceback (most recent call last):
"""


def test_parse_vllm_log():
    info = parse_log(VLLM_LOG, ENGINES["vllm"])
    assert info["patched"] == ["nixl_connector_compat", "elastic_block_pool", "model_runner_v2",
                               "kv_layout_v2", "gpu_worker"]
    assert info["capacity"] == 4096
    assert info["tokens"] == [1142198]
    assert info["kvcached_lines"] == 1
    assert info["errors"] == []
    assert info["block_size"] == (1024, 784)


def test_parse_sglang_log_reports_errors():
    info = parse_log(SGLANG_LOG, ENGINES["sglang"])
    assert info["capacity"] == 5454455
    assert info["tokens"] == [5454455]
    assert info["errors"] == [r"Traceback \(most recent call last\)"]


def test_kvcached_cases_run_before_native():
    # On vLLM the native case takes the attention block size kvcached chose.
    assert [c.layout for c in Group("vllm", "qwen05b").cases()] == ["c1", "c0", None]
    assert [c.layout for c in Group("sglang", "qwen05b").cases()] == ["c1", "c0", None]
    assert Group("vllm", "qwen05b").cases()[-1].name == "vllm-qwen05b-native"
    assert Case("vllm", "qwen05b", "c1", tag="elastic").name == "elastic-vllm-qwen05b-kv_c1"


def test_case_arguments_for_tp_and_fp8_kv():
    case = Case("sglang", "qwen35_9b", "c0", tp=2, fp8_kv=True)
    assert case.name == "sglang-qwen35_9b-kv_c0-tp2-fp8kv"
    assert case.args()[-4:] == ("--tp-size", "2", "--kv-cache-dtype", "fp8_e4m3")
    assert Case("vllm", "qwen05b", None, tp=2).args()[-2:] == ("--tensor-parallel-size", "2")
    # Models an engine cannot serve get no group, and profiles list their engines.
    weekly = PROFILES["weekly"]
    assert ("sglang", "gemma4_12b") not in {(g.engine, g.model) for g in weekly.groups}
    assert weekly.engines == ("vllm", "sglang")


def test_speculative_decoding_cases():
    profile = PROFILES["spec_decode"]
    # On vLLM, non-contiguous pools refuse the draft model's smaller KV pages.
    assert [c.name for g in profile.groups for c in g.cases()] == [
        "vllm-qwen15b-kv_c1-ngram", "vllm-qwen15b-kv_c0-ngram", "vllm-qwen15b-native-ngram",
        "vllm-qwen15b-kv_c1-draft", "vllm-qwen15b-native-draft",
        "sglang-qwen15b-kv_c1-ngram", "sglang-qwen15b-kv_c0-ngram", "sglang-qwen15b-native-ngram",
        "sglang-qwen15b-kv_c1-draft", "sglang-qwen15b-kv_c0-draft", "sglang-qwen15b-native-draft",
        "sglang-qwen3_17b-kv_c1-eagle3", "sglang-qwen3_17b-kv_c0-eagle3",
        "sglang-qwen3_17b-native-eagle3",
        "vllm-qwen35_4b-kv_c1-mtp", "vllm-qwen35_4b-kv_c0-mtp", "vllm-qwen35_4b-native-mtp",
        "sglang-qwen35_4b-kv_c1-mtp", "sglang-qwen35_4b-native-mtp",
        "sglang-qwen3_17b-kv_c1-eagle3_tree", "sglang-qwen3_17b-kv_c0-eagle3_tree",
        "sglang-qwen3_17b-native-eagle3_tree"]
    # The model that drafts is fetched with the group's own. An MTP head is
    # part of its model.
    assert [g.models for g in profile.groups] == [
        *[("qwen15b",), ("qwen15b", "qwen05b")] * 2, ("qwen3_17b", "qwen3_17b_eagle3"),
        *[("qwen35_4b",)] * 2, ("qwen3_17b", "qwen3_17b_eagle3")]
    flag, config = profile.groups[1].cases()[0].args()[-2:]
    assert flag == "--speculative-config" and json.loads(config) == {
        "method": "draft_model", "num_speculative_tokens": 5,
        "model": "Qwen/Qwen2.5-0.5B-Instruct"}
    # SGLang takes flags, and the draft model as one of them.
    assert profile.groups[3].cases()[0].args()[-10:] == (
        "--speculative-algorithm", "STANDALONE", "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        "--speculative-draft-model-path", "Qwen/Qwen2.5-0.5B-Instruct")
    # An EAGLE3 head is a second model too, the one trained for its target.
    assert profile.groups[4].cases()[0].args()[-12:] == (
        "--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        "--json-model-override-args", '{"tie_word_embeddings": false}',
        "--speculative-draft-model-path", "AngelSlim/Qwen3-1.7B_eagle3")
    # vLLM finds a model's own MTP head in the target, and SGLang is pointed
    # at the target once more.
    vllm_mtp, sglang_mtp = (g.cases()[0] for g in profile.groups[5:7])
    assert json.loads(vllm_mtp.args()[-1]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert sglang_mtp.args()[-10:] == (
        "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
        "--speculative-draft-model-path", "Qwen/Qwen3.5-4B")
    # The EAGLE3 head once more, drafting a tree and not a chain.
    assert profile.groups[7].cases()[0].args()[-12:-4] == (
        "--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "5",
        "--speculative-eagle-topk", "4", "--speculative-num-draft-tokens", "8")
    # A case without speculative decoding is started as before.
    for engine in ("vllm", "sglang"):
        assert Case(engine, "qwen15b", "c1").args() == MODELS["qwen15b"].args[engine]


def test_sglang_spec_decode_counters(monkeypatch):
    # SGLang reports speculative decoding with each response; the totals are the client's.
    replies = [
        {"output_ids": [1], "text": "a", "meta_info": {
            "prompt_tokens": 5, "cached_tokens": 0, "spec_verify_ct": 4,
            "spec_num_proposed_drafts": 12, "spec_num_correct_drafts": 7}},
        {"output_ids": [2], "text": "b", "meta_info": {
            "prompt_tokens": 5, "cached_tokens": 5, "spec_verify_ct": 2,
            "spec_num_proposed_drafts": 6, "spec_num_correct_drafts": 0}},
    ]
    monkeypatch.setattr(cl, "_post", lambda url, body, timeout: (200, replies.pop(0), 0.1))
    client = cl.SGLangClient("127.0.0.1", 1)
    assert client.spec_decode_counters() == {}
    assert [client.generate("p", 8).token_ids for _ in range(2)] == [[1], [2]]
    assert client.spec_decode_counters() == {"drafts": 6, "draft_tokens": 18, "accepted_tokens": 7}


def test_limit_tests_with_speculative_decoding():
    assert [t.name for t in PROFILES["spec_decode"].limit] == [
        "limit-vllm-qwen15b-ngram", "limit-sglang-qwen15b-ngram"]
    # A limit test without it is named as before.
    assert [t.name for t in PROFILES["basic"].limit] == [
        "limit-vllm-qwen05b", "limit-sglang-qwen05b"]


def test_a_streamed_request_is_cancelled_by_dropping_its_connection():
    import http.server
    import threading

    dropped = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for _ in range(body["max_tokens"]):
                    self.wfile.write(b'data: {"text": "x"}\n\n')
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                dropped.set()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = cl.VLLMClient("127.0.0.1", server.server_address[1])
    cancel = threading.Event()
    try:
        # Never told to cancel, the request runs to its end.
        assert client.cancel_while_decoding("p", 3, lambda: None, cancel) == "finished"
        assert not dropped.is_set()
        # Cancelled at the output after its first: the server finds the connection gone.
        assert client.cancel_while_decoding("p", 10_000, cancel.set, cancel) == "cancelled"
        assert dropped.wait(10)
    finally:
        server.shutdown()
        server.server_close()


def test_elastic_pair_with_a_tp_server():
    from e2e.matrix import ElasticPair

    pair = ElasticPair("sglang", "qwen35_4b", "vllm", "qwen35_4b", tp_a=2, gpu_b=1)
    assert pair.name == "elastic-sglang-qwen35_4b-tp2+vllm-qwen35_4b-gpu1"
    # Weekly's one elastic case: a starved TP rank, and two engines on a GPU.
    assert PROFILES["weekly"].elastic == (pair,)
    assert PROFILES["weekly"].engines == ("vllm", "sglang")
    assert (ElasticPair("vllm", "qwen05b", "sglang", "qwen35_4b").name
            == "elastic-vllm-qwen05b+sglang-qwen35_4b")
    case = Case(pair.engine_a, pair.model_a, "c1", tag="elastic", tp=pair.tp_a)
    assert case.name == "elastic-sglang-qwen35_4b-kv_c1-tp2"
    assert case.args()[-2:] == ("--tp-size", "2")


def test_host_gpu_is_the_runs_gpu_at_the_container_index(tmp_path, monkeypatch):
    from e2e.run import LocalHost

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert LocalHost(ENGINES["sglang"], "x", "all", tmp_path).host_gpu(1) == "1"
    assert LocalHost(ENGINES["sglang"], "x", "1,0", tmp_path).host_gpu(1) == "0"
    # With --gpus all, a local run's GPUs are the inherited ones, if any.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert LocalHost(ENGINES["sglang"], "x", "all", tmp_path).host_gpu(1) == "3"


def test_servers_are_pinned_to_the_selected_gpus(tmp_path, monkeypatch):
    from e2e.run import Container, LocalHost, launch

    def capture_launch(local):
        captured: dict[str, str] = {}
        local.start_server = lambda case_dir, env, argv: captured.update(env) or "1"  # type: ignore[method-assign]
        launch(local, Case("vllm", "qwen35_4b", "c1", tag="elastic"), "1", 1,
               extra_env=local.gpu_env(1))
        return captured

    # A local run with --gpus 2,3: B goes to host GPU 3, A's ranks to 2 and 3,
    # whatever CUDA_VISIBLE_DEVICES the run inherited.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    local = LocalHost(ENGINES["vllm"], "x", "2,3", tmp_path)
    assert capture_launch(local)["CUDA_VISIBLE_DEVICES"] == local.host_gpu(1) == "3"
    assert local.gpu_env() == {"CUDA_VISIBLE_DEVICES": "2,3"}
    # --gpus all without CUDA_VISIBLE_DEVICES: the host's GPUs, unpinned for A.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert LocalHost(ENGINES["vllm"], "x", "all", tmp_path).gpu_env() == {}
    assert LocalHost(ENGINES["vllm"], "x", "all", tmp_path).gpu_env(1) == {
        "CUDA_VISIBLE_DEVICES": "1"}
    # --local --gpus all (the default) with inherited CUDA_VISIBLE_DEVICES=2,3
    # resolves to the inherited GPUs: B shares host GPU 3 with A's second rank,
    # and the sampler (host_gpu) and the ballast (gpu_env) target it too.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    local = LocalHost(ENGINES["vllm"], "x", "all", tmp_path)
    assert capture_launch(local)["CUDA_VISIBLE_DEVICES"] == local.host_gpu(1) == "3"
    assert local.gpu_env() == {"CUDA_VISIBLE_DEVICES": "2,3"}
    assert local.gpu == "2"
    # A container sees the run's GPUs as 0, 1, ...
    docker = Container.__new__(Container)
    docker.gpus = "2,3"
    assert docker.gpu_env(1) == {"CUDA_VISIBLE_DEVICES": "1"}
    assert docker.gpu_env() == {}


TP_MISS_LOG = """\
[kvcached][WARNING][2026-10-14 10:00:00][patches.py:2680] kvcached could not back a prefill \
batch of 2 requests; returned them to the waiting queue and capped the next batch at 1 \
requests (1 misses so far): ElasticTokenToKVPoolAllocator cannot back 3521 tokens; available=1100
[kvcached][WARNING][2026-10-14 10:00:00][patches.py:2680] kvcached could not back a prefill \
batch of 2 requests; returned them to the waiting queue and capped the next batch at 1 \
requests (1 misses so far): a peer rank sharing this waiting queue could not back the batch
[2026-10-14 10:00:12 TP1] KV cache pool is full. Retract requests. #retracted_reqs: 1, \
#new_tokens_gained: 559, #mamba_num_gained: 3, #new_token_ratio: 0.1883 -> 0.5175
[2026-10-14 10:00:12 TP0] KV cache pool is full. Retract requests. #retracted_reqs: 1, \
#new_tokens_gained: 559, #mamba_num_gained: 3, #new_token_ratio: 0.1883 -> 0.5175
[kvcached][WARNING][2026-10-14 10:00:15][patches.py:2680] kvcached could not back a prefill \
batch of 1 requests; returned them to the waiting queue and capped the next batch at 1 \
requests (4 misses so far): a peer rank sharing this waiting queue could not back the batch
"""


def _failed_tp_miss_checks(text, tp=2):
    from e2e.elastic import tp_miss_checks

    return {c.name for c in tp_miss_checks(text, tp) if not c.ok}


def test_tp_miss_checks_read_both_ranks():
    failed = _failed_tp_miss_checks
    assert failed(TP_MISS_LOG) == set()
    lines = TP_MISS_LOG.splitlines(keepends=True)
    # Only one rank logged the first miss, and only one rank retracted.
    assert failed(lines[0] + lines[2]) == {"a_miss_agreed", "a_miss_on_one_rank"}
    # Both ranks logged their first miss, but not for the same batch.
    assert failed(lines[0] + lines[1].replace("batch of 2", "batch of 1")) == {"a_miss_agreed"}
    # One rank retracted once more than the other.
    assert failed(TP_MISS_LOG + lines[2]) == {"a_miss_agreed"}
    # Both ranks missed on their own: no rank followed a peer's verdict.
    assert failed(lines[0] * 2) == {"a_miss_on_one_rank"}
    # Nothing ran short.
    assert failed("[2026-10-14 10:00:00 TP0] Prefill batch, #new-seq: 1\n") == {"a_pool_short"}


def test_tp_miss_checks_take_the_lowest_lifetime_count_as_the_first_miss():
    failed = _failed_tp_miss_checks
    # The ranks missed three times before this part of the log; their fourth
    # miss is the first one here, and they agree on it.
    later = TP_MISS_LOG.replace("(1 misses so far)", "(3 misses so far)")
    assert failed(later) == set()
    # One rank's count is ahead of the other's: they did not agree on every
    # miss before, and the lines with the lowest count are one rank's.
    lines = later.splitlines(keepends=True)
    assert failed(lines[0] + lines[1].replace("(3 misses", "(5 misses")) == {"a_miss_agreed"}


def test_tp_miss_checks_read_only_the_contention_phase(tmp_path):
    from e2e.elastic import phase_log

    lines = TP_MISS_LOG.splitlines(keepends=True)
    # Calibration and A's solo load retracted once on each rank; nothing ran
    # short once B's load landed.
    log = tmp_path / "serve.log"
    log.write_text(lines[2] + lines[3])
    contention_start = log.stat().st_size
    log.write_text(lines[2] + lines[3] + "[2026-10-14 10:05:00 TP0] Decode batch, #running-req: 2\n")
    assert _failed_tp_miss_checks(log.read_text()) == set()  # the whole log passes
    assert _failed_tp_miss_checks(phase_log(log, contention_start)) == {"a_pool_short"}
    # The same misses after the boundary count.
    log.write_text(lines[2] + lines[3] + TP_MISS_LOG)
    assert _failed_tp_miss_checks(phase_log(log, contention_start)) == set()


def test_ipc_name_is_shm_safe():
    assert ipc_name("vllm-qwen05b-kv_c1", "1007") == "e2e_1007_vllm_qwen05b_kv_c1"


def test_qwen35_tp2_apc_uses_distinct_excerpts_from_the_shared_document():
    original = cl.apc_prompts()
    prefix = cl.long_document(1300, 4242) + "\n\n"
    prompts = apc_prompts_for(Case("vllm", "qwen35_9b", None, tp=2))
    assert len(prompts) == len(set(prompts)) == 4
    for prompt in prompts:
        assert prompt.startswith(prefix)
        cue = prompt.splitlines()[-1]
        assert len(cue.split()) == 8
        assert prefix.count(cue) == 1
        assert len(prefix.split(cue)[1].split()) >= 32
    for layout in ("c1", "c0"):
        assert apc_prompts_for(Case("vllm", "qwen35_9b", layout, tp=2)) == prompts
    assert apc_prompts_for(Case("sglang", "qwen35_9b", None, tp=2)) == original
    assert apc_prompts_for(Case("vllm", "qwen35_9b", None)) == original
    assert apc_prompts_for(Case("vllm", "qwen05b", None, tp=2)) == original


def test_first_divergence():
    assert cl.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert cl.first_divergence([1, 2, 3], [1, 5, 3]) == {"index": 1, "a": 2, "b": 5}
    assert cl.first_divergence([1, 2], [1, 2, 3]) == {"index": 2, "len_a": 2, "len_b": 3}


def _case(name, tokens, cached):
    res = CaseResult(name)
    for phase in ("gen_seq", "apc_0", "apc_1", "apc_2"):
        res.phases[phase] = cl.Phase(phase, 1, [
            cl.Result(200, list(tokens), "", 10, cached, 0.1)])
    return res


def test_compare_with_native():
    kv = _case("kv", [1, 2, 3], 1024)
    assert all(c.ok for c in compare_with_native(kv, _case("native", [1, 2, 3], 1024)))

    failed = {c.name for c in compare_with_native(kv, _case("native", [1, 9, 3], 1280))
              if not c.ok}
    assert failed == {"gen_seq_tokens_equal", "apc_0_tokens_equal",
                      "apc_1_tokens_equal", "apc_2_tokens_equal", "apc_0_cached_tokens_equal",
                      "apc_1_cached_tokens_equal", "apc_2_cached_tokens_equal"}


def test_speculative_decoding_checks():
    from e2e.run import check_spec_decode

    counters = cl.vllm_spec_decode_counters(
        'vllm:spec_decode_num_drafts_total{engine="0"} 564.0\n'
        'vllm:spec_decode_num_draft_tokens_total{engine="0"} 2820.0\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 982.0\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 112.0\n')
    assert counters == {"drafts": 564, "draft_tokens": 2820, "accepted_tokens": 982}

    def case(accepted):
        res = _case("case", [1, 2, 3], 1024)
        check_spec_decode(res, {**counters, "accepted_tokens": accepted})
        return res

    def failed(kv, native):
        return [c.name for c in compare_with_native(kv, native) if not c.ok]

    # A server whose drafts were all rejected did not speculate, whatever its tokens are.
    assert case(982).ok and not case(0).ok
    # The tokens are the target model's whatever was drafted, so only the
    # acceptance shows drafts that got worse. Native must have accepted some.
    assert failed(case(977), case(982)) == []
    assert failed(case(400), case(982)) == ["spec_decode_acceptance"]
    assert failed(case(977), case(0)) == ["spec_decode_acceptance"]

    # A draft model zeroed from the prefix cache reset on, against a healthy
    # run: it passes over the whole run and fails once the run is split there.
    def run(accepted, drafted, before=None):
        res = case(accepted)
        res.log["spec_decode_counters"]["draft_tokens"] = drafted
        if before:
            res.log["spec_decode_before_reset"] = dict(
                zip(("accepted_tokens", "draft_tokens"), before))
        return res

    assert failed(run(791, 3675), run(965, 2840)) == []
    assert failed(run(791, 3675, (747, 2075)), run(965, 2840, (734, 2090))) == [
        "spec_decode_acceptance_after_reset"]


def test_tokens_differing_in_fewer_than_half_of_the_prompts_pass():
    def case(name, differing):
        res = CaseResult(name)
        res.phases["gen_seq"] = cl.Phase("gen_seq", 1, [
            cl.Result(200, [1, 9] if i < differing else [1, 2], "", 10, 0, 0.1)
            for i in range(9)])
        return res

    native = case("native", 0)
    check = compare_with_native(case("kv", 4), native)[0]
    assert check.ok and check.detail.startswith("4 of 9 prompts differ: prompt 0:")
    assert not compare_with_native(case("kv", 5), native)[0].ok


def test_read_segments_reads_only_the_servers_segments(tmp_path):
    from e2e.elastic import SEGMENT, read_segments

    (tmp_path / "e2e_a").write_bytes(SEGMENT.pack(100, 7, 0) + b"KVCOFD01")  # since #546
    (tmp_path / "e2e_a_g1000").write_bytes(SEGMENT.pack(100, 2, 0))
    (tmp_path / "e2e_ab").write_bytes(SEGMENT.pack(100, 5, 0))  # another server
    (tmp_path / "e2e_b").write_bytes(SEGMENT.pack(0, 3, 0))  # no limit
    assert read_segments(["e2e_a", "e2e_b"], str(tmp_path)) == {"e2e_a": 7, "e2e_a_g1000": 2}


def test_sglang_flush_retries_while_finished_requests_are_pending(monkeypatch):
    statuses = [400, 400, 200]
    monkeypatch.setattr(cl, "_post", lambda *args: (statuses.pop(0), {}, 0.0))
    monkeypatch.setattr(cl.time, "sleep", lambda seconds: None)
    assert cl.SGLangClient("127.0.0.1", 1).reset_prefix_cache()
    assert statuses == []
    monkeypatch.setattr(cl, "_post", lambda *args: (500, {}, 0.0))
    assert not cl.SGLangClient("127.0.0.1", 1).reset_prefix_cache()


def test_servers_start_offline():
    from e2e.run import server_env

    for engine in ENGINES:
        for layout in ("c1", None):
            assert server_env(Case(engine, "qwen05b", layout), "e2e_x")["HF_HUB_OFFLINE"] == "1"


def test_fetch_models_falls_back_to_the_cache(monkeypatch, capsys):

    from e2e.run import FETCH_MODELS

    cached = {"cached/model"}

    def snapshot_download(hf_id, local_files_only=False):
        if hf_id == "online/model":
            return "/hub/online"
        if local_files_only and hf_id in cached:
            return "/hub/cached"
        raise OSError("429 Too Many Requests")

    sleeps: list[float] = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(sys, "argv", ["-c", "online/model", "cached/model", "missing/model"])
    with pytest.raises(SystemExit) as exit_info:
        exec(FETCH_MODELS, {})
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "online/model at /hub/online" in out and "cached/model cached at /hub/cached" in out
    assert out.strip().endswith("not fetched: missing/model")
    assert sleeps == [60, 120, 180]  # only the model that is not cached is retried


def test_priority_pair_in_weekly():
    from e2e.matrix import PriorityPair

    pair = PriorityPair("vllm", "qwen05b", "vllm", "qwen35_4b")
    assert pair.name == "priority-vllm-qwen05b+vllm-qwen35_4b"
    assert (PriorityPair("sglang", "qwen05b", "vllm", "qwen05b", gpu=1).name
            == "priority-sglang-qwen05b+vllm-qwen05b-gpu1")
    # Weekly's priority case: an idle lower priority full of prefix cache
    # gives it back to a higher priority's burst, on one GPU (#585).
    assert PROFILES["weekly"].priority == (pair,)
    assert PROFILES["weekly"].engines == ("vllm", "sglang")
    case = Case(pair.engine_l, pair.model_l, "c1", tag="priority-lo")
    assert case.name == "priority-lo-vllm-qwen05b-kv_c1"


# What `kvctl list --json` prints next to the servers: one entry per
# instance, with the ledger state of each of its GPUs (#605, #608).
LEDGER_JSON = """\
[
 {"ipc": "e2e_1_lo", "limit_bytes": 4096, "used_bytes": 700,
  "gpus": [{"charged_bytes": 600, "watermark_bytes": 256, "shortfall_bytes": 0},
           {"charged_bytes": 100, "watermark_bytes": 64}]},
 {"ipc": "e2e_1_hi", "limit_bytes": 4096, "used_bytes": 50,
  "gpus": [{"charged_bytes": 50, "watermark_bytes": 0, "shortfall_bytes": 320}]},
 {"ipc": "another_server", "limit_bytes": 64, "used_bytes": 1,
  "gpus": [{"charged_bytes": 1, "shortfall_bytes": 999}]}
]
"""


def test_ledger_stats_reads_only_the_cases_instances():
    from e2e.priority import ledger_stats

    ipcs = ("e2e_1_lo", "e2e_1_hi")
    stats = ledger_stats(LEDGER_JSON, ipcs)
    # Fields are summed over the instance's GPUs; a missing watermark or
    # shortfall counts as 0, their checks need a positive sample.
    assert stats["e2e_1_lo"] == {"charged_bytes": 700, "watermark_bytes": 320,
                                 "shortfall_bytes": 0}
    assert stats["e2e_1_hi"] == {"charged_bytes": 50, "watermark_bytes": 0,
                                 "shortfall_bytes": 320}
    assert set(stats) == set(ipcs)
    # A failed kvctl run, an old kvcached or a dead server yield no stats, so
    # the ledger checks fail on missing evidence instead of crashing.
    assert ledger_stats("", ipcs) == {}
    assert ledger_stats("kvctl: boom", ipcs) == {}
    assert ledger_stats("[]", ipcs) == {}
    assert ledger_stats('{"ipc": "e2e_1_lo"}', ipcs) == {}
    assert ledger_stats('[{"ipc": "e2e_1_lo"}]', ipcs) == {
        "e2e_1_lo": {"watermark_bytes": 0, "shortfall_bytes": 0}}


def test_ledger_stats_keeps_missing_charges_distinct_from_zero():
    from e2e.priority import ledger_stats

    ipcs = ("e2e_1_lo", "e2e_1_hi")
    # An empty GPU list and a GPU row without charged_bytes are no
    # observation: the key is left out, never recorded as a 0 that a charge
    # check could read as a real drop from a positive baseline.
    empty = '[{"ipc": "e2e_1_lo", "gpus": []}]'
    assert "charged_bytes" not in ledger_stats(empty, ipcs)["e2e_1_lo"]
    bare = '[{"ipc": "e2e_1_lo", "gpus": [{"watermark_bytes": 256}]}]'
    assert ledger_stats(bare, ipcs)["e2e_1_lo"] == {
        "watermark_bytes": 256, "shortfall_bytes": 0}
    # Partial evidence is no evidence: a row with a charge next to one
    # without must not sum into an understated "explicit" charge.
    split = ('[{"ipc": "e2e_1_lo", "gpus": [{"charged_bytes": 600}, '
             '{"watermark_bytes": 64}]}]')
    assert "charged_bytes" not in ledger_stats(split, ipcs)["e2e_1_lo"]
    # A measured zero is a real observation and stays one.
    zero = '[{"ipc": "e2e_1_lo", "gpus": [{"charged_bytes": 0}]}]'
    assert ledger_stats(zero, ipcs)["e2e_1_lo"]["charged_bytes"] == 0


def test_set_priority_requires_an_accepted_publish():
    import subprocess

    from e2e.priority import set_priority

    def ct(code, out=b"", err=b""):
        return types.SimpleNamespace(
            exec=lambda cmd, timeout=None: subprocess.CompletedProcess(cmd, code, out, err))

    # kvctl prints the publish result and exits 0 even when it was rejected.
    accepted = b'{"accepted": true, "priority": 1, "status": "accepted"}\n'
    assert set_priority(ct(0, accepted), "e2e_1_hi", 1) == ""
    rejected = b'{"accepted": false, "status": "rejected"}'
    assert "rejected" in set_priority(ct(0, rejected), "e2e_1_hi", 1)
    assert "incomplete" in set_priority(ct(0, b'{"status": "incomplete"}'), "e2e_1_hi", 1)
    assert set_priority(ct(0, b""), "e2e_1_hi", 1) == "no kvctl output"
    assert set_priority(ct(0, b"Traceback (most recent call last)"), "e2e_1_hi", 1)
    assert "boom" in set_priority(ct(1, b"", b"boom"), "e2e_1_hi", 1)
    assert set_priority(ct(1), "e2e_1_hi", 1) == "kvctl failed"


def _failed_priority_checks(mem, shortfall_h, watermark_l, base, pairs):
    from e2e.priority import priority_checks

    mib = 1 << 20
    return {c.name for c in priority_checks(
        {k: v * mib for k, v in mem.items()}, shortfall_h * mib, watermark_l * mib,
        {k: None if v is None else v * mib for k, v in base.items()},
        [(lo * mib, hi * mib) for lo, hi in pairs]) if not c.ok}


def test_priority_checks_need_the_ledger_and_the_release():
    failed = _failed_priority_checks
    # L grew 6000 MiB of cache and held it to the burst, H posted a shortfall,
    # L kept 300 MiB, and H grew past the 2500 MiB that were free.
    mem = {"l_idle": 100, "l_growth": 6000, "l_at_burst": 6100, "l_after": 400,
           "h_growth": 5000, "free_at_burst": 2500}
    # The burst samples show the handoff in the ledger too: one complete
    # sample has L's charge down from 6200 to 500 and H's grown from 100
    # past the 2500 free, to 5100.
    base = {"l": 6200, "h": 100}
    pairs = [(6200, 150), (500, 5100)]
    assert failed(mem, 800, 320, base, pairs) == set()
    # The ledger evidence is required on both sides: H must have posted a
    # shortfall and L must have seen a watermark.
    assert failed(mem, 0, 320, base, pairs) == {"h_shortfall_posted"}
    assert failed(mem, 800, 0, base, pairs) == {"l_watermark_raised"}
    # L kept its cache: more than half of what it grew is still charged.
    assert failed(dict(mem, l_after=3200), 800, 320, base, pairs) == {
        "l_released_for_h"}
    # H grew into memory that was free anyway, not into what L gave back.
    assert failed(dict(mem, h_growth=2400), 800, 320, base, pairs) == {
        "h_reused_l_memory"}
    # L reached the burst with less than half of what it grew, e.g. with its
    # retention cap still on: the case must fail its pressure precondition.
    assert failed(dict(mem, l_at_burst=2900, l_after=200), 800, 320,
                  base, pairs) == {"l_held_at_burst"}


def test_priority_checks_need_the_charges_to_move():
    failed = _failed_priority_checks
    mem = {"l_idle": 100, "l_growth": 6000, "l_at_burst": 6100, "l_after": 400,
           "h_growth": 5000, "free_at_burst": 2500}
    base = {"l": 6200, "h": 100}
    # Usage counts in-use pages, so H's usage can rise on its own
    # preallocated pages: unchanged charges must fail the handoff even
    # though h_growth clears the free_at_burst bar.
    assert failed(mem, 800, 320, base, [(6200, 100)]) == {"charges_handed_off"}
    # H's charge must grow past its baseline by more than the free bytes in
    # the same sample; 2600 - 100 = 2500 is not beyond them.
    assert failed(mem, 800, 320, base, [(500, 2600)]) == {"charges_handed_off"}
    assert failed(mem, 800, 320, base, [(500, 5100)]) == set()
    # Missing evidence fails: a baseline without an explicit charge must not
    # pass as a fallen or grown one.
    assert failed(mem, 800, 320, {"l": None, "h": 100}, [(500, 5100)]) == {
        "charges_handed_off"}
    assert failed(mem, 800, 320, {"l": None, "h": None}, [(500, 5100)]) == {
        "charges_handed_off"}


def test_priority_checks_need_a_complete_burst_sample():
    failed = _failed_priority_checks
    # The review's split-rows counterexample: against a 600/50 MiB baseline
    # and 300 MiB initially free, one sample carried only L at 200 MiB and
    # another only H at 950 MiB. Independent extrema passed both old charge
    # checks on that split; the handoff may only read samples that carry
    # both charges, and the split rows leave none.
    mem = {"l_idle": 100, "l_growth": 6000, "l_at_burst": 6100, "l_after": 400,
           "h_growth": 5000, "free_at_burst": 300}
    base = {"l": 600, "h": 50}
    assert failed(mem, 800, 320, base, []) == {"charges_handed_off"}
    # The same numbers in one complete sample are a real handoff.
    assert failed(mem, 800, 320, base, [(200, 950)]) == set()


def test_ledger_baseline_and_pairs_need_explicit_charges():
    from e2e.priority import Ledger

    # No thread, no kvctl: the accessors read recorded samples only. The
    # stream is the review's split-rows counterexample, L at 200 MiB in one
    # sample and H at 950 MiB in another.
    ledger = Ledger.__new__(Ledger)
    ledger.ipcs = ("e2e_1_lo", "e2e_1_hi")
    ledger.baseline = {"e2e_1_lo": {"charged_bytes": 600},
                       "e2e_1_hi": {"watermark_bytes": 0}}
    ledger.samples = [
        (1.0, {"e2e_1_lo": {"charged_bytes": 600},
               "e2e_1_hi": {"charged_bytes": 50}}),
        (2.0, {"e2e_1_lo": {"charged_bytes": 200}}),
        (3.0, {"e2e_1_hi": {"charged_bytes": 950}}),
        (4.0, {"e2e_1_lo": {"watermark_bytes": 64},
               "e2e_1_hi": {"charged_bytes": 970}}),
    ]
    # The baseline needs the instance and an explicit charge: H's baseline
    # entry carries no charged_bytes, so there is no observation.
    assert ledger.base("e2e_1_lo", "charged_bytes") == 600
    assert ledger.base("e2e_1_hi", "charged_bytes") is None
    # Only samples that carry both charges pair up: the split rows at 2.0
    # and 3.0 and the chargeless L row at 4.0 are not handoff evidence.
    assert ledger.pairs("e2e_1_lo", "e2e_1_hi", "charged_bytes") == [(600, 50)]
    assert ledger.pairs("e2e_1_lo", "e2e_1_hi", "charged_bytes", since=2.0) == []
    # peak() serves the watermark and shortfall checks, which need a positive
    # sample, so a missing field may still read as 0 there.
    assert ledger.peak("e2e_1_hi", "charged_bytes") == 970
    assert ledger.peak("e2e_1_lo", "watermark_bytes") == 64


def test_ledger_sampler_output_parses(tmp_path):
    from e2e.priority import LEDGER_SAMPLER, read_samples

    # A stand-in kvctl that prints what `kvctl list --json` prints. The
    # sampler runs from tmp_path, as the real one runs from /tmp, so it
    # imports the stand-in, not the checkout's kvcached.
    cli = tmp_path / "kvcached" / "cli"
    cli.mkdir(parents=True)
    (tmp_path / "kvcached" / "__init__.py").write_text("")
    (cli / "__init__.py").write_text("")
    (cli / "kvctl.py").write_text(
        "import json\n"
        "def cmd_list(ipcs, json_out=False):\n"
        "    print(json.dumps([{'ipc': i, 'gpus': [{'charged_bytes': 7,\n"
        "                       'shortfall_bytes': 3}]} for i in ipcs]))\n")
    ipcs = ("e2e_1_lo", "e2e_1_hi")
    proc = subprocess.run(
        [sys.executable, "-c", LEDGER_SAMPLER, "0.01", "0.3", *ipcs],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    samples = read_samples(proc.stdout, ipcs)
    # It samples repeatedly until its deadline, then exits by itself.
    assert len(samples) >= 3
    assert [t for t, _ in samples] == sorted(t for t, _ in samples)
    assert all(s == {i: {"watermark_bytes": 0, "shortfall_bytes": 3,
                         "charged_bytes": 7} for i in ipcs} for _, s in samples)


def test_ledger_keeps_a_one_sample_demand():
    from e2e.priority import Ledger, read_samples

    ipcs = ("e2e_1_lo", "e2e_1_hi")

    def line(t, demand):
        out = json.dumps([
            {"ipc": "e2e_1_lo", "gpus": [{"charged_bytes": 9, "watermark_bytes": demand}]},
            {"ipc": "e2e_1_hi", "gpus": [{"charged_bytes": 1, "shortfall_bytes": demand}]}])
        return json.dumps([t, out])

    # H's demand can show in one 50 ms sample among zeros; run 50398266954
    # sampled every 2 s and saw none. A traceback and a line cut off when the
    # sampler stopped are skipped.
    text = "\n".join([line(1.00, 0), line(1.05, 96 << 20), line(1.10, 0),
                      "Traceback (most recent call last):", '[1.15, "[{\\"ipc'])
    samples = read_samples(text, ipcs)
    assert [t for t, _ in samples] == [1.00, 1.05, 1.10]
    ledger = Ledger.__new__(Ledger)
    ledger.ipcs, ledger.samples = ipcs, samples
    assert ledger.peak("e2e_1_hi", "shortfall_bytes", since=1.0) == 96 << 20
    assert ledger.peak("e2e_1_lo", "watermark_bytes", since=1.0) == 96 << 20


class _RetentionContainer:
    """Answers the HICACHE_RANGE probe and the retention test."""

    def __init__(self, probe, test=(0, b"")):
        self.probe, self.test, self.ran = probe, test, []

    def exec(self, script, timeout=None, input_bytes=None):
        kind = "probe" if "HICACHE_RANGE" in script else "test"
        self.ran.append(kind)
        code, out, err = (*self.probe, b"")[:3] if kind == "probe" else (*self.test, b"")
        return subprocess.CompletedProcess([], code, out, err)


def _retention_check(tmp_path, ct):
    from e2e.run import check_unified_retention

    setup = CaseResult("sglang-setup")
    setup.add("install_kvcached", True)
    check_unified_retention(ct, setup, tmp_path, "pytest retention")
    log = tmp_path / "sglang-unified-retention.log"
    return setup, log.read_text() if log.exists() else None


def _retention_probe(version):
    from kvcached.integration.sglang.hicache import HICACHE_RANGE
    from kvcached.integration.version_utils import VersionRange

    return json.dumps([VersionRange(HICACHE_RANGE).contains(version), version, HICACHE_RANGE]).encode()


def test_retention_check_is_left_out_outside_hicache_range(tmp_path):
    from kvcached.integration.sglang.hicache import HICACHE_RANGE

    # SGLang 0.5.17: kvcached registers no HiCache patch, so there is nothing
    # to test. The setup passes with the install alone and the log says why.
    ct = _RetentionContainer((0, _retention_probe("0.5.17")))
    setup, log = _retention_check(tmp_path, ct)
    assert [c.name for c in setup.checks] == ["install_kvcached"] and setup.ok
    assert log == f"Not run: SGLang 0.5.17 is outside HICACHE_RANGE {HICACHE_RANGE}\n"
    assert ct.ran == ["probe"]


@pytest.mark.parametrize("test, ok", [
    ((0, b"PASSED tests/test_x.py::test_y\n1 passed\n"), True),
    # A skipped or failed test is not a pass.
    ((0, b"SKIPPED [1] tests/test_x.py:1: no commit_backup\n1 skipped\n"), False),
    ((1, b"FAILED tests/test_x.py::test_y\n"), False),
])
def test_retention_check_runs_inside_hicache_range(tmp_path, test, ok):
    ct = _RetentionContainer((0, b"warning\n" + _retention_probe("1.0.0")), test)
    setup, log = _retention_check(tmp_path, ct)
    check = setup.checks[-1]
    assert (check.name, check.ok) == ("unified_hicache_retention", ok)
    assert check.detail == "sglang-unified-retention.log"
    assert log == test[1].decode()
    assert ct.ran == ["probe", "test"]


@pytest.mark.parametrize("probe", [
    (1, b"", b"Traceback (most recent call last):\nModuleNotFoundError: No module named 'kvcached'\n"),
    (0, b"not json\n"),
    (0, b""),
    (0, b"1\n"),
    (0, b'["true", "0.5.20", ">=0.5.18"]\n'),
])
def test_retention_check_fails_when_the_range_cannot_be_read(tmp_path, probe):
    # Unknown is never a skip: a broken probe must not hide the check.
    ct = _RetentionContainer(probe)
    setup, log = _retention_check(tmp_path, ct)
    check = setup.checks[-1]
    assert (check.name, check.ok) == ("unified_hicache_retention", False)
    assert check.detail.startswith("could not read SGLang's version or kvcached's HICACHE_RANGE")
    assert check.detail.endswith("No module named 'kvcached'") == (probe[0] == 1)
    assert log is None and ct.ran == ["probe"] and not setup.ok


def test_retention_check_fails_when_the_probe_times_out(tmp_path):
    class Hung(_RetentionContainer):
        def exec(self, script, timeout=None, input_bytes=None):
            raise subprocess.TimeoutExpired(script, timeout)

    setup, log = _retention_check(tmp_path, Hung(None))
    assert not setup.checks[-1].ok and "timed out" in setup.checks[-1].detail
    assert log is None
