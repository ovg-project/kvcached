# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Engines, models and the case lists each CI profile runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class EngineSpec:
    name: str
    image: str
    # Log line listing the patches kvcached applied.
    patched_re: str
    # Patches that must be in that list for the integration to count as active.
    required_patches: tuple[str, ...]
    # Log line in which the engine reports the KV capacity it sized; with
    # kvcached it shows that kvcached sized the KV cache.
    capacity_re: str
    # Token capacity the server reports, kept in the results for reference.
    tokens_re: str
    env: tuple[tuple[str, str], ...] = ()


# The servers never ask the Hub, which rate-limits anonymous requests: the run
# fetches the weights once before any server starts (run.py fetch_models).
OFFLINE = (("HF_HUB_OFFLINE", "1"),)

ENGINES = {
    "vllm": EngineSpec(
        name="vllm",
        image="vllm/vllm-openai:v0.35.0",
        patched_re=r"Successfully patched vllm: (.*)",
        required_patches=("elastic_block_pool", "model_runner_v2", "kv_layout_v2"),
        capacity_re=r"Using kvcached process-local KV capacity: .*available=(\d+) bytes",
        tokens_re=r"GPU KV cache size: ([\d,]+) tokens",
        # MRV2 explicitly, so an unsupported model fails instead of silently
        # falling back to the V1 runner. DEV_MODE enables /reset_prefix_cache.
        env=(*OFFLINE, ("VLLM_USE_V2_MODEL_RUNNER", "1"), ("VLLM_SERVER_DEV_MODE", "1")),
    ),
    "sglang": EngineSpec(
        name="sglang",
        image="lmsysorg/sglang:v1.0.0",
        patched_re=r"Successfully patched sglang: (.*)",
        required_patches=("elastic_allocator", "elastic_memory_pool"),
        capacity_re=r"max_total_num_tokens=(\d+)",
        tokens_re=r"max_total_num_tokens=(\d+)",
        env=OFFLINE,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    # Per-engine server arguments (memory fraction, context length, batch size).
    args: dict[str, tuple[str, ...]]
    # Extra patches required on top of the engine's list, per engine.
    extra_patches: dict[str, tuple[str, ...]] = field(default_factory=dict)


MODELS = {
    "qwen05b": ModelSpec(
        "qwen05b", "Qwen/Qwen2.5-0.5B-Instruct",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "32",
                     "--gpu-memory-utilization", "0.8"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "32", "--mem-fraction-static", "0.8"),
        },
    ),
    # The target of the speculative decoding cases; qwen05b drafts for it.
    "qwen15b": ModelSpec(
        "qwen15b", "Qwen/Qwen2.5-1.5B-Instruct",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "32",
                     "--gpu-memory-utilization", "0.8"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "32", "--mem-fraction-static", "0.8"),
        },
    ),
    # The target of the EAGLE3 cases, and the draft head trained for it, which
    # is only ever loaded beside its target.
    "qwen3_17b": ModelSpec(
        "qwen3_17b", "Qwen/Qwen3-1.7B",
        args={
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "32", "--mem-fraction-static", "0.8"),
        },
    ),
    "qwen3_17b_eagle3": ModelSpec("qwen3_17b_eagle3", "AngelSlim/Qwen3-1.7B_eagle3", args={}),
    "qwen35_4b": ModelSpec(
        "qwen35_4b", "Qwen/Qwen3.5-4B",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.9"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "16", "--mem-fraction-static", "0.85"),
        },
        extra_patches={"vllm": ("hybrid_block_size_align",),
                       "sglang": ("elastic_mamba_pool",)},
    ),
    # vLLM 0.35.0's video encoder profiling fills a 24 GB L4 with 22 MiB allocator
    # segments it cannot reuse; every e2e prompt is text, so the profile is skipped.
    "gemma4e2b": ModelSpec(
        "gemma4e2b", "google/gemma-4-E2B-it",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.9", "--skip-mm-profiling"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "16", "--mem-fraction-static", "0.85"),
        },
    ),
    # Weekly, with TP=2 across two L4s.
    "qwen35_9b": ModelSpec(
        "qwen35_9b", "Qwen/Qwen3.5-9B",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.9"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "16", "--mem-fraction-static", "0.85"),
        },
        extra_patches={"vllm": ("hybrid_block_size_align",),
                       "sglang": ("elastic_mamba_pool",)},
    ),
    "dsv2lite": ModelSpec(
        "dsv2lite", "deepseek-ai/DeepSeek-V2-Lite-Chat",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.9", "--trust-remote-code"),
            "sglang": ("--dtype", "bfloat16", "--context-length", "8192",
                       "--max-running-requests", "16", "--mem-fraction-static", "0.85",
                       "--trust-remote-code"),
        },
        extra_patches={"sglang": ("elastic_mla_memory_pool",)},
    ),
    # SGLang cannot serve the unified Gemma 4 12B natively.
    "gemma4_12b": ModelSpec(
        "gemma4_12b", "google/gemma-4-12B-it",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.9"),
        },
    ),
    # Hopper only: too large for the L4 runs.
    "qwen38_27b": ModelSpec(
        "qwen38_27b", "Qwen/Qwen3.8-27B",
        args={
            "vllm": ("--dtype", "bfloat16", "--max-model-len", "8192", "--max-num-seqs", "16",
                     "--gpu-memory-utilization", "0.92"),
        },
        extra_patches={"vllm": ("hybrid_block_size_align",)},
    ),
}


TP_FLAG = {"vllm": "--tensor-parallel-size", "sglang": "--tp-size"}
BATCH_FLAG = {"vllm": "--max-num-seqs", "sglang": "--max-running-requests"}
ELASTIC_BATCH = 128
FP8_KV = {"vllm": ("--kv-cache-dtype", "fp8"), "sglang": ("--kv-cache-dtype", "fp8_e4m3")}
# Speculative decoding (#773), each way of drafting as each engine takes it.
# "ngram" copies its drafts from earlier text; "draft" runs a second,
# smaller model; "eagle3" runs a one-layer head that reads the target's hidden
# states; "mtp" runs the multi-token prediction head the model's own
# checkpoint ships. DRAFT_MODEL names the second model. vLLM takes one
# --speculative-config; SGLang takes flags, here with its own defaults spelled
# out, so that setup.json records what ran.
SPEC_DECODE: dict[str, dict[str, Any]] = {
    "ngram": {"method": "ngram", "num_speculative_tokens": 5,
              "prompt_lookup_max": 5, "prompt_lookup_min": 2},
    "draft": {"method": "draft_model", "num_speculative_tokens": 5},
    "mtp": {"method": "mtp", "num_speculative_tokens": 3},
}
SGLANG_SPEC_DECODE = {
    "ngram": ("--speculative-algorithm", "NGRAM", "--speculative-num-steps", "1",
              "--speculative-eagle-topk", "10", "--speculative-num-draft-tokens", "12"),
    "draft": ("--speculative-algorithm", "STANDALONE", "--speculative-num-steps", "3",
              "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4"),
    # SGLang gives a draft whose config ties its word embeddings the target's
    # embedding as its output layer. This head's config says so, although the
    # head has a 32,000-token output layer of its own, and then none of its
    # drafts is accepted. The override reaches both configs: the target loads
    # the lm_head stored in its checkpoint, which equals its embedding.
    "eagle3": ("--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "3",
               "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
               "--json-model-override-args", '{"tie_word_embeddings": false}'),
    # The same head drafting a tree: 4 candidates a step, 8 of the tree's
    # tokens verified a round. After each round SGLang moves the accepted
    # branch's KV to the front of the request's slots, a copy inside the KV
    # pool that a chain of drafts (top-k 1) never makes.
    "eagle3_tree": ("--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "5",
                    "--speculative-eagle-topk", "4", "--speculative-num-draft-tokens", "8",
                    "--json-model-override-args", '{"tie_word_embeddings": false}'),
    # SGLang's name for a model's own MTP head, which it loads from a draft
    # path: the target's.
    "mtp": ("--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4"),
}
DRAFT_MODEL = {"draft": "qwen05b", "eagle3": "qwen3_17b_eagle3",
               "eagle3_tree": "qwen3_17b_eagle3"}


@dataclass(frozen=True)
class Case:
    engine: str
    model: str
    # "c1"/"c0" for kvcached with the contiguous / non-contiguous KV layout,
    # None for the native engine.
    layout: Optional[str]
    # Distinguishes servers of the same model in other tests (log directory).
    tag: str = ""
    tp: int = 1
    fp8_kv: bool = False
    # A key of SPEC_DECODE: the server drafts tokens that way.
    spec_decode: Optional[str] = None

    @property
    def kvcached(self) -> bool:
        return self.layout is not None

    @property
    def name(self) -> str:
        name = f"{self.engine}-{self.model}-{'kv_' + self.layout if self.layout else 'native'}"
        name += f"-tp{self.tp}" if self.tp > 1 else ""
        name += "-fp8kv" if self.fp8_kv else ""
        name += f"-{self.spec_decode}" if self.spec_decode else ""
        return f"{self.tag}-{name}" if self.tag else name

    @property
    def draft(self) -> Optional[str]:
        """The model that drafts for this one, when a second model does."""
        return DRAFT_MODEL.get(self.spec_decode or "")

    def args(self) -> tuple[str, ...]:
        """Server arguments for the model, the parallelism, the KV dtype and
        speculative decoding."""
        args = MODELS[self.model].args[self.engine]
        if self.tp > 1:
            args += (TP_FLAG[self.engine], str(self.tp))
        if self.fp8_kv:
            args += FP8_KV[self.engine]
        return args + self.spec_decode_args()

    def spec_decode_args(self) -> tuple[str, ...]:
        """The flags that turn speculative decoding on, for a case that uses it."""
        if not self.spec_decode:
            return ()
        draft = MODELS[self.draft].hf_id if self.draft else None
        if self.engine == "sglang":
            args = SGLANG_SPEC_DECODE[self.spec_decode]
            if self.spec_decode == "mtp":
                draft = MODELS[self.model].hf_id
            return args + (("--speculative-draft-model-path", draft) if draft else ())
        config = dict(SPEC_DECODE[self.spec_decode])
        if draft:
            config["model"] = draft
        return ("--speculative-config", json.dumps(config))


@dataclass(frozen=True)
class Group:
    """One model on one engine: kvcached in each layout, and the native engine."""
    engine: str
    model: str
    layouts: tuple[str, ...] = ("c1", "c0")
    tp: int = 1
    fp8_kv: bool = False
    spec_decode: Optional[str] = None

    def cases(self) -> list[Case]:
        """kvcached first: on vLLM the native case takes the attention block
        size kvcached chose for a hybrid model."""
        kv = [Case(self.engine, self.model, layout, tp=self.tp, fp8_kv=self.fp8_kv,
                   spec_decode=self.spec_decode) for layout in self.layouts]
        return kv + [Case(self.engine, self.model, None, tp=self.tp, fp8_kv=self.fp8_kv,
                          spec_decode=self.spec_decode)]

    @property
    def models(self) -> tuple[str, ...]:
        """The models the group's servers load: its own, and the one that drafts for it."""
        draft = DRAFT_MODEL.get(self.spec_decode or "")
        return (self.model, draft) if draft else (self.model,)


@dataclass(frozen=True)
class ElasticPair:
    """Two kvcached servers sharing one GPU. Both run with a batch limit of
    ELASTIC_BATCH, so that their load can fill most of the free GPU memory;
    the extra arguments are appended after it. With tp_a, A spans the run's
    first tp_a GPUs and B is pinned to the run's GPU gpu_b, the one whose
    memory they contend for: a shortfall there reaches one rank of A only.
    """
    engine_a: str
    model_a: str
    engine_b: str
    model_b: str
    extra_args_a: tuple[str, ...] = ()
    extra_args_b: tuple[str, ...] = ()
    tp_a: int = 1
    gpu_b: int = 0

    @property
    def name(self) -> str:
        a = f"{self.engine_a}-{self.model_a}" + (f"-tp{self.tp_a}" if self.tp_a > 1 else "")
        b = f"{self.engine_b}-{self.model_b}" + (f"-gpu{self.gpu_b}" if self.gpu_b else "")
        return f"elastic-{a}+{b}"


@dataclass(frozen=True)
class PriorityPair:
    """Two kvcached servers on one GPU with different priorities (#585): L,
    the lower priority, fills the GPU with prefix cache and goes idle, and H,
    the higher one, gets a burst it does not have the memory for. kvcached's
    watermark and reclaim must move L's memory to H without any outside
    control. Both run with a batch limit of ELASTIC_BATCH; L keeps every
    finished prompt (its cache retention cap is lifted), so the fill can
    outgrow the batch limit.
    """
    engine_l: str
    model_l: str
    engine_h: str
    model_h: str
    extra_args_l: tuple[str, ...] = ()
    extra_args_h: tuple[str, ...] = ()
    gpu: int = 0

    @property
    def name(self) -> str:
        low = f"{self.engine_l}-{self.model_l}"
        high = f"{self.engine_h}-{self.model_h}"
        return (f"priority-{low}+{high}" + (f"-gpu{self.gpu}" if self.gpu else ""))


@dataclass(frozen=True)
class LimitTest:
    """One kvcached server whose memory limit is lowered while its prefix
    cache holds most of its KV memory (e2e/limit.py). The limit is set on the
    server's first segment, so the model needs a single KV cache group. With
    spec_decode, a key of SPEC_DECODE, the server drafts tokens that way, and
    the limit is also lowered while it decodes and the client cancels requests
    (#773); a model that drafts with a KV pool of its own is a second group.
    """
    engine: str
    model: str
    spec_decode: Optional[str] = None

    @property
    def name(self) -> str:
        return (f"limit-{self.engine}-{self.model}"
                + (f"-{self.spec_decode}" if self.spec_decode else ""))


@dataclass(frozen=True)
class Profile:
    groups: tuple[Group, ...]
    elastic: tuple[ElasticPair, ...] = ()
    limit: tuple[LimitTest, ...] = ()
    priority: tuple[PriorityPair, ...] = ()

    @property
    def engines(self) -> tuple[str, ...]:
        names = [g.engine for g in self.groups]
        names += [e for pair in self.elastic for e in (pair.engine_a, pair.engine_b)]
        names += [t.engine for t in self.limit]
        names += [e for pair in self.priority for e in (pair.engine_l, pair.engine_h)]
        return tuple(dict.fromkeys(names))


def groups(engines: tuple[str, ...], models: tuple[str, ...], **kwargs: Any) -> tuple[Group, ...]:
    """Every model on every engine that can serve it."""
    return tuple(Group(e, m, **kwargs) for e in engines for m in models if e in MODELS[m].args)


PROFILES = {
    # A quick end-to-end check of the CI plumbing.
    "smoke": Profile(groups=groups(("vllm", "sglang"), ("qwen05b",), layouts=("c1",))),
    # Run inside the weekly H100 sandbox, next to the performance runs.
    "hopper": Profile(groups=(Group("vllm", "qwen38_27b", layouts=("c1",)),)),
    # Speculative decoding (#773), run by hand. On vLLM the draft model's KV
    # pages are half the size of the target's, and kvcached's non-contiguous
    # pools need one page size there, so that group runs contiguous only. So
    # does the hybrid model with its MTP head on SGLang: kvcached's Mamba pool
    # refuses speculative decoding in the non-contiguous layout. The limit
    # tests draft from n-grams, which needs no KV pool besides the target's.
    "spec_decode": Profile(groups=(
        Group("vllm", "qwen15b", spec_decode="ngram"),
        Group("vllm", "qwen15b", layouts=("c1",), spec_decode="draft"),
        Group("sglang", "qwen15b", spec_decode="ngram"),
        Group("sglang", "qwen15b", spec_decode="draft"),
        Group("sglang", "qwen3_17b", spec_decode="eagle3"),
        Group("vllm", "qwen35_4b", spec_decode="mtp"),
        Group("sglang", "qwen35_4b", layouts=("c1",), spec_decode="mtp"),
        Group("sglang", "qwen3_17b", spec_decode="eagle3_tree")),
        limit=(LimitTest("vllm", "qwen15b", spec_decode="ngram"),
               LimitTest("sglang", "qwen15b", spec_decode="ngram"))),
    # On pull requests, by /ci run.
    "basic": Profile(
        groups=groups(("vllm", "sglang"), ("qwen05b", "qwen35_4b", "gemma4e2b")),
        elastic=(ElasticPair("vllm", "qwen05b", "vllm", "qwen35_4b"),
                 ElasticPair("sglang", "qwen05b", "sglang", "qwen35_4b")),
        limit=(LimitTest("vllm", "qwen05b"), LimitTest("sglang", "qwen05b")),
    ),
    # Two L4s.
    "weekly": Profile(
        groups=(
            *groups(("vllm", "sglang"), ("qwen05b", "dsv2lite", "gemma4_12b", "qwen35_9b"),
                    tp=2),
            *groups(("vllm", "sglang"), ("qwen05b",), layouts=("c1",), fp8_kv=True),
        ),
        # A TP=2 server whose rank 1 shares GPU 1 with a vLLM server, so that
        # only that rank runs short, and two engines share a GPU. B's weights
        # leave GPU 1 little room, so the loads the harness sizes to it
        # exceed what is free once both are on it (#577 has the numbers).
        elastic=(ElasticPair("sglang", "qwen35_4b", "vllm", "qwen35_4b", tp_a=2, gpu_b=1),),
        # The #585 watermark case: an idle lower priority full of prefix
        # cache, Rixin's A100 setup for #608 and #609, and a higher priority
        # whose burst is sized past what is free. H is the larger model, so
        # on an L4 its weights leave the GPU too little free memory for the
        # burst until L gives its cache back.
        priority=(PriorityPair("vllm", "qwen05b", "vllm", "qwen35_4b"),),
    ),
}
