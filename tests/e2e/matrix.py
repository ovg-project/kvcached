# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Engines, models and the case lists each CI profile runs."""

from __future__ import annotations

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
    # Four layers with standard MLA dimensions and eight routed experts.
    # Ranks supplies the arguments for both engines.
    "qwen3_06b": ModelSpec("qwen3_06b", "Qwen/Qwen3-0.6B", args={}),
    "dstiny": ModelSpec(
        "dstiny", "vllm/tiny-random-DeepseekV2ForCausalLM", args={},
        extra_patches={"sglang": ("elastic_mla_memory_pool",)},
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


@dataclass(frozen=True)
class Ranks:
    """TP2 with optional expert, pipeline or context parallelism."""
    pp: int = 1
    pcp: int = 1
    ep: bool = False
    dcp: bool = False
    attn_cp: bool = False
    offload: bool = False

    @property
    def shared(self) -> bool:
        # PP and vLLM PCP add workers. EP, DCP and SGLang CP reuse TP ranks.
        return self.pp * self.pcp > 1

    def suffix(self) -> str:
        labels = [(self.pp == 2, "pp2"), (self.ep, "ep2"), (self.dcp, "dcp2"),
                  (self.attn_cp, "cp2"),
                  (self.pcp == 2, "pcp2"), (self.offload, "offload"), (self.shared, "shared")]
        return "".join("-" + label for active, label in labels if active)

    def args(self, engine: str) -> tuple[str, ...]:
        # Keep activation and KV budgets bounded even with two workers per GPU.
        common = ("--dtype", "bfloat16", TP_FLAG[engine], "2",
                  "--disable-custom-all-reduce")
        if engine == "sglang":
            # SGLang partitions its existing TP workers for both CP modes.
            # Triton's MLA store cannot write DCP shards in SGLang 1.0.
            context: tuple[str, ...] = ()
            if self.dcp:
                context = ("--dcp-size", "2")
            elif self.attn_cp:
                context = ("--enable-prefill-cp", "--attn-cp-size", "2",
                           "--cp-strategy", "zigzag")
            return common + (
                "--pp-size", str(self.pp), "--ep-size", "2" if self.ep else "1",
                "--context-length", "6144", "--max-total-tokens", "8192",
                "--max-running-requests", "1", "--chunked-prefill-size", "1024",
                "--attention-backend", "flashinfer" if context else "triton",
                "--moe-runner-backend", "triton",
                "--sampling-backend", "pytorch", "--mem-fraction-static", "0.9",
                "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
                "--page-size", "16") + context
        args: tuple[str, ...] = common + (
            "--pipeline-parallel-size", str(self.pp), "--distributed-executor-backend", "mp",
            "--max-model-len", "6144", "--max-num-batched-tokens", "1024", "--max-num-seqs", "3",
            "--attention-backend", "TRITON_MLA", "--enforce-eager", "--block-size", "16",
            "--gpu-memory-utilization", "0.42" if self.shared else "0.9")
        if self.shared:
            args += ("--kv-cache-memory-bytes", str(384 * 2**20))
        if self.ep:
            args += ("--enable-expert-parallel",)
        if self.dcp:
            args += ("--decode-context-parallel-size", "2", "--cp-kv-cache-interleave-size", "1")
        if self.pcp > 1:
            args += ("--prefill-context-parallel-size", str(self.pcp))
        if self.offload:
            args += ("--kv-offloading-backend", "native", "--kv-offloading-size", "0.5")
        return args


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
    ranks: Optional[Ranks] = None

    @property
    def kvcached(self) -> bool:
        return self.layout is not None

    @property
    def name(self) -> str:
        name = f"{self.engine}-{self.model}-{'kv_' + self.layout if self.layout else 'native'}"
        name += f"-tp{self.tp}" if self.tp > 1 else ""
        name += "-fp8kv" if self.fp8_kv else ""
        if self.ranks:
            name += self.ranks.suffix()
        return f"{self.tag}-{name}" if self.tag else name

    def args(self) -> tuple[str, ...]:
        """Server arguments for the model, the parallelism and the KV dtype."""
        if self.ranks:
            return self.ranks.args(self.engine)
        args = MODELS[self.model].args[self.engine]
        if self.tp > 1:
            args += (TP_FLAG[self.engine], str(self.tp))
        if self.fp8_kv:
            args += FP8_KV[self.engine]
        return args


@dataclass(frozen=True)
class Group:
    """One model on one engine: kvcached in each layout, and the native engine."""
    engine: str
    model: str
    layouts: tuple[str, ...] = ("c1", "c0")
    tp: int = 1
    fp8_kv: bool = False
    ranks: Optional[Ranks] = None

    def cases(self) -> list[Case]:
        """kvcached first: on vLLM the native case takes the attention block
        size kvcached chose for a hybrid model."""
        return [Case(self.engine, self.model, layout, tp=self.tp, fp8_kv=self.fp8_kv,
                     ranks=self.ranks) for layout in (*self.layouts, None)]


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
    server's first segment, so the model needs a single KV cache group.
    """
    engine: str
    model: str

    @property
    def name(self) -> str:
        return f"limit-{self.engine}-{self.model}"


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


def multirank() -> Profile:
    cases: list[Group] = []
    for engine in ENGINES:
        layouts = [Ranks(ep=True), Ranks(pp=2, ep=True), Ranks(dcp=True)]
        if engine == "vllm":
            layouts += [Ranks(pcp=2), Ranks(pp=2, ep=True, offload=True)]
        cases.extend(Group(engine, "dstiny", layouts=("c1",), tp=2, ranks=r) for r in layouts)
        if engine == "sglang":
            # On L4 FlashInfer supports zigzag prefill CP for MHA/GQA only.
            # Qwen3 sizes its KV heads by attention TP. Qwen2 uses the full TP size.
            cases.append(Group(engine, "qwen3_06b", layouts=("c1",), tp=2, ranks=Ranks(attn_cp=True)))
    return Profile(groups=tuple(cases))


PROFILES = {
    "multirank": multirank(),
    # A quick end-to-end check of the CI plumbing.
    "smoke": Profile(groups=groups(("vllm", "sglang"), ("qwen05b",), layouts=("c1",))),
    # Run inside the weekly H100 sandbox, next to the performance runs.
    "hopper": Profile(groups=(Group("vllm", "qwen38_27b", layouts=("c1",)),)),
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
