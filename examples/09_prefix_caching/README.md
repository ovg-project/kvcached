# Prefix Caching

Prefix caching avoids redundant computation by reusing KV caches from shared prefixes (e.g., system prompts) across requests. kvcached supports **automatic prefix caching (APC)** for vLLM and **RadixCache** for SGLang while keeping memory elastic.

## Elastic memory with prefix caching

Without prefix caching, kvcached's memory is purely elastic, as physical memory is allocated on demand for active requests and freed immediately after. With prefix caching enabled, a portion of memory is retained for reusable token prefixes:

```
GPU Memory (per model)
┌─────────────────────────────────────┐
│  Model Weights          (fixed)     │
├─────────────────────────────────────┤
│  Active KV Cache      (elastic)     │ ← grows/shrinks with live requests
├─────────────────────────────────────┤
│  Cached Prefixes      (bounded)     │ ← reusable across requests, up to bound
├─────────────────────────────────────┤
│  Free                               │ ← available to other models/workloads
└─────────────────────────────────────┘
```

The **memory bound** (`KVCACHED_MAX_CACHED_TOKENS`, default `16000`) caps how many tokens of cached prefixes a model may keep. When the cache exceeds this bound, older prefixes are evicted. This prevents prefix caching from consuming all free memory, which would undermine the elastic sharing between co-located models that kvcached is designed for.

Sentinel values:

- `KVCACHED_MAX_CACHED_TOKENS=-1` — **unlimited**: closest to vanilla vLLM/SGLang prefix-cache behavior, at the cost of memory elasticity.
- `KVCACHED_MAX_CACHED_TOKENS=0` — **disabled at the kvcached layer**: the framework's prefix-cache module still runs, but every cached prefix is evicted as soon as it becomes evictable, so there is no cross-request reuse. To fully turn off prefix caching (skip the caching path entirely), use the framework flags below instead.
- `KVCACHED_MAX_CACHED_TOKENS=N` (`N>0`) — cap cached prefixes at `N` tokens.

A memory limit set with `kvctl limit` or `set_instance_memory_limit` takes precedence: lowering it evicts cached prefixes until the instance fits, whatever the bound above allows (except SGLang with tensor or pipeline parallelism).

## Usage

Prefix caching is enabled by default when kvcached is active. No additional flags are needed.

To control the cached token budget:

```bash
export KVCACHED_MAX_CACHED_TOKENS=16000   # default; -1 = unlimited, 0 = disabled
```

For SGLang caches with FULL and sliding-window attention (SWA) components,
`KVCACHED_MAX_CACHED_TOKENS` limits FULL evictable tokens. An independent SWA
limit is available with KVCached enabled for `UnifiedRadixCache` and
`SWARadixCache` starting with SGLang 0.5.13:

```bash
export KVCACHED_MAX_CACHED_TOKENS=16000
export KVCACHED_MAX_CACHED_SWA_TOKENS=4000
```

The SWA default is `-1` (unlimited), preserving existing behavior. Any negative
value leaves that component unlimited, `0` requests eviction of all its
evictable tokens after request completion, and a positive value sets its token
limit. FULL may be unlimited while SWA is limited. On SGLang 1.x, which keeps
one sub-pool per window size, each window sub-pool gets this limit separately.
The SWA setting has no effect on vLLM, plain `RadixCache`, or `MambaRadixCache`.

These are **logical evictable-token limits**, not GPU-byte quotas or limits on
active requests. After native request completion releases its references, the
adapter submits both excess counts in one eviction request. SGLang owns
protected windows, transfer completion and grouped frees;
native node/page granularity can evict more than the requested excess, and
evicting a node can also release its other component. The limits do not promise
to retain either component's data, immediately release physical pages, or enforce
a hard bound during every scheduler step. Native HiCache write-back may wait.
When HiCache shares a prefix tree across ranks, leave the SWA limit at `-1`:
ranks currently agree on FULL eviction victims only. A finite SWA limit is
rejected at startup. Independent DP-attention caches can each set their own cap.

This policy is separate from a physical memory-limit shrink: shrink targets a
backing pool's physical pages, while these settings trim reusable prefixes after
request completion. Protected state is never made evictable merely to meet a cap.

To disable prefix caching:

```bash
# vLLM
vllm serve <model> --no-enable-prefix-caching

# SGLang
python -m sglang.launch_server --model <model> --disable-radix-cache
```

## Update the bound at runtime

`KVCACHED_MAX_CACHED_TOKENS` sets the initial bound. To update it from a
controller, start the engine with `KVCACHED_IPC_NAME=my-model` and wait for
all runtime-control participants to register. The controller needs read/write
access to the same ledger directory (`KVCACHED_PHYSICAL_GROWTH_LOCK_DIR`,
default `/dev/shm`). Across containers, mount the same directory in both.

```python
from kvcached.control import set_prefix_cache_retention_limit

result = set_prefix_cache_retention_limit(4000, instance_name="my-model")
```

Pass the engine's registered IPC name as `instance_name`. Use `-1` for
unlimited retention, `0` to drop prefixes as soon as they become evictable,
or a positive token count. vLLM enforces positive limits in whole blocks.
A limit smaller than one block permits one block per KV cache group.

An `accepted` status confirms publication. The engine or scheduler thread
applies the bound asynchronously, including while idle. SGLang TP ranks
apply it together when `pp_size=1`. With `pp_size>1`, SGLang keeps the
existing bound even if publication succeeds.

On `partial`, call `set_prefix_cache_retention_limit` again with the desired
limit for the whole instance. The engine consumes the update once all GPUs
report the same retention revision and value. Publication status definitions
are in [Memory control](../02_memory_control/README.md#embedding-revisioned-limits-in-a-production-controller).

## Read the bound in the engine

Inside the engine process, read the bound currently in effect:

```python
from kvcached.control import get_prefix_cache_retention_limit

limit_tokens = get_prefix_cache_retention_limit()
```
