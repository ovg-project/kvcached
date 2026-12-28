# Memory monitoring and control via kvcached CLI

kvcached includes a built-in CLI tool that allows you to monitor GPU memory usage and manage memory limits across different applications. A command `kvctl` is installed along with kvcached package:

```bash
kvctl

# if kvcached is installed in source
cd <kvcached-source-dir>/kvcached/cli
python kvctl.py
```

Once inside the CLI, type `help` to view all supported commands:

```
kvcached> help
Available commands:
  list [--details] [--all] [ipc ...]  List IPC segments or show per-GPU details
  limit <ipc> <size>           Set absolute limit (e.g. 512M, 2G)
  limit-percent <ipc> <pct>    Set limit as percentage of total GPU RAM
  prefix-retention <ipc> <tokens>  Set idle prefix retention (-1 for unlimited)
  watch [-n sec] [ipc ...]     Continuously display usage table
  kvtop [ipc ...] [--refresh r]  Launch curses kvtop UI (q to quit)
  !<shell cmd>                 Run command in system shell
  help                         Show this help message
  delete <ipc>                 Delete IPC segment and its limit entry
  exit | quit                  Exit the shell

kvcached>
```

Lowering a limit evicts cached prefixes (vLLM prefix cache, SGLang radix cache)
until the instance fits, including while it is idle. Pages that running
requests use are never revoked; they are released as those requests finish.
SGLang with tensor or pipeline parallelism is not covered: its ranks would
evict at different steps, so cached prefixes still hold a lower limit back.

## Inspect per-GPU budget progress

```text
$ kvctl list --details model-a
IPC                      GPU                 Requested Effective Target         Used  Convergence
model-a                  0000:65:00.0          6.00 GB          6.00 GB      3.00 GB  converged
model-a                  0000:66:00.0          6.00 GB          6.00 GB      7.00 GB  pending
```

With tensor parallelism, each GPU has a separate row under the instance's IPC
name. `kvctl limit model-a 6G` applies the limit to each GPU. The instance
converges when all participants are present and all GPU budgets have converged.
`--details` reports missing participants even when the GPUs it can see have
converged. `Effective Target` is the page-aligned budget target, and `Used` is
the KV memory currently charged to the budget. A failed resize includes its
failure reason when available.

## Adjust idle prefix retention at runtime

For an initialized instance with [prefix caching](../09_prefix_caching/README.md)
enabled, set its idle prefix retention cap in tokens:

```bash
kvctl prefix-retention model-b 4096
```

Use `0` to evict prefixes as they become reclaimable, or `-1` for unlimited
retention. The total KV memory limit is configured separately. For SGLang,
runtime retention updates require `pp_size=1`. With pipeline parallelism, the
engine keeps the previous retention policy even if publication is accepted.

The command prints JSON with the publication result and per-GPU statuses.
`accepted` means the policy was published. The engine applies it asynchronously
and releases GPU memory as physical pages are reclaimed. The command exits with
status 1 when publication is incomplete or unsuccessful.

## Embedding revisioned limits in a production controller

`kvctl limit` is useful for manual operation. A production control layer can
instead apply a revisioned instance budget through the Python API:

```python
from kvcached.control import get_instance_memory_limit, set_instance_memory_limit

instance = "my-model"  # The engine's KVCACHED_IPC_NAME.
snapshot = get_instance_memory_limit(instance)
if not snapshot["complete_membership"]:
    raise RuntimeError("instance participants are unavailable")

generations = {gpu["gpu"]: gpu["generation"] for gpu in snapshot["gpus"]}
revisions = {gpu["gpu"]: gpu["revision"] + 1 for gpu in snapshot["gpus"]}
result = set_instance_memory_limit(
    4 * 1024**3, instance_name=instance,
    revision=revisions, generations=generations,
)
for gpu in result["gpus"]:
    print(gpu["gpu"], gpu["status"])  # Per-GPU publication result.
if result["status"] != "accepted":
    # partial: some GPUs accepted; rejected: none accepted.
    # Reconcile the per-GPU results before retrying selected GPUs.
    raise RuntimeError(f"publication incomplete: {result['status']}")

# Query again on later controller ticks; acceptance is not convergence.
progress = get_instance_memory_limit(instance)
if not progress["complete_membership"] or any(
    gpu["generation"] != generations.get(gpu["gpu"])
    or gpu["revision"] != revisions.get(gpu["gpu"])
    for gpu in progress["gpus"]
):
    raise RuntimeError("membership or assignment changed; reconcile")
if progress["status"] == "failed":
    for gpu in progress["gpus"]:
        if gpu["failed"]:
            print(gpu["gpu"], gpu["revision"], gpu["failure_reason"])
elif progress["converged"]:
    print("assignment converged")
else:
    print([(gpu["gpu"], gpu["convergence"]) for gpu in progress["gpus"]])
```

The API uses the shared physical-GPU ledger. A separate controller process can
query and publish limits when it can access the same ledger directory
(`KVCACHED_PHYSICAL_GROWTH_LOCK_DIR`, default `/dev/shm`) and instance name.
Initialize the engine and wait for all runtime-control participants first.
The engine thread performs the resize; publication does not resize synchronously.

Explicit revisions require the per-GPU generations from a query. Use increasing
revisions for new assignments and preserve the original generations and revisions
when retrying an assignment. Omitting `revision` allocates a new revision on each
selected GPU, even when the limit is unchanged. GPUs publish independently;
`partial` does not roll back the GPUs that accepted. Inspect each result and use
`gpu_ids` to retry selected GPUs with their original tuple where appropriate.

| Publication status | Meaning | Controller action |
| --- | --- | --- |
| `accepted` | All selected GPUs accepted or returned `idempotent`. | Query progress for the accepted generations and revisions. |
| `partial` | Some selected GPUs accepted. | Reconcile each GPU; do not assume an atomic instance update. |
| `rejected` | No selected GPU accepted. | Inspect per-GPU `stale`, `conflict`, `instance_changed`, or error details. |
| `unavailable` | Complete instance membership was not discovered. | Wait for readiness or inspect participant availability. |

| Query convergence | Meaning | Controller action |
| --- | --- | --- |
| `pending` | Execution or release of active KV pages is still outstanding. | Query again, checking generation and revision. |
| `converged` | Every participant acknowledged and charges fit its target. | Record completion. |
| `failed` | A resize encountered quarantined pages. | Inspect `failed` participant count and `failure_reason` (`quarantined_pages_prevent_resize`); stop waiting for this revision. |
| `unsupported` | A participant cannot safely perform the requested shrink. | Inspect per-GPU convergence and choose a supported assignment. |
| `unavailable` | A participant disappeared or membership is incomplete. | Reconcile membership before publishing again. |

Both immediate and deferred quarantine failures are bound to the executing
generation, revision, and participant. The accepted cap remains in force and
continues to restrict growth; a failure does not roll it back. Retrying the same
tuple does not rerun the failed resize or clear the failure. A new revision clears
the previous revision's progress, but does not repair quarantine.

Limits are bytes per instance per GPU. Each GPU divides its budget in proportion
to its pools' original capacities, rounding each pool's target down to physical
page bundles. Query `gpus` for the requested `limit_bytes`, aligned
`effective_limit_bytes`, `charged_bytes`, and convergence. A higher limit can
regrow a pool within its original reservation.

kvcached applies the assigned budget but does not choose it. Quota policy,
fairness, admission, and cross-instance arbitration remain the responsibility
of the external control layer.

## Protecting running requests from cross-instance reclaim

Set the policy on the instance whose memory can be reclaimed:

```python
from kvcached.control import get_instance_memory_limit, set_instance_controls

instance = "my-model"
result = set_instance_controls(
    instance_name=instance, allow_running_reclaim=False,
)
if not result["accepted"]:
    raise RuntimeError(f"policy publication incomplete: {result['status']}")

snapshot = get_instance_memory_limit(instance)
if not snapshot["complete_membership"] or any(
    gpu["allow_running_reclaim"] for gpu in snapshot["gpus"]
):
    raise RuntimeError("reconcile the running-reclaim policy on each GPU")
```

The instance can still give empty pages and evictable prefix cache to higher
priorities. The setting applies to future ledger plans. Engine-local preemption
continues to run under memory pressure. Publish and verify the setting on all
participating GPUs for instance-wide protection. Set it to `True` to restore
the default and reapply it after an instance restarts if it still needs
protection. A policy publication advances `revision` and leaves any pending
resize's `limit_revision` intact.

This control changes the shared ledger protocol. Upgrade or roll back the
kvcached processes that share each GPU together. After all old processes detach
from the ledger, the first compatible engine initializes a new epoch at the
same path. Reapply controller settings to the new generation.

## Watching memory usage

Use the `kvtop` command for real-time visualization of memory usage:

<!-- KVCache memory monitor (muted colours) -->
<pre>
<span style="color:#009ACD; font-weight:bold;">KVCache Memory Usage</span>

<span style="color:#009ACD;">IPC: SGLANG</span>
<span style="color:#009ACD;">[</span><span style="color:#B7A800;">==</span><span style="color:#009E8F;">##################</span><span style="color:#666666;">----------------------------------------</span><span style="color:#009ACD;">]</span>
Prealloc: 792.0&nbsp;MB | Used: 11.2&nbsp;GB / 39.9&nbsp;GB (30.1%) | Free: 27.9&nbsp;GB

<span style="color:#009ACD;">IPC: VLLM</span>
<span style="color:#009ACD;">[</span><span style="color:#B7A800;">==</span><span style="color:#009E8F;">#######</span><span style="color:#666666;">--------------------------------------------------- </span><span style="color:#009ACD;">]</span>
Prealloc: 768.0&nbsp;MB | Used: 3.6&nbsp;GB / 37.4&nbsp;GB (11.7%) | Free: 33.0&nbsp;GB

<span style="color:#009ACD;">GPU Memory Usage</span>
<span style="color:#009ACD;">[</span><span style="color:#B7A800;">########################################</span><span style="color:#666666;">--------------------</span><span style="color:#009ACD;">]</span>
Used: 52.9&nbsp;GB / 79.2&nbsp;GB (66.8%) | Free: 26.3&nbsp;GB

<span style="color:#555555;">Press 'q' to quit</span>
</pre>
