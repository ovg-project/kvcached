# Prefill/Decode Disaggregation Support

This document tracks kvcached support for vLLM prefill/decode (P/D)
disaggregation connectors. P/D disaggregation is connector-specific: each
connector makes different assumptions about KV-cache layout, block counts, and
transport registration.

Related issues: [#302](https://github.com/ovg-project/kvcached/issues/302),
[#311](https://github.com/ovg-project/kvcached/issues/311).

## Support Matrix

vLLM 0.35.0 registers eighteen KV connectors. This document covers the P/D
connector being validated now and the CPU-offloading connectors kvcached
handles at startup; the rest are listed with the reason they are out of scope,
so an omission is never silent.

### Under validation

| Connector | Transport / storage path | kvcached status | Validation entrypoint | Notes |
|---|---|---|---|---|
| `NixlConnector` (`NixlPullConnector`, `NixlPushConnector`) | NIXL / UCX | Smoke-tested on vLLM 0.35.0 with host-staged transfer, in pull and push mode, on one host with one GPU shared by both servers | `tools/run_vllm_nixl_pd_smoke.sh` | Requires `KVCACHED_CONTIGUOUS_LAYOUT=false`: kvcached's NIXL patch refuses the contiguous layout. The rule comes from GPU-registered transfer, where NIXL assumes each layer's K and V block regions are independently block-contiguous. It is enforced for host-staged transfer too, where NIXL registers host buffers instead; whether that mode needs it has not been tested. On vLLM 0.34+ it also requires `"kv_buffer_device": "cpu"` in `--kv-transfer-config`: kvcached refuses to start with a connector that registers the GPU KV tensors themselves, which NIXL does when `kv_buffer_device` is left at its default, the platform's device (`cuda` on a CUDA machine). From vLLM 0.34 on, `NixlConnector` resolves to `NixlPullConnector`, or to `NixlPushConnector` with `"kv_connector_extra_config": {"transfer_mode": "push"}`; older versions ignore `transfer_mode`. |

### CPU offloading

These are not P/D transports. kvcached decides at startup whether to accept
them (`kvcached/integration/vllm/offload_pins.py`); neither was run for this
document. Tracking issue:
[#93](https://github.com/ovg-project/kvcached/issues/93).

| Connector | Transport / storage path | kvcached status | Validation entrypoint | Notes |
|---|---|---|---|---|
| `OffloadingConnector` | KV offloading | Accepted as the sole connector on stable vLLM 0.29 to 0.35 with Model Runner V2, DP=1, no context parallelism, on one node (`mp` executor when `TP*PP > 1`); refused at startup otherwise | Unit tests in `tests/test_offload_copy_pins.py`; no smoke script | kvcached keeps a block's pages mapped until the connector has copied them. |
| `SimpleCPUOffloadConnector` | CPU offloading | Refused at startup | None | kvcached cannot pin its transfers; the error points to `OffloadingConnector` with `VLLM_USE_SIMPLE_KV_OFFLOAD=0`. |

### Not covered

| Connector | Why |
|---|---|
| `P2pNcclConnector` | Removed from vLLM in 0.24.0, so within the supported range it exists only on vLLM 0.20 to 0.23. |
| `LMCacheConnectorV1` | Does not complete P/D in plain vLLM 0.35.0 with the LMCache 0.5.7.post1 its image ships, and LMCache 0.5.9 no longer ships the in-process connector; see [LMCache on vLLM 0.35.0](#lmcache-on-vllm-0350). On vLLM 0.19.0 with LMCache 0.4.4 it passed with kvcached only with `KVCACHED_CONTIGUOUS_LAYOUT=false` ([#329](https://github.com/ovg-project/kvcached/pull/329)). |
| `LMCacheMPConnector` | Refused by kvcached at startup on vLLM 0.35.0; see [LMCache on vLLM 0.35.0](#lmcache-on-vllm-0350). |
| `HiSparseConnector` | kvcached refuses HiSparse at startup (`kvcached does not support HiSparse`), and vLLM 0.35.0 turns HiSparse on whenever this connector is configured. From the source of both; not run. |
| `UMBPStoreConnector` | Registered by newer vLLM releases; not evaluated with kvcached yet. |
| `MooncakeConnector`, `MooncakeStoreConnector` | Need an external Mooncake transfer-engine service. |
| `MultiConnector` | Composes other connectors; only meaningful once the individual ones have known behaviour. |
| `FlexKVConnectorV1`, `HF3FSKVConnector`, `MoRIIOConnector` | No current kvcached use case; revisit on request. |
| `ExampleConnector`, `ExampleHiddenStatesConnector`, `DecodeBenchConnector` | Reference implementations and a benchmarking stub, not production transfer paths. |

## NIXL Smoke Test

Run from the repository root on a CUDA machine that already has a vLLM version
kvcached supports:

```bash
bash tools/run_vllm_nixl_pd_smoke.sh
```

The script uses the vLLM that is installed and does not install or replace it.
It installs kvcached from the checkout (`INSTALL_EDITABLE=1`) and, when they
are missing, `pytest` and `nixl` (`INSTALL_DEPS=1`).

`INSTALL_VLLM=1` is opt-in: the script then first installs the vLLM version in
`VLLM_VERSION`, replacing the one that is installed. Its default `VLLM_VERSION`
(0.10.2) is older than the vLLM range kvcached supports (0.20.0 and later), and
its `transformers<5` and `huggingface-hub<1` pins cannot be combined with vLLM
0.34 or 0.35, which require `transformers>=5.16.1` and `huggingface_hub>=2.0.0`.
For those versions install vLLM yourself.

Useful overrides:

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct \
PREFILL_GPU=0 \
DECODE_GPU=1 \
GPU_MEMORY_UTILIZATION=0.35 \
BLOCK_SIZE=128 \
NUM_REQUESTS=3 \
EXPECTED_SUBSTRING=Paris \
MIN_REMOTE_BLOCKS=2 \
bash tools/run_vllm_nixl_pd_smoke.sh
```

The script runs a baseline vLLM+NIXL pass first unless `RUN_BASELINE=0`.
It then runs the kvcached pass with `KVCACHED_CONTIGUOUS_LAYOUT=false`.

`KV_BUFFER_DEVICE` (`cpu` or `cuda`) sets the connector's `kv_buffer_device`
for both passes. Left unset, the script uses `cpu` (host-staged transfer) on
vLLM 0.34+ and vLLM's default on older versions. With `KV_BUFFER_DEVICE=cuda`
on vLLM 0.34+ the baseline pass still works and the kvcached pass is refused at
startup.

`NIXL_TRANSFER_MODE=push` runs both passes with `NixlPushConnector` instead of
vLLM's default, pull. It needs vLLM 0.34 or newer: older versions ignore
`transfer_mode`, so the script refuses push there. kvcached's KV layout
override reaches only the pull connector, so a push run keeps vLLM's `LBHNC`
layout; it passes that way on vLLM 0.35.0. In push mode the script checks for
kvcached's KV allocation log line in place of the override line.

With a single GPU the prefill and decode servers share it. On a machine whose
GPU is already in use, give each server an explicit budget, for example
`GPU_MEMORY_UTILIZATION=0.08 VLLM_EXTRA_ARGS="--kv-cache-memory-bytes 1073741824"`.
On vLLM 0.35.0 both settings matter: `--kv-cache-memory-bytes` sets the KV
cache size, and plain vLLM still refuses to start when less than
`GPU_MEMORY_UTILIZATION` of the device is free.

## Pass Criteria

A successful NIXL run should provide all of the following:

- the prefill and decode servers both become ready;
- each prefill response returns `kv_transfer_params`;
- the remote block count is at least `MIN_REMOTE_BLOCKS`;
- the decode response contains `EXPECTED_SUBSTRING` when strict checking is
  enabled;
- the kvcached logs show the NIXL compatibility patch and, in pull mode, the
  layout override or the block-count line;
- in push mode, both server logs show vLLM creating `NixlPushConnector` and
  kvcached's KV allocation line;
- the logs do not contain known failure signatures such as `set_stride`,
  inconsistent KV block counts, or NIXL transfer failures.

The smoke script writes one JSON line per completed case to:

```text
${LOG_DIR}/summary.jsonl
```

Those lines are intended to be pasted into GitHub issues or PR comments after a
GPU run.

## Known Failure Signatures

| Signature | Likely cause | Next check |
|---|---|---|
| `set_stride is not allowed` | NIXL forced an HND layout over kvcached VMM tensors. | Confirm the NIXL compatibility patch loaded and, in pull mode, that the layout was overridden to NHD. The override does not reach the push connector. |
| `All kv cache tensors must have the same number of blocks` | NIXL registered tensors using vLLM's profiled block count instead of kvcached's virtual block count. | Confirm the `NixlConnector num_blocks` compatibility log appears. |
| `KVCACHED_CONTIGUOUS_LAYOUT=false` error | NIXL was started with an incompatible contiguous layout. | Set `KVCACHED_NIXL_CONTIGUOUS_LAYOUT=false` or `KVCACHED_CONTIGUOUS_LAYOUT=false`. |
| `This KV connector registers or exports GPU memory that KVCached can remap` | vLLM 0.34+: the connector hands the GPU KV tensors themselves to the transport, as NIXL does when `kv_buffer_device` is left at its default, the platform's device (`cuda` on a CUDA machine). | Stage the transfer through host memory: `"kv_buffer_device": "cpu"` in `--kv-transfer-config`, or `KV_BUFFER_DEVICE=cpu` for the smoke script. |
| `capacity_exhausted: no headroom for KV zero page` | The device has no free memory above kvcached's margin (5% of the device by default, `KVCACHED_GPU_UTILIZATION=0.95`) when the server creates its KV tensors, so the engine fails at startup. On a unified-memory GPU kvcached reads free memory from the host's `MemAvailable`. | Free memory on the GPU, for example by stopping other processes that use it, and rerun. |
| `Waiting for physical KV capacity to reserve null block`, repeated every 10 seconds | Context, not a failure by itself. The same shortage, met after the KV tensors were created: kvcached waits for memory to back its first KV page, and the server is not ready until `Reserved null block after waiting for physical KV capacity` follows. The smoke script reports a wait that had not ended as `context` in `summary.jsonl` and keeps the exit or the timeout as `reason`. | Read the log after the last wait line: a later error is the cause, and the script appends the first one to `reason`. With none, free memory on the GPU and rerun. |
| `NIXL connector module was not installed/importable` | vLLM/NIXL dependencies are incomplete or mismatched. | Check that vLLM and `nixl` are installed in the active environment; `INSTALL_DEPS=1` installs `nixl`. |
| `NIXL transfer failure` | Transport or UCX registration issue. | Check UCX/NIXL versions, GPU topology, and transport variables such as `UCX_TLS` and `UCX_NET_DEVICES`. |

## LMCache on vLLM 0.35.0

Checked on plain vLLM 0.35.0 (kvcached disabled) with LMCache 0.5.7.post1 and
NIXL 1.5.2, the versions in the `vllm/vllm-openai:v0.35.0` arm64 image, using
LMCache's P/D mode (`enable_pd`, NIXL transfer channel) with one prefill and
one decode server:

| `--kv-transfer-config` | Result |
|---|---|
| `"kv_connector": "LMCacheConnectorV1"` | Engine fails at startup: `No module named 'lmcache.integration.vllm.vllm_v1_adapter'`. |
| The same with `"kv_connector_extra_config": {"use_native": true}` | Engine fails at startup: `cannot import name 'CudaIPCWrapper' from 'lmcache.v1.multiprocess.custom_types'`. |
| `"kv_connector": "LMCacheConnectorV1Dynamic"`, `"kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1"` | The decode server retrieves the transferred KV (512 of 512 tokens), then its engine stops with `Unable to determine preemption status ... unsupported vLLM version`. |

LMCache 0.5.9 no longer ships that in-process connector. Its remaining
connector, `LMCacheMPConnector` (loaded with `"kv_connector_module_path":
"lmcache.integration.vllm.lmcache_mp_connector"`), never keeps the KV cache
in-process, and kvcached refuses any such connector at startup with `This KV
connector registers or exports GPU memory that KVCached can remap`.

- Default mode, run on vLLM 0.35.0 with LMCache 0.5.9: the connector imports
  the KV cache through file descriptors, which needs vLLM's extensible KV cache
  (`enable_extensible_kv_cache`). Under kvcached that cache is disabled, and
  the server is refused at startup.
- `lmcache.mp.use_vmm_api: false`, not run: the connector declares legacy IPC
  access to the KV cache instead, which kvcached's check refuses as well.
  vLLM 0.35.0's in-tree `LMCacheMPConnector` declares the same access.

## Next Validation Targets

1. Run the NIXL smoke test on a two-GPU CUDA host, on x86, and on vLLM 0.34.x,
   and post the generated `summary.jsonl` plus log paths. It has passed on one
   arm64 host with one shared GPU (vLLM 0.35.0, host-staged transfer, pull and
   push).
2. Update the smoke script's opt-in install step (`INSTALL_VLLM=1`: the
   `VLLM_VERSION` default and its dependency pins) so that it installs a vLLM
   version kvcached supports.
3. Mark a connector `Smoke-tested` only after a reproducible command and
   pass/fail criteria exist in the repository.
