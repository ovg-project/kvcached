# Ascend VMM backend

This opt-in backend implements local-device virtual memory and the tensor
factory. Each worker owns its own physical handles. Workers can share a
per-device capacity ledger when they use the same private lock directory.
This backend does not provide cross-process KV content sharing, peer access
or serving-engine hooks.

## Build from source

Use Linux, a VMM-capable Ascend device, an installed Ascend toolkit and matching
PyTorch and torch_npu packages. The tested combination is Ascend 950DT,
Python 3.11, PyTorch 2.10.0 and torch_npu 2.10.0.post4. Source the toolkit
environment so `ASCEND_HOME_PATH` contains `include/acl/acl.h` and `lib64`.

```bash
KVCACHED_BACKEND=ascend python -m pip install --no-build-isolation .
```

Rebuild for the exact target environment. Ascend uses
`at_npu::native::from_blob` to attach `ACL_FORMAT_ND` metadata to external memory.
This translation unit depends on the native torch_npu ABI. CUDA and HIP builds
exclude it. The major/minor version check catches obvious mismatches only.

## Memory contract

1. Reserve the tensor's address range once. Initially, each mapping points at
   the same placeholder allocation. Write only to successfully committed private
   pages. Placeholders have local read/write access and do not protect against
   writes to inactive slots.
2. Keep referenced pages resident. Before retiring a page, the caller must
   stop new uses and wait for outstanding device work. A prepared retirement
   retains ownership for rollback. Only a successful commit releases the
   corresponding handles. Reinitialize retired KV before using its contents.
3. `aclrtUnmapMem` unmaps one mapping per starting address. Teardown walks the original
   mapping boundaries. A failed rollback with uncertain physical ownership
   requires shutdown of the affected pool. Only explicit runtime OOM is a
   retryable capacity error in the bounded mapping path.

## Validate

Select a free device. The physical memory test samples device-wide free HBM
and requires a quiet system. Run from a clean source tree with the extension
built in place, a C++ compiler, and pytest installed.

```bash
export KVCACHED_BACKEND=ascend
python setup.py build_ext --inplace
export ASCEND_RT_VISIBLE_DEVICES=0
export KVCACHED_RUN_ASCEND_TESTS=1
python -m pytest -qs tests/test_ascend_vmm.py tests/test_ascend_vmm_failure.py
```

The failure test injects errors in a private subprocess. It checks that a
failed retirement preparation restores the previous mappings and data. If
one handle has already been released, abort must fail. Retrying the same
commit releases the remaining handles without refunding any page twice.

The graph test captures one addition using two private pages. It checks
replay after an aborted retirement, then after three retire, rebind and
rewrite cycles at the same address. The caller synchronizes before
retirement and never replays while an input is unbacked. This tests
address stability and data visibility.
An inference engine still has to track live requests, shared prefixes and
in-flight work for every storage used by its graphs.

For the optional device identity tests, expose two idle physical devices
and set `KVCACHED_RUN_ASCEND_MULTI_DEVICE_TESTS=1`. They check ledger keys
across visibility changes and restoration of the calling thread's device.
Multi-rank inference requires separate validation.

### Allocation and control interfaces

The vLLM allocation interface selects the current device and reads its memory
properties through the active PyTorch accelerator module. A worker is ready
only after its IPC thread binds the selected device. If initial startup fails,
the new pool is shut down. If a scheduler already owns that pool, a failed
promotion keeps the scheduler intact. Retry shutdown before initialization
if the first cleanup has not finished.

With `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, load the public `kvcached.vmm_ops`
or `kvcached.control` API before accessing native symbols. Both entrypoints
register the NPU backend as needed. A standalone control query does not select
a device or create a serving pool.

The tests below exercise allocation, retention of live data and the existing
runtime control contract with both per-layer and interleaved test layouts.
They use the same selected device and opt-in variables as above.

```bash
python -m pytest -q tests/test_ascend_vllm.py tests/test_page_allocator_resize.py
```

These checks do not install vLLM hooks. Engine integrations still have to
select layouts their kernels support and track ownership across scheduling,
prefix reuse, cancellation and graph replay. Use per-layer storage for the
default NPU attention path. Interleaved allocator tests alone cannot establish
compatibility with an attention kernel.
