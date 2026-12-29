# Ascend VMM backend

Each worker allocates KV pages on its own NPU. Workers on the same device
can share a capacity ledger by using the same private lock directory.
They do not share KV contents or physical handles. The backend exposes the
allocator and the vLLM allocation API. It does not install serving-engine
hooks or enable peer access. The vLLM allocation API defaults to per-layer
storage on Ascend.

## Build from source

Use Linux and a VMM-capable Ascend device. The known working configuration
is Ascend 950DT with Python 3.11, PyTorch 2.10.0,
`torch_npu` 2.10.0.post4 and CANN 9.2.0. <!-- codespell:ignore -->

Install PyTorch 2.10 or later without CUDA or HIP and a compatible
`torch_npu` with the same major and minor version. The extension links to
the native `torch_npu` ABI, so rebuild it in the target environment.

Source the Ascend toolkit environment script. Check that `ASCEND_HOME_PATH`
points to the directory containing `include/acl/acl.h` and `lib64`. Run
this command from the repository root.

```bash
KVCACHED_BACKEND=ascend python -m pip install --no-build-isolation .
```

With `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, import `kvcached.vmm_ops` before
accessing native symbols. Control clients can call
`kvcached.control.get_instance_memory_limit()` directly. The query loads
the backend on demand.

## Memory contract

- Write only to private pages after their mappings commit. Inactive slots
  can alias the same writable placeholder, so a write to one can affect
  other slots.
- Before retiring a page, stop new accesses and wait for outstanding
  device work, including graph replays. Keep pages live while a request
  or a cached prefix still references them. Initialize the contents again
  after remapping.
- Abort a prepared unmap only before commit starts. A failed commit may
  have already released some handles. If a physical release fails, retry
  commit with the same transaction ID.
- If rollback leaves page ownership uncertain, stop using the pool and
  shut it down. Complete shutdown before finalizing the runtime. If the
  allocator cannot bind the pool device during shutdown, restore device
  access and retry shutdown.
