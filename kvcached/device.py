# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Lazy accelerator dispatch shared by the allocator and engine integrations."""

import importlib.util
import sys


def get_device_type() -> str:
    import torch

    version = getattr(torch, "version", None)
    if getattr(version, "cuda", None) or getattr(version, "hip", None):
        return "cuda"
    # TORCH_DEVICE_BACKEND_AUTOLOAD=0 leaves torch.npu unregistered. Detect
    # the package without importing it in scheduler or CLI processes.
    if hasattr(torch, "npu") or importlib.util.find_spec("torch_npu") is not None:
        return "npu"
    # CPU-only processes may still import scheduling/CLI code. Preserve the
    # existing CUDA module without initializing an accelerator context.
    return "cuda"


def get_device_module(device=None):
    import torch

    if device is None or isinstance(device, int):
        kind = get_device_type()
    else:
        kind = str(device).split(":", 1)[0]
        if kind == "hip":
            kind = "cuda"
    if kind == "npu" and not hasattr(torch, "npu"):
        importlib.import_module("torch_npu")
    if kind not in ("cuda", "npu"):
        raise ValueError(f"Unsupported accelerator device: {device}")
    return getattr(torch, kind)


def current_device_string() -> str:
    kind = get_device_type()
    return f"{kind}:{get_device_module(kind).current_device()}"


def load_native_extension():
    """Load the Ascend runtime before a native extension that needs it."""
    import torch

    import kvcached

    # CPU clients may import the Python API from a source tree without _C.
    # Registering torch_npu in that case changes SGLang's platform detection.
    if (not hasattr(torch, "npu") and "_C" not in vars(kvcached)
            and "kvcached._C" not in sys.modules and get_device_type() == "npu"
            and importlib.util.find_spec("kvcached._C") is not None):
        get_device_module("npu")
    from kvcached import _C  # type: ignore[attr-defined]

    return _C
