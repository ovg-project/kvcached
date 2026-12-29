# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Exercise device selection and native import order without an accelerator."""

import importlib.util
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

# Load the dispatcher alone. kvcached.__init__ normally requires PyTorch.
_PACKAGE_DIR = Path(__file__).resolve().parents[1] / "kvcached"
_spec = importlib.util.spec_from_file_location("kvcached.device", _PACKAGE_DIR / "device.py")
assert _spec is not None and _spec.loader is not None
device = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(device)


class TestAscendDispatch(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(version=SimpleNamespace(cuda=None, hip=None),
                                     cuda=Mock(), ops=Mock())
        self.npu = Mock()
        self.npu.current_device.return_value = 3
        self.loads: list[str] = []

        def load_extension(name):
            if name != "_C":
                raise AttributeError(name)
            self.loads.append("_C")
            return Mock()

        def register_npu(name):
            self.loads.append(name)
            self.torch.npu = self.npu

        package = ModuleType("kvcached")
        vars(package)["__getattr__"] = load_extension
        modules = {"torch": self.torch, "kvcached": package, "kvcached.device": device,
                   "kvcached.utils": SimpleNamespace(DEFAULT_IPC_NAME="test")}
        module_patch = patch.dict(sys.modules, modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        sys.modules.pop("kvcached._C", None)
        loader_patch = patch.object(device, "importlib")
        self.loader = loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.loader.import_module.side_effect = register_npu

    def load_vmm(self):
        return runpy.run_path(str(_PACKAGE_DIR / "vmm_ops.py"))

    def test_autoload_disabled_and_implicit_ordinal(self):
        self.assertEqual(device.get_device_type(), "npu")
        self.loader.util.find_spec.assert_called_once_with("torch_npu")
        self.assertEqual(self.loads, [])
        vmm = self.load_vmm()
        self.assertEqual(self.loads, ["torch_npu", "_C"])
        vmm["init_kvcached"]("npu")
        self.npu.set_device.assert_called_once_with("npu:3")
        self.torch.ops.kvcached.init_kvcached.default.assert_called_once_with(
            "npu:3", 0, True, "test")

    def test_control_client_loads_backend_without_selecting_device(self):
        from tempfile import TemporaryDirectory

        control = _PACKAGE_DIR / "control.py"
        with patch.object(sys.modules["kvcached"], "prefix_cache_retention", Mock(), create=True):
            query = runpy.run_path(str(control))["get_instance_memory_limit"]
        self.assertEqual(self.loads, [])
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"KVCACHED_PHYSICAL_GROWTH_LOCK_DIR": tmp}):
            self.assertEqual(query("client")["status"], "unavailable")
        self.assertEqual(self.loads, ["torch_npu", "_C"])
        self.npu.current_device.assert_not_called()
        self.npu.set_device.assert_not_called()

    def test_missing_extension_does_not_register_ascend(self):
        # A source checkout can discover torch_npu even when _C is absent.
        self.loader.util.find_spec.side_effect = lambda name: object() if name == "torch_npu" else None
        package = sys.modules["kvcached"]
        with patch.dict(vars(package), {"__getattr__": Mock(side_effect=AttributeError)}):
            with self.assertRaises(ImportError):
                device.load_native_extension()
        self.assertEqual(self.loads, [])
        self.assertFalse(hasattr(self.torch, "npu"))

    def test_loaded_extension_does_not_register_ascend(self):
        loaded = Mock()
        with patch.dict(vars(sys.modules["kvcached"]), {"_C": loaded}):
            self.assertIs(device.load_native_extension(), loaded)
        self.assertEqual(self.loads, [])
        self.assertFalse(hasattr(self.torch, "npu"))

    def test_registered_npu_and_explicit_ordinal(self):
        self.torch.npu = self.npu
        self.load_vmm()["init_kvcached"]("npu:1")
        self.assertEqual(self.loads, ["_C"])
        self.loader.util.find_spec.assert_not_called()
        self.npu.current_device.assert_not_called()
        self.npu.set_device.assert_called_once_with("npu:1")

    def test_cuda_and_hip_ignore_installed_npu(self):
        for backend in ("cuda", "hip"):
            with self.subTest(backend=backend):
                self.torch.version = SimpleNamespace(**{backend: "12.0"})
                self.assertIs(device.get_device_module(), self.torch.cuda)
                self.load_vmm()
        self.assertEqual(self.loads, ["_C", "_C"])
        self.loader.util.find_spec.assert_not_called()

    def test_cpu_only_does_not_load_torch_npu(self):
        self.loader.util.find_spec.return_value = None
        self.assertIs(device.get_device_module(), self.torch.cuda)
        self.load_vmm()
        self.assertEqual(self.loads, ["_C"])
