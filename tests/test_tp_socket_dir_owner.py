# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""The TP worker socket directory must belong to the engine's own user.

The directory is /tmp/kvcached-tp-<ipc name>-<hash>, a predictable name. A
directory that already exists and belongs to another user, is writable by
others, or is a symlink must be refused rather than reused.

CPU-only: the compiled extension is stubbed if absent.
"""

import os
import shutil
import stat
import sys
import tempfile
import types

import pytest


def _install_fake_vmm_ops():
    """Only when the compiled extension is unavailable (CPU-only CI)."""
    fake = types.ModuleType("kvcached.vmm_ops")
    fake.kv_tensors_created = lambda *a, **kw: True  # type: ignore[attr-defined]
    fake.map_to_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake.unmap_from_kv_tensors = lambda *a, **kw: None  # type: ignore[attr-defined]
    sys.modules["kvcached.vmm_ops"] = fake


try:
    import kvcached.vmm_ops  # noqa: F401
except Exception:  # noqa: BLE001 - any import failure means no GPU build
    _install_fake_vmm_ops()

import kvcached.utils  # noqa: E402
from kvcached import tp_ipc_util  # noqa: E402
from kvcached.utils import get_tp_socket_dir  # noqa: E402

IPC_NAME = "owner-test"


@pytest.fixture
def socket_root(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(tp_ipc_util, "current_device_pci_bus_id", lambda: "0000:00:00.0")
    root = tempfile.mkdtemp(prefix="kvcached-test-",
                            dir="/tmp" if os.path.isdir("/tmp") else None)
    monkeypatch.setattr(kvcached.utils, "TP_SOCKET_DIR_ROOT", root)
    monkeypatch.setattr(tp_ipc_util, "SOCKET_DIR", get_tp_socket_dir(IPC_NAME))
    tp_ipc_util._listeners.clear()
    yield root
    tp_ipc_util.stop_worker_listener_threads()
    shutil.rmtree(root, ignore_errors=True)


def test_new_directory_is_private(socket_root):
    previous = os.umask(0)  # even umask 000 must give 0700
    try:
        tp_ipc_util.start_worker_listener_thread(0)
    finally:
        os.umask(previous)
    mode = stat.S_IMODE(os.lstat(tp_ipc_util.SOCKET_DIR).st_mode)
    assert mode == 0o700


def test_directory_owned_by_this_user_is_accepted(socket_root):
    os.mkdir(tp_ipc_util.SOCKET_DIR, 0o755)
    tp_ipc_util.start_worker_listener_thread(0)
    assert os.path.exists(tp_ipc_util.get_worker_socket_path(0))


def test_directory_owned_by_another_user_is_refused(socket_root, monkeypatch):
    os.mkdir(tp_ipc_util.SOCKET_DIR, 0o755)
    monkeypatch.setattr(os, "geteuid", lambda: os.lstat(tp_ipc_util.SOCKET_DIR).st_uid + 1)
    with pytest.raises(RuntimeError, match="Refusing to use"):
        tp_ipc_util.start_worker_listener_thread(0)
    assert not os.path.exists(tp_ipc_util.get_worker_socket_path(0))


def test_world_writable_directory_is_refused(socket_root):
    os.mkdir(tp_ipc_util.SOCKET_DIR)
    os.chmod(tp_ipc_util.SOCKET_DIR, 0o777)
    with pytest.raises(RuntimeError, match="Refusing to use"):
        tp_ipc_util.start_worker_listener_thread(0)
    assert not os.path.exists(tp_ipc_util.get_worker_socket_path(0))


def test_symlink_in_place_of_directory_is_refused(socket_root):
    target = os.path.join(socket_root, "elsewhere")
    os.mkdir(target, 0o700)
    os.symlink(target, tp_ipc_util.SOCKET_DIR)
    with pytest.raises(RuntimeError, match="Refusing to use"):
        tp_ipc_util.start_worker_listener_thread(0)
    assert os.listdir(target) == []


def test_stage_directory_does_not_recreate_missing_root(socket_root):
    previous = os.umask(0)
    try:
        with pytest.raises(FileNotFoundError):
            tp_ipc_util._ensure_private_socket_dir(
                os.path.join(tp_ipc_util.SOCKET_DIR, "pp1"))
    finally:
        os.umask(previous)
    assert not os.path.exists(tp_ipc_util.SOCKET_DIR)


def test_root_replaced_before_stage_directory_is_refused(socket_root, monkeypatch):
    ensure = tp_ipc_util._ensure_private_socket_dir
    stage = os.path.join(tp_ipc_util.SOCKET_DIR, "pp1")

    def root_replaced_in_between(path):
        if path == stage:
            # The empty root is removed and re-created writable by others.
            os.rmdir(tp_ipc_util.SOCKET_DIR)
            os.mkdir(tp_ipc_util.SOCKET_DIR)
            os.chmod(tp_ipc_util.SOCKET_DIR, 0o777)
        ensure(path)

    monkeypatch.setattr(tp_ipc_util, "_ensure_private_socket_dir", root_replaced_in_between)
    with pytest.raises(RuntimeError, match="Refusing to use"):
        tp_ipc_util.start_worker_listener_thread(0, pp_rank=1)
    assert not os.path.exists(tp_ipc_util.get_worker_socket_path(0, pp_rank=1))
