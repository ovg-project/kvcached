# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""update_memory_usage must not wait while another process holds the
MemInfo segment's lock: it runs on every page allocation and free."""

import fcntl
import os
import select
import shutil
import struct
import subprocess

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def tracker(tmp_path):
    from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME

    compiler = shutil.which("c++")
    toolkit = ROCM_HOME if torch.version.hip else CUDA_HOME
    if compiler is None or toolkit is None:
        pytest.skip("native tracker requires the extension build toolchain")
    assert compiler is not None and toolkit is not None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    binary = str(tmp_path / "meminfo-update")
    subprocess.run([
        compiler, "-std=c++17", "-pthread",
        "-DKVCACHED_USE_ROCM" if torch.version.hip else "-DKVCACHED_USE_CUDA",
        "-I" + os.path.join(toolkit, "include"),
        "-I" + os.path.join(root, "csrc/inc"),
        os.path.join(root, "tests/native/meminfo_update.cpp"), "-o", binary,
    ], check=True, timeout=120)
    segment = str(tmp_path / "segment")
    proc = subprocess.Popen([binary, segment], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    assert _readline(proc, 30) == "ready"
    yield proc, segment
    proc.kill()
    proc.wait()


def _readline(proc, timeout):
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    return proc.stdout.readline().strip() if ready else None


def _update(proc, used, prealloc, timeout=5):
    proc.stdin.write(f"{used} {prealloc}\n")
    proc.stdin.flush()
    return _readline(proc, timeout)


def _read(segment):
    with open(segment, "rb") as f:
        return struct.unpack("qqq", f.read(24))


@pytest.mark.parametrize("lock", [fcntl.LOCK_SH, fcntl.LOCK_EX])
def test_update_does_not_wait_for_a_held_lock(tracker, lock):
    proc, segment = tracker
    assert _update(proc, 1, 2) == "updated"
    assert _read(segment) == (4096, 1, 2)

    fd = os.open(segment, os.O_RDONLY)
    try:
        fcntl.flock(fd, lock)
        # Skipped while the lock is held, but returns promptly.
        assert _update(proc, 3, 4) == "updated"
        assert _read(segment) == (4096, 1, 2)
    finally:
        os.close(fd)

    assert _update(proc, 5, 6) == "updated"
    assert _read(segment) == (4096, 5, 6)
