# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""MemInfo contention must neither stall page updates nor lose the last free."""

import fcntl
import select
import shutil
import struct
import subprocess
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME

    compiler = shutil.which("c++")
    toolkit = ROCM_HOME if torch.version.hip else CUDA_HOME
    if compiler is None or toolkit is None:
        pytest.skip("native tracker requires the extension build toolchain")
    assert compiler is not None and toolkit is not None
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path_factory.mktemp("native") / "meminfo-update"
    defines = (["-DKVCACHED_USE_HIP", "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1"]
               if torch.version.hip else ["-DKVCACHED_USE_CUDA"])
    subprocess.run([
        compiler, "-std=c++17", "-pthread", *defines,
        "-I" + str(Path(toolkit) / "include"), "-I" + str(root / "csrc/inc"),
        str(root / "tests/native/meminfo_update.cpp"), "-o", str(binary),
    ], check=True, timeout=120)
    return binary


@pytest.fixture
def tracker(tmp_path, driver):
    segment = tmp_path / "segment"
    with subprocess.Popen([driver, segment], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert _readline(proc, 30) == "ready"
            yield proc, segment
        finally:
            if proc.poll() is None:
                proc.kill()


def _readline(proc, timeout):
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    return proc.stdout.readline().strip() if ready else None


def _update(proc, used, prealloc):
    proc.stdin.write(f"{used} {prealloc}\n")
    proc.stdin.flush()
    assert _readline(proc, 5) == "updated"


def _read(segment):
    with segment.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        return struct.unpack("qqq", f.read(24))


@pytest.mark.parametrize("lock", [fcntl.LOCK_SH, fcntl.LOCK_EX])
def test_busy_update_converges_without_another_allocation(tracker, lock):
    proc, segment = tracker
    _update(proc, 1, 2)
    assert _read(segment) == (4096, 1, 2)

    with segment.open("r+b", buffering=0) as f:
        fcntl.flock(f, lock)
        _update(proc, 3, 4)
        _update(proc, 0, 0)
        assert struct.unpack("qqq", f.read(24)) == (4096, 1, 2)
        if lock == fcntl.LOCK_EX:
            # A concurrent limit change must survive the deferred report.
            f.seek(0)
            f.write(struct.pack("q", 2048))

    expected = (2048 if lock == fcntl.LOCK_EX else 4096, 0, 0)
    deadline = time.monotonic() + 3
    while _read(segment) != expected and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _read(segment) == expected


def test_exit_does_not_wait_for_reader(tracker):
    proc, segment = tracker
    with segment.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        _update(proc, 3, 4)
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0


def test_retry_cannot_overwrite_a_replacement_segment(tracker):
    proc, segment = tracker
    with segment.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        _update(proc, 3, 4)
        segment.unlink()
        segment.write_bytes(struct.pack("qqq", 8192, 7, 8))
    proc.stdin.close()
    assert proc.wait(timeout=5) == 0
    assert _read(segment) == (8192, 7, 8)
