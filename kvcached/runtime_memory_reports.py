# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Local runtime reservation reports, independent of allocator control segments."""

from __future__ import annotations

import json
import math
import os
import stat
import time
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Iterator

from kvcached.observability import SCHEMA_VERSION as RESERVATION_VERSION, RuntimeReservationSnapshot
from kvcached.runtime_reservations import _device_key, _label
from kvcached.utils import get_kvcached_logger

SCHEMA_VERSION = "kvcached.runtime_memory_reports.v1"
FRESHNESS_TTL = 10.0
_DEFAULT_ROOT = Path(f"/dev/shm/kvcached-reports-{os.getuid()}")


def _valid_ipc_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_timestamp(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def _root() -> Path:
    return Path(os.environ.get("KVCACHED_RUNTIME_REPORT_ROOT", _DEFAULT_ROOT))


def _check_root(root: Path) -> None:
    # An explicit override is operator-managed. The shared /dev/shm parent is not.
    if root == _DEFAULT_ROOT:
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError(f"Unsafe runtime report directory: {root}")


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_root(path.parent)
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with stream:
            json.dump(data, stream)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _read(path: Path) -> dict[str, Any]:
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
            return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _read_process_start(pid: int) -> int | None:
    """Linux start ticks (field 22), or None for a missing or exited process."""
    try:
        # The parenthesized name can contain spaces and ')'.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        if fields[0] not in (b"Z", b"X"):
            return int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def _process_start(pid: int) -> int | None:
    # Unreadable identity means stale for discovery, but cannot authorize deletion.
    with suppress(OSError, ValueError, IndexError):
        return _read_process_start(pid)
    return None


@dataclass(frozen=True)
class Manifest:
    """One launch. Only the launcher publishes membership; each rank owns one file."""

    ipc_name: str
    generation: str
    created_at: float
    members: list[dict[str, Any]]
    pid: int
    pid_start: int | None
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def create(cls, ipc_name: str, *, tp_size: int, pp_size: int) -> Manifest:
        if not _valid_ipc_name(ipc_name):
            raise ValueError("ipc_name must be a nonempty string")
        if (type(tp_size) is not int or type(pp_size) is not int
                or tp_size < 1 or pp_size < 1):
            raise ValueError("tp_size and pp_size must be positive integers")
        members = [dict(report_id=uuid.uuid4().hex, tp_rank=tp, pp_stage=pp)
                   for pp in range(pp_size) for tp in range(tp_size)]
        pid = os.getpid()
        return cls(ipc_name, uuid.uuid4().hex, time.monotonic(), members, pid, _process_start(pid))

    def _path(self, member: dict[str, Any] | None = None) -> Path:
        if member is None:
            return _root() / f"manifest-{self.generation}.json"
        return _root() / f"report-{self.generation}-{member['report_id']}.json"

    def publish(self) -> None:
        _write(self._path(), asdict(self))
        # Independent launchers in one process group can share a default IPC name.
        for old in _manifests():
            if old.ipc_name == self.ipc_name and old._order < self._order:
                with suppress(OSError, ValueError, IndexError):
                    start = _read_process_start(old.pid)
                    if start is None or (old.pid_start is not None and start != old.pid_start):
                        old.cleanup()

    @property
    def _order(self) -> tuple[float, str]:
        return self.created_at, self.generation

    @property
    def _live(self) -> bool:
        return self.pid_start is not None and _process_start(self.pid) == self.pid_start

    def publish_worker(self, member: dict[str, Any], pci_bdf: str | None,
                       reservations: Iterable[RuntimeReservationSnapshot]) -> None:
        """A worker BDF identifies one device only. Never attach it to mixed-device rows."""
        if pci_bdf is not None and not isinstance(pci_bdf, str):
            raise ValueError("pci_bdf must be a string or None")
        manifest = self._path()
        if not manifest.exists():
            return
        pid = os.getpid()
        rows = [snapshot.to_dict() for snapshot in reservations]
        if len({row["device"] for row in rows}) > 1:
            pci_bdf = None
        _write(self._path(member), dict(
            **member, schema_version=SCHEMA_VERSION, ipc_name=self.ipc_name,
            generation=self.generation, pci_bdf=pci_bdf, pid=pid,
            pid_start=_process_start(pid), published_at=time.monotonic(), reservations=rows))
        # Retirement can race the atomic replacement of a worker's file.
        if not manifest.exists():
            self.cleanup(member)

    def cleanup(self, member: dict[str, Any] | None = None) -> None:
        """A worker removes only its report; the launcher retires its generation."""
        with suppress(OSError):
            _check_root(_root())
            items: list[dict[str, Any] | None] = [member]
            if member is None:
                items.extend(self.members)
            for item in items:
                with suppress(OSError):
                    self._path(item).unlink(missing_ok=True)

    def cleanup_on_exit(self) -> None:
        # Forked children may inherit the launcher's pending atexit hook.
        if self.pid == os.getpid():
            self.cleanup()


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _valid_manifest(data: dict[str, Any]) -> bool:
    members = data.get("members")
    if not (_valid_ipc_name(data.get("ipc_name")) and _valid_id(data.get("generation"))
            and _valid_timestamp(data.get("created_at"))
            and type(data.get("pid")) is int and data["pid"] > 0
            and (data.get("pid_start") is None or type(data["pid_start"]) is int)
            and isinstance(members, list) and members):
        return False
    for member in members:
        if (not isinstance(member, dict) or not _valid_id(member.get("report_id"))
                or not all(type(member.get(key)) is int and member[key] >= 0
                           for key in ("tp_rank", "pp_stage"))):
            return False
    return (len({item["report_id"] for item in members}) == len(members)
            == len({(item["tp_rank"], item["pp_stage"]) for item in members}))


def _reservation_devices(rows: Any) -> set[str] | None:
    """Return normalized devices, an empty set for fresh zero, or None for invalid rows."""
    if not isinstance(rows, list):
        return None
    keys = set()
    for row in rows:
        if (not isinstance(row, dict) or row.get("schema_version") != RESERVATION_VERSION
                or type(row.get("num_bytes")) is not int or row["num_bytes"] <= 0
                or type(row.get("owner_count")) is not int or row["owner_count"] <= 0):
            return None
        try:
            key = (_label(row["integration"], "integration"), _device_key(row["device"]),
                   _label(row["pool_name"], "pool_name"))
        except (KeyError, TypeError, ValueError):
            return None
        if key in keys:
            return None
        keys.add(key)
    return {key[1] for key in keys}


def _read_member(manifest: Manifest, member: dict[str, Any], ttl: float) -> dict[str, Any]:
    data = _read(manifest._path(member))
    devices = _reservation_devices(data.get("reservations"))
    if (data.get("generation") != manifest.generation or data.get("ipc_name") != manifest.ipc_name
            or type(data.get("tp_rank")) is not int or type(data.get("pp_stage")) is not int
            or any(data.get(key) != value for key, value in member.items())
            or (data.get("pci_bdf") is not None and not isinstance(data.get("pci_bdf"), str))
            or type(data.get("pid")) is not int or data["pid"] <= 0
            or not _valid_timestamp(data.get("published_at"))
            or data["published_at"] < manifest.created_at
            or devices is None):
        return dict(member, status="missing")
    now = time.monotonic()
    if (not now - ttl <= data["published_at"] <= now
            or type(data.get("pid_start")) is not int
            or _process_start(data["pid"]) != data["pid_start"]):
        return dict(member, status="stale")
    if len(devices) > 1:
        return dict(data, status="ambiguous", pci_bdf=None)
    return dict(data, status="fresh")


def _manifests() -> Iterator[Manifest]:
    root = _root()
    try:
        _check_root(root)
        for path in root.glob("manifest-*.json"):
            data = _read(path)
            if (not _valid_manifest(data) or data["created_at"] > time.monotonic()
                    or path.name != f"manifest-{data['generation']}.json"):
                continue
            yield Manifest(data["ipc_name"], data["generation"], data["created_at"],
                           data["members"], data["pid"], data.get("pid_start"))
    except FileNotFoundError:
        return
    except OSError as error:
        get_kvcached_logger().warning("Cannot scan runtime reports: %s", error)


def discover_runtime_reports(*, freshness_ttl: float = FRESHNESS_TTL) -> list[dict[str, Any]]:
    """Prefer the newest live launch per IPC name, or the newest stale one if all exited."""
    results = {}
    for manifest in sorted(_manifests(), key=lambda m: (m._live, m._order), reverse=True):
        name = manifest.ipc_name
        if name in results:
            continue
        members = [_read_member(manifest, member, freshness_ttl) for member in manifest.members]
        if not manifest._path().exists():  # Retired during this scan. Try its predecessor.
            continue
        states = {member["status"] for member in members}
        status = "complete"
        if "stale" in states or not manifest._live:
            status = "stale"
        elif states != {"fresh"}:
            status = "partial"
        total = None
        if status == "complete":
            total = sum(row["num_bytes"] for member in members for row in member["reservations"])
        results[name] = dict(ipc_name=name, generation=manifest.generation, status=status,
                             members=members, num_bytes=total)
    return [results[name] for name in sorted(results)]
