"""Durable version head atomic replacement, SHA-256 sealing, crash points, and cross-platform locks."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

CRASH_POINTS = (
    "before_prepare",
    "after_prepare",
    "after_validation",
    "before_replace",
    "after_replace",
)

_WIN_LOCKS: dict[str, threading.RLock] = {}
_WIN_GUARD = threading.Lock()


@contextmanager
def exclusive_file_lock(lock_path: str | Path) -> Iterator[None]:
    """Cross-platform exclusive lock (fcntl.flock on POSIX, RLock on Windows)."""
    target = Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        key = str(target.resolve())
        with _WIN_GUARD:
            lock = _WIN_LOCKS.setdefault(key, threading.RLock())
        with lock:
            yield
    else:
        import fcntl

        with target.open("a+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def seal(payload: Any) -> dict[str, Any]:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"payload": payload, "sha256": hashlib.sha256(raw).hexdigest()}


def read_head(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if seal(value["payload"]) != value:
        raise ValueError("head checksum mismatch")
    return value["payload"]


def write_head(path: str | Path, payload: Any, crash_at: str | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=".head-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(seal(payload), stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        if crash_at == "before_replace":
            os._exit(71)
        os.replace(temp, target)
        if sys.platform != "win32":
            dir_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        if crash_at == "after_replace":
            os._exit(72)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
