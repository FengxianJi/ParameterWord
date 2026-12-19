"""Unified Audit Log receiving Validation Plane Rejects and Control Plane Commit Logs."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from ..shared.schemas import AuditEntry


class AuditLog:
    """Thread-safe append-only audit log with optional JSONL persistence."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: list[AuditEntry] = []
        if self.path is not None and self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.path is not None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                self._entries.append(AuditEntry(**raw))
            except Exception:
                continue

    def _append(self, entry: AuditEntry) -> AuditEntry:
        with self._lock:
            self._entries.append(entry)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
                    stream.flush()
        return entry

    def record_reject(
        self,
        *,
        operation: str,
        unit_id: str | None = None,
        block_id: str | None = None,
        txn_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Record a Validation Plane gate rejection."""
        return self._append(
            AuditEntry(
                timestamp=time.time(),
                plane="validation_plane",
                category="reject",
                operation=operation,
                status="aborted",
                unit_id=unit_id,
                block_id=block_id,
                txn_id=txn_id,
                detail=dict(detail or {}),
            )
        )

    def record_commit(
        self,
        *,
        operation: str,
        version_id: str | None,
        unit_id: str | None = None,
        block_id: str | None = None,
        parent_block_id: str | None = None,
        txn_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Record a Control Plane atomic commit."""
        return self._append(
            AuditEntry(
                timestamp=time.time(),
                plane="control_plane",
                category="commit",
                operation=operation,
                status="committed",
                unit_id=unit_id,
                block_id=block_id,
                parent_block_id=parent_block_id,
                version_id=version_id,
                txn_id=txn_id,
                detail=dict(detail or {}),
            )
        )

    def record_governance(
        self,
        *,
        operation: str,
        status: str,
        version_id: str | None = None,
        unit_id: str | None = None,
        txn_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Record Control Plane governance actions (deactivate, rollback, crash_recovery, conflict)."""
        return self._append(
            AuditEntry(
                timestamp=time.time(),
                plane="control_plane",
                category="governance",
                operation=operation,
                status=status,
                unit_id=unit_id,
                version_id=version_id,
                txn_id=txn_id,
                detail=dict(detail or {}),
            )
        )

    @property
    def entries(self) -> list[AuditEntry]:
        with self._lock:
            return list(self._entries)

    def export_dicts(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.entries]
