"""CoW Catalog & Version Head — core state machine of the Control Plane.

Unifies ``PersistentBlockCatalog``, ``WorkflowBlockCatalog``, ``TxnDurableWorkspace``,
and ``TxnKVWorkspace`` into a single clean, crash-atomic CoW catalog that emits:
1. ``Commit Log`` to ``AuditLog``
2. Read-only ``Active / Pinned Mapping (M_g / M_v)`` to ``Parameter Plane``
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from ..audit.audit_log import AuditLog
from ..shared.schemas import CatalogSnapshot, MappingSnapshot
from ..shared.text_utils import content_hash, digest
from .head_storage import CRASH_POINTS, exclusive_file_lock, read_head, write_head


class CatalogConflictError(RuntimeError):
    """Raised on stale expected_version or txn_id payload collision."""


class CatalogIntegrityError(RuntimeError):
    """Raised on catalog or block integrity mismatch."""


class CoWCatalog:
    """Durable Copy-on-Write versioned catalog with atomic head replacement."""

    SCHEMA = "parameterword.cow-catalog.v2"

    def __init__(
        self,
        root: str | Path,
        *,
        workspace_id: str,
        carrier: str,
        model_namespace: str,
        model_fingerprint: str,
        audit_log: AuditLog | None = None,
    ) -> None:
        if carrier not in ("lora", "kv"):
            raise ValueError(f"unsupported carrier: {carrier}")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.head_path = self.root / "head.json"
        self.lock_path = self.root / "writer.lock"
        self.staging_lock_path = self.root / "ordered-staging.lock"
        self.workspace_id = workspace_id
        self.carrier = carrier
        self.model_namespace = model_namespace
        self.model_fingerprint = model_fingerprint
        self.audit_log = audit_log or AuditLog(self.root / "audit_log.jsonl")
        self._state: dict[str, Any] = {}
        with exclusive_file_lock(self.lock_path):
            if not self.head_path.exists():
                self._state = self._empty_state()
                write_head(self.head_path, self._state)
            self.reload()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "workspace_id": self.workspace_id,
            "carrier": self.carrier,
            "model_namespace": self.model_namespace,
            "model_fingerprint": self.model_fingerprint,
            "generation": 0,
            "head": "v0",
            "versions": {
                "v0": {
                    "version_id": "v0",
                    "parent": None,
                    "operation": "create",
                    "mapping": {},
                    "units": {},
                    "created_at": time.time(),
                }
            },
            "documents": {},
            "units": {},
            "blocks": {},
            "transactions": {},
        }

    def reload(self) -> CoWCatalog:
        state = read_head(self.head_path)
        expected = {
            "schema": self.SCHEMA,
            "workspace_id": self.workspace_id,
            "carrier": self.carrier,
            "model_namespace": self.model_namespace,
            "model_fingerprint": self.model_fingerprint,
        }
        for k, v in expected.items():
            if state.get(k) != v:
                raise CatalogIntegrityError(f"catalog identity mismatch on {k}")
        if state["head"] not in state["versions"]:
            raise CatalogIntegrityError("head version missing from versions table")
        self._state = state
        return self

    @property
    def head(self) -> str:
        return str(self._state["head"])

    @property
    def generation(self) -> int:
        return int(self._state["generation"])

    def active_mapping(self) -> MappingSnapshot:
        """Emit read-only Active Mapping (M_g) for Parameter Plane."""
        return self.pinned_mapping(self.head, is_pinned=False)

    def pinned_mapping(self, version_id: str, *, is_pinned: bool = True) -> MappingSnapshot:
        """Emit read-only Pinned Mapping (M_v) without mutating version head."""
        if version_id not in self._state["versions"]:
            raise KeyError(f"unknown version: {version_id}")
        ver_entry = self._state["versions"][version_id]
        mapping = dict(ver_entry["mapping"])
        units = ver_entry.get("units")
        return MappingSnapshot(
            version_id=version_id,
            generation=self.generation,
            is_pinned=is_pinned,
            unit_to_block=mapping,
            units=copy.deepcopy(units if units is not None else self._state["units"]),
            documents=copy.deepcopy(self._state["documents"]),
        )

    def visible_bindings(self) -> dict[str, str]:
        return dict(self._state["versions"][self.head]["mapping"])

    def snapshot(self) -> CatalogSnapshot:
        return CatalogSnapshot(
            workspace_id=self.workspace_id,
            carrier=self.carrier,
            model_namespace=self.model_namespace,
            model_fingerprint=self.model_fingerprint,
            generation=self.generation,
            head_version_id=self.head,
            active_mapping=self.visible_bindings(),
            versions=copy.deepcopy(self._state["versions"]),
        )

    def referenced_block_ids(self) -> set[str]:
        refs: set[str] = set()
        for ver in self._state["versions"].values():
            refs.update(ver["mapping"].values())
        return refs

    def _check_txn_and_version(
        self,
        operation: str,
        payload_digest: str,
        *,
        txn_id: str | None,
        expected_version: str | None,
    ) -> str | None:
        if expected_version is not None and expected_version != self.head:
            self.audit_log.record_governance(
                operation=operation,
                status="conflict",
                version_id=self.head,
                txn_id=txn_id,
                detail={"expected_version": expected_version, "actual_head": self.head},
            )
            raise CatalogConflictError(
                f"expected version {expected_version!r} but head is {self.head!r}"
            )
        if txn_id:
            hit = self._state["transactions"].get(txn_id)
            if hit is not None:
                if hit["payload"] != payload_digest or hit["operation"] != operation:
                    self.audit_log.record_governance(
                        operation=operation,
                        status="conflict",
                        version_id=self.head,
                        txn_id=txn_id,
                        detail={"reason": "txn_id_payload_mismatch"},
                    )
                    raise CatalogConflictError(
                        f"txn {txn_id!r} already used with a different payload"
                    )
                return str(hit["version"])
        return None

    def _commit_new_version(
        self,
        candidate: dict[str, Any],
        *,
        operation: str,
        new_mapping: dict[str, str],
        txn_id: str | None,
        payload_digest: str,
        unit_id: str | None = None,
        block_id: str | None = None,
        parent_block_id: str | None = None,
        crash_at: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> str:
        if crash_at is not None and crash_at not in CRASH_POINTS:
            raise ValueError(f"unknown crash point: {crash_at}")
        candidate["generation"] += 1
        version_id = f"v{candidate['generation']}"
        candidate["versions"][version_id] = {
            "version_id": version_id,
            "parent": candidate["head"],
            "operation": operation,
            "mapping": dict(new_mapping),
            "units": copy.deepcopy(candidate["units"]),
            "created_at": time.time(),
        }
        candidate["head"] = version_id
        if txn_id:
            candidate["transactions"][txn_id] = {
                "version": version_id,
                "payload": payload_digest,
                "operation": operation,
            }
        write_head(self.head_path, candidate, crash_at=crash_at)
        self._state = candidate
        self.audit_log.record_commit(
            operation=operation,
            version_id=version_id,
            unit_id=unit_id,
            block_id=block_id,
            parent_block_id=parent_block_id,
            txn_id=txn_id,
            detail=detail,
        )
        return version_id

    def commit_add(
        self,
        *,
        doc_id: str,
        unit_id: str,
        content: str,
        block_id: str,
        block_meta: dict[str, Any],
        unit_meta: dict[str, Any] | None = None,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        with exclusive_file_lock(self.lock_path):
            self.reload()
            p_digest = digest(["add", doc_id, unit_id, content, block_id])
            replayed = self._check_txn_and_version(
                "add", p_digest, txn_id=txn_id, expected_version=expected_version
            )
            if replayed is not None:
                return replayed
            mapping = self.visible_bindings()
            if unit_id in mapping:
                raise CatalogConflictError(f"unit already active: {unit_id}")
            candidate = copy.deepcopy(self._state)
            candidate["documents"].setdefault(doc_id, {"doc_id": doc_id, "namespace": (unit_meta or {}).get("namespace", "default")})
            unit_record = dict(unit_meta or {})
            unit_record.update({"unit_id": unit_id, "doc_id": doc_id, "content": content, "content_hash": content_hash(content)})
            candidate["units"][unit_id] = unit_record
            candidate["blocks"][block_id] = dict(block_meta)
            mapping[unit_id] = block_id
            return self._commit_new_version(
                candidate,
                operation="add",
                new_mapping=mapping,
                txn_id=txn_id,
                payload_digest=p_digest,
                unit_id=unit_id,
                block_id=block_id,
                crash_at=crash_at,
            )

    def commit_update(
        self,
        *,
        unit_id: str,
        content: str,
        block_id: str,
        block_meta: dict[str, Any],
        unit_meta: dict[str, Any] | None = None,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        with exclusive_file_lock(self.lock_path):
            self.reload()
            p_digest = digest(["update", unit_id, content, block_id])
            replayed = self._check_txn_and_version(
                "update", p_digest, txn_id=txn_id, expected_version=expected_version
            )
            if replayed is not None:
                return replayed
            mapping = self.visible_bindings()
            if unit_id not in mapping:
                raise KeyError(f"unit is not active: {unit_id}")
            parent_block_id = mapping[unit_id]
            candidate = copy.deepcopy(self._state)
            doc_id = candidate["units"][unit_id]["doc_id"]
            unit_record = dict(candidate["units"][unit_id])
            if unit_meta:
                unit_record.update(unit_meta)
            unit_record.update({"unit_id": unit_id, "doc_id": doc_id, "content": content, "content_hash": content_hash(content)})
            candidate["units"][unit_id] = unit_record
            candidate["blocks"][block_id] = dict(block_meta)
            candidate.setdefault("lineage", {})[block_id] = parent_block_id
            mapping[unit_id] = block_id
            return self._commit_new_version(
                candidate,
                operation="update",
                new_mapping=mapping,
                txn_id=txn_id,
                payload_digest=p_digest,
                unit_id=unit_id,
                block_id=block_id,
                parent_block_id=parent_block_id,
                crash_at=crash_at,
            )

    def commit_deactivate(
        self,
        *,
        unit_id: str,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        with exclusive_file_lock(self.lock_path):
            self.reload()
            p_digest = digest(["deactivate", unit_id])
            replayed = self._check_txn_and_version(
                "deactivate", p_digest, txn_id=txn_id, expected_version=expected_version
            )
            if replayed is not None:
                return replayed
            mapping = self.visible_bindings()
            if unit_id not in mapping:
                raise KeyError(f"unit is not active: {unit_id}")
            deactivated_block = mapping.pop(unit_id)
            candidate = copy.deepcopy(self._state)
            return self._commit_new_version(
                candidate,
                operation="deactivate",
                new_mapping=mapping,
                txn_id=txn_id,
                payload_digest=p_digest,
                unit_id=unit_id,
                block_id=deactivated_block,
                crash_at=crash_at,
            )

    def ordered_edit_version(self, txn_id: str, payload_digest: str) -> str | None:
        self.reload()
        return self._check_txn_and_version(
            "ordered_edit", payload_digest, txn_id=txn_id, expected_version=None
        )

    def commit_ordered_edit(
        self,
        *,
        doc_id: str,
        units: list[dict[str, Any]],
        new_blocks: dict[str, dict[str, Any]],
        expected_version: str,
        txn_id: str,
        payload_digest: str,
        edit: str,
        crash_at: str | None = None,
    ) -> str:
        """Atomically replace one document's ordered bindings after candidate validation."""
        with exclusive_file_lock(self.lock_path):
            replay = self.ordered_edit_version(txn_id, payload_digest)
            if replay is not None:
                return replay
            self._check_txn_and_version(
                "ordered_edit", payload_digest, txn_id=None, expected_version=expected_version
            )
            mapping = self.visible_bindings()
            candidate = copy.deepcopy(self._state)
            old_bindings = {
                unit_id: block_id for unit_id, block_id in mapping.items()
                if candidate["units"][unit_id]["doc_id"] == doc_id
            }
            for unit_id in old_bindings:
                if "block_role" not in candidate["units"][unit_id]:
                    raise CatalogConflictError(f"document has unmanaged units: {doc_id}")
                del mapping[unit_id]
            if candidate["blocks"].keys() & new_blocks.keys():
                raise CatalogConflictError("new block ID already exists")
            if not new_blocks.keys() <= {unit["block_id"] for unit in units}:
                raise CatalogIntegrityError("unbound new block")
            candidate["blocks"].update(new_blocks)
            candidate["documents"].setdefault(doc_id, {"doc_id": doc_id, "namespace": "default"})
            seen: set[str] = set()
            for unit in units:
                record = dict(unit)
                block_id = record.pop("block_id")
                unit_id = record["unit_id"]
                previous = candidate["units"].get(unit_id)
                if unit_id in seen or (previous and previous["doc_id"] != doc_id):
                    raise CatalogConflictError(f"invalid document ownership: {unit_id}")
                seen.add(unit_id)
                block = candidate["blocks"].get(block_id)
                checksum = content_hash(record["content"])
                metadata = block.get("metadata", {}) if block else {}
                if (metadata.get("unit_id") != unit_id or metadata.get("doc_id") != doc_id
                        or metadata.get("content_hash") != checksum):
                    raise CatalogIntegrityError(f"invalid block ownership: {block_id}")
                record.update(doc_id=doc_id, content_hash=checksum)
                candidate["units"][unit_id] = record
                mapping[unit_id] = block_id
                if block_id in new_blocks and (parent := block.get("parent_block_id")):
                    candidate.setdefault("lineage", {})[block_id] = parent
            return self._commit_new_version(
                candidate,
                operation="ordered_edit",
                new_mapping=mapping,
                txn_id=txn_id,
                payload_digest=payload_digest,
                detail={"edit": edit, "doc_id": doc_id, "written": list(new_blocks),
                        "retired": sorted(set(old_bindings.values()) - set(mapping.values()))},
                crash_at=crash_at,
            )

    def commit_rollback(
        self,
        *,
        target_version_id: str,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        with exclusive_file_lock(self.lock_path):
            self.reload()
            p_digest = digest(["rollback", target_version_id])
            replayed = self._check_txn_and_version(
                "rollback", p_digest, txn_id=txn_id, expected_version=expected_version
            )
            if replayed is not None:
                return replayed
            if target_version_id not in self._state["versions"]:
                raise KeyError(f"unknown historical version: {target_version_id}")
            target_ver = self._state["versions"][target_version_id]
            target_mapping = dict(target_ver["mapping"])
            candidate = copy.deepcopy(self._state)
            if "units" in target_ver:
                candidate["units"] = copy.deepcopy(target_ver["units"])
            return self._commit_new_version(
                candidate,
                operation="rollback",
                new_mapping=target_mapping,
                txn_id=txn_id,
                payload_digest=p_digest,
                crash_at=crash_at,
                detail={"target_version_id": target_version_id},
            )
