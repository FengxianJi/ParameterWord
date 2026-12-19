"""Top-level ParameterWordEngine exposing the 7 Lifecycle Operations.

Routing of the 7 operations across the three planes:
- 1 Write / 3 Local Update   -> Validation Plane -> (Pass) Control Plane / (Reject) Audit Log
- 4 Deactivate / 6 Rollback / 7 Crash Recovery -> Control Plane -> Audit Log (Commit Log)
- 2 Read / 5 Version Switch  -> Control Plane (M_g / M_v) -> Parameter Plane -> Block Store & Backbone
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from ..audit.audit_log import AuditLog
from ..backbone.lora_runtime import BlockedLoRALinear
from ..backbone.multiblock_runtime import MultiBlockRuntime
from ..block_store.kv_store import KVBlockStore
from ..block_store.lora_store import LoRABlockStore
from ..control_plane.cow_catalog import CoWCatalog
from ..control_plane.document_compiler import DocumentCompiler
from ..control_plane.recovery import recover_workspace
from ..parameter_plane.executor import ParameterPlaneExecutor
from ..parameter_plane.router import HybridCatalogRouter
from ..shared.schemas import GateDecision, MappingSnapshot, RouteDecision, RouteRequest
from ..validation_plane.gating import PreCommitGate, TensorValidationError

GeneratorFn = Callable[[str, str | None, dict[str, Any]], str]


class ParameterWordEngine:
    """Three-plane lifecycle orchestrator for LoRA or KV carriers."""

    DEFAULT_LAYER = "parameterword.demo.q_proj"

    def __init__(
        self,
        root: str | Path,
        *,
        workspace_id: str = "parameterword-default",
        carrier: str = "lora",
        model_namespace: str = "parameterword-workflow",
        model_fingerprint: str = "sha256:parameterword-offline-lifecycle-backend-v1",
        lora_runtime: MultiBlockRuntime | None = None,
        generator: GeneratorFn | None = None,
        gate_mode: str = "full_gate",
        router_threshold: float = 0.0,
        router_margin_threshold: float = 0.0,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.carrier = carrier
        self.model_namespace = model_namespace
        self.model_fingerprint = model_fingerprint

        # Bottom infrastructure
        self.audit_log = AuditLog(self.root / "audit_log.jsonl")
        if carrier == "lora":
            self.block_store: LoRABlockStore | KVBlockStore = LoRABlockStore(self.root / "blocks")
            if lora_runtime is None:
                base = nn.Linear(4, 4, bias=False)
                base.weight.data.zero_()
                lora_runtime = MultiBlockRuntime({self.DEFAULT_LAYER: BlockedLoRALinear(base)})
            self.lora_runtime: MultiBlockRuntime | None = lora_runtime
        else:
            self.block_store = KVBlockStore(self.root)
            self.lora_runtime = None

        # Three Planes
        self.compiler = DocumentCompiler()
        self.validation_gate = PreCommitGate(self.audit_log, default_mode=gate_mode)
        self.control_plane = CoWCatalog(
            self.root / "catalog",
            workspace_id=workspace_id,
            carrier=carrier,
            model_namespace=model_namespace,
            model_fingerprint=model_fingerprint,
            audit_log=self.audit_log,
        )
        self.router = HybridCatalogRouter(
            threshold=router_threshold,
            margin_threshold=router_margin_threshold,
        )
        self.parameter_plane = ParameterPlaneExecutor(
            router=self.router,
            lora_runtime=self.lora_runtime,
        )
        self.generator: GeneratorFn = generator or self._default_metadata_generator
        self._seq = 0
        self._restore_installed_blocks()

    @staticmethod
    def _default_metadata_generator(query: str, block_id: str | None, unit_meta: dict[str, Any]) -> str:
        if block_id is None:
            return ""
        return str(unit_meta.get("answer") or unit_meta.get("content") or "")

    @staticmethod
    def deterministic_lora_tensors(seed_payload: dict[str, Any], layer: str | None = None) -> tuple[dict[str, torch.Tensor], float]:
        target_layer = layer or ParameterWordEngine.DEFAULT_LAYER
        encoded = json.dumps(seed_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        seed = int(hashlib.sha256(encoded).hexdigest()[:16], 16) % (2**63 - 1)
        gen = torch.Generator().manual_seed(seed)
        return (
            {
                f"{target_layer}.lora_A": torch.randn(2, 4, generator=gen) * 0.01,
                f"{target_layer}.lora_B": torch.randn(4, 2, generator=gen) * 0.01,
            },
            4.0,
        )

    def _next_block_id(self, unit_id: str) -> str:
        self._seq += 1
        return f"{self.control_plane.workspace_id}:{unit_id}:block:{self._seq:08d}"

    def _restore_installed_blocks(self) -> None:
        if self.carrier != "lora" or self.lora_runtime is None:
            return
        assert isinstance(self.block_store, LoRABlockStore)
        for bid in sorted(self.control_plane.referenced_block_ids()):
            if bid not in self.lora_runtime.installed_blocks and self.block_store.contains(bid):
                manifest = self.block_store.manifest(bid)
                tensors = self.block_store.load(bid)
                self.lora_runtime.install(bid, tensors, alpha=float(manifest.alpha or 1.0))

    # ------------------------------------------------------------------
    # 1. Write (Orange -> Validation Plane -> Control Plane / Audit Log)
    # ------------------------------------------------------------------
    def write(
        self,
        *,
        doc_id: str,
        unit_id: str,
        content: str,
        tensors: dict[str, torch.Tensor] | torch.Tensor | None = None,
        alpha: float = 4.0,
        unit_meta: dict[str, Any] | None = None,
        block_id: str | None = None,
        txn_id: str | None = None,
        expected_version: str | None = None,
        gate_mode: str | None = None,
        behavioral_gate: Callable[[], dict[str, Any]] | None = None,
        crash_at: str | None = None,
    ) -> tuple[str, str, GateDecision]:
        """Lifecycle Op 1 (Write): stage block -> Validation Plane gate -> Control Plane CoW commit."""
        bid, block_meta = self._stage_block(
            doc_id=doc_id,
            unit_id=unit_id,
            content=content,
            tensors=tensors,
            alpha=alpha,
            parent_block_id=None,
            block_id=block_id,
            unit_meta=unit_meta,
        )
        decision = self.validation_gate.evaluate(
            operation="write",
            unit_id=unit_id,
            block_id=bid,
            txn_id=txn_id,
            gate_mode=gate_mode,
            behavioral_gate=behavioral_gate,
        )
        if not decision.passed:
            self._discard_staged(bid)
            raise TensorValidationError(f"write rejected by validation gate: {decision.reasons}")

        version_id = self.control_plane.commit_add(
            doc_id=doc_id,
            unit_id=unit_id,
            content=content,
            block_id=bid,
            block_meta=block_meta,
            unit_meta=unit_meta,
            txn_id=txn_id,
            expected_version=expected_version,
            crash_at=crash_at,
        )
        if self.carrier == "lora" and isinstance(self.block_store, LoRABlockStore):
            self.block_store.set_state(bid, "active")
        return version_id, bid, decision

    # ------------------------------------------------------------------
    # 2. Read (Purple -> Control Plane M_g -> Parameter Plane -> Backbone)
    # ------------------------------------------------------------------
    def read(
        self,
        query: str = "",
        *,
        unit_id: str | None = None,
        doc_id: str | None = None,
        entity_id: str | None = None,
        attribute: str | None = None,
        namespace: str | None = None,
        version_id: str | None = None,
    ) -> dict[str, Any]:
        """Lifecycle Op 2 (Read): fetch M_g (or M_v) -> Route (|A(q)| <= 1) -> Activate & Restore."""
        mapping: MappingSnapshot = (
            self.control_plane.pinned_mapping(version_id)
            if version_id is not None
            else self.control_plane.active_mapping()
        )
        req = RouteRequest(
            query=query,
            unit_id=unit_id,
            doc_id=doc_id,
            entity_id=entity_id,
            attribute=attribute,
            namespace=namespace,
        )
        with self.parameter_plane.activate_routed(mapping, req) as decision:
            bid = decision.block_ids[0] if decision.block_ids else None
            matched_unit = {}
            if bid is not None:
                for uid, mapped_bid in mapping.unit_to_block.items():
                    if mapped_bid == bid:
                        matched_unit = mapping.units.get(uid, {})
                        break
            answer = self.generator(query, bid, matched_unit)
        return {
            "answer": answer,
            "version_id": mapping.version_id,
            "is_pinned": mapping.is_pinned,
            "route": decision.to_dict(),
        }

    # ------------------------------------------------------------------
    # 3. Local Update (Orange -> Validation Plane -> Control Plane / Audit Log)
    # ------------------------------------------------------------------
    def local_update(
        self,
        *,
        unit_id: str,
        content: str,
        tensors: dict[str, torch.Tensor] | torch.Tensor | None = None,
        alpha: float = 4.0,
        unit_meta: dict[str, Any] | None = None,
        block_id: str | None = None,
        txn_id: str | None = None,
        expected_version: str | None = None,
        gate_mode: str | None = None,
        behavioral_gate: Callable[[], dict[str, Any]] | None = None,
        crash_at: str | None = None,
    ) -> tuple[str, str, GateDecision]:
        """Lifecycle Op 3 (Local Update): CoW stage from parent -> Validation Plane -> Control Plane."""
        active = self.control_plane.visible_bindings()
        if unit_id not in active:
            raise KeyError(f"unit is not active: {unit_id}")
        parent_block_id = active[unit_id]
        doc_id = self.control_plane.active_mapping().units[unit_id]["doc_id"]

        bid, block_meta = self._stage_block(
            doc_id=doc_id,
            unit_id=unit_id,
            content=content,
            tensors=tensors,
            alpha=alpha,
            parent_block_id=parent_block_id,
            block_id=block_id,
            unit_meta=unit_meta,
        )
        decision = self.validation_gate.evaluate(
            operation="local_update",
            unit_id=unit_id,
            block_id=bid,
            txn_id=txn_id,
            gate_mode=gate_mode,
            behavioral_gate=behavioral_gate,
        )
        if not decision.passed:
            self._discard_staged(bid)
            raise TensorValidationError(f"local_update rejected by validation gate: {decision.reasons}")

        version_id = self.control_plane.commit_update(
            unit_id=unit_id,
            content=content,
            block_id=bid,
            block_meta=block_meta,
            unit_meta=unit_meta,
            txn_id=txn_id,
            expected_version=expected_version,
            crash_at=crash_at,
        )
        if self.carrier == "lora" and isinstance(self.block_store, LoRABlockStore):
            self.block_store.set_state(bid, "active")
            self.block_store.set_state(parent_block_id, "inactive")
        return version_id, bid, decision

    # ------------------------------------------------------------------
    # 4. Deactivate (Blue -> Control Plane -> Audit Log)
    # ------------------------------------------------------------------
    def deactivate(
        self,
        unit_id: str,
        *,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        """Lifecycle Op 4 (Deactivate): remove unit from new active mapping while keeping history."""
        active = self.control_plane.visible_bindings()
        old_bid = active.get(unit_id)
        version_id = self.control_plane.commit_deactivate(
            unit_id=unit_id,
            txn_id=txn_id,
            expected_version=expected_version,
            crash_at=crash_at,
        )
        if old_bid and self.carrier == "lora" and isinstance(self.block_store, LoRABlockStore):
            self.block_store.set_state(old_bid, "inactive")
        return version_id

    # ------------------------------------------------------------------
    # 5. Version Switch (Purple -> Control Plane M_v -> Parameter Plane)
    # ------------------------------------------------------------------
    def version_switch(
        self,
        version_id: str,
        *,
        query: str = "",
        unit_id: str | None = None,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Lifecycle Op 5 (Version Switch): read-only pinned mapping M_v without mutating head."""
        return self.read(query=query, unit_id=unit_id, doc_id=doc_id, version_id=version_id)

    # ------------------------------------------------------------------
    # 6. Rollback (Blue -> Control Plane -> Audit Log)
    # ------------------------------------------------------------------
    def rollback(
        self,
        target_version_id: str,
        *,
        txn_id: str | None = None,
        expected_version: str | None = None,
        crash_at: str | None = None,
    ) -> str:
        """Lifecycle Op 6 (Rollback): verify historical blocks -> commit forward version head."""
        target_snap = self.control_plane.pinned_mapping(target_version_id)
        if self.carrier == "lora" and isinstance(self.block_store, LoRABlockStore):
            for bid in target_snap.block_ids:
                self.block_store.verify(bid)
        return self.control_plane.commit_rollback(
            target_version_id=target_version_id,
            txn_id=txn_id,
            expected_version=expected_version,
            crash_at=crash_at,
        )

    # ------------------------------------------------------------------
    # 7. Crash Recovery (Blue -> Control Plane -> Audit Log)
    # ------------------------------------------------------------------
    def crash_recovery(self) -> dict[str, Any]:
        """Lifecycle Op 7 (Crash Recovery): verify head & blocks, quarantine uncommitted orphans."""
        report = recover_workspace(self.control_plane, self.block_store)
        self._restore_installed_blocks()
        return report

    # ------------------------------------------------------------------
    # Internal staging helpers
    # ------------------------------------------------------------------
    def _stage_block(
        self,
        *,
        doc_id: str,
        unit_id: str,
        content: str,
        tensors: dict[str, torch.Tensor] | torch.Tensor | None,
        alpha: float,
        parent_block_id: str | None,
        block_id: str | None,
        unit_meta: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        if self.carrier == "lora":
            assert isinstance(self.block_store, LoRABlockStore)
            if tensors is None:
                tensors, alpha = self.deterministic_lora_tensors(
                    {"doc_id": doc_id, "unit_id": unit_id, "content": content}
                )
            assert isinstance(tensors, dict)
            bid = block_id or self._next_block_id(unit_id)
            manifest = self.block_store.prepare(
                bid,
                tensors,
                model_namespace=self.model_namespace,
                model_fingerprint=self.model_fingerprint,
                alpha=alpha,
                parent_block_id=parent_block_id,
                metadata=unit_meta,
            )
            if self.lora_runtime is not None and bid not in self.lora_runtime.installed_blocks:
                self.lora_runtime.install(bid, tensors, alpha=alpha)
            return bid, manifest.to_dict()
        else:
            assert isinstance(self.block_store, KVBlockStore)
            if not isinstance(tensors, torch.Tensor):
                raise ValueError("KV carrier requires a 6-D raw_kv torch.Tensor")
            return self.block_store.prepare(
                doc_id=doc_id,
                unit_id=unit_id,
                content=content,
                raw=tensors,
                generator_fingerprint=self.model_fingerprint,
            )

    def _discard_staged(self, block_id: str) -> None:
        if self.carrier == "lora" and self.lora_runtime is not None:
            if block_id in self.lora_runtime.installed_blocks:
                self.lora_runtime.retire(block_id)
        self.block_store.discard(block_id)
