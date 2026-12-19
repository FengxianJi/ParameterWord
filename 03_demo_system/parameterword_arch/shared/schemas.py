"""Immutable data schemas shared across Validation, Control, and Parameter planes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class LayerGeometry:
    layer_name: str
    in_features: int
    out_features: int
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerGeometry:
        return cls(
            layer_name=str(data["layer_name"]),
            in_features=int(data["in_features"]),
            out_features=int(data["out_features"]),
            rank=int(data["rank"]),
        )


@dataclass
class BlockManifest:
    """Metadata and cryptographic lineage for an immutable CoW parameter block."""

    block_id: str
    carrier: str  # "lora" or "kv"
    model_namespace: str
    model_fingerprint: str
    checksum: str
    state: str = "prepared"
    owner_unit_version: str | None = None
    parent_block_id: str | None = None
    # LoRA-specific fields
    rank: int | None = None
    alpha: float | None = None
    dtype: str = "float32"
    layers: list[LayerGeometry] = field(default_factory=list)
    # KV-specific fields
    shape: list[int] | None = None
    generator_fingerprint: str | None = None
    doc_id: str | None = None
    unit_id: str | None = None
    content_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "carrier": self.carrier,
            "model_namespace": self.model_namespace,
            "model_fingerprint": self.model_fingerprint,
            "checksum": self.checksum,
            "state": self.state,
            "owner_unit_version": self.owner_unit_version,
            "parent_block_id": self.parent_block_id,
            "rank": self.rank,
            "alpha": self.alpha,
            "dtype": self.dtype,
            "layers": [layer.to_dict() for layer in self.layers],
            "shape": list(self.shape) if self.shape is not None else None,
            "generator_fingerprint": self.generator_fingerprint,
            "doc_id": self.doc_id,
            "unit_id": self.unit_id,
            "content_hash": self.content_hash,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BlockManifest:
        return cls(
            block_id=str(data["block_id"]),
            carrier=str(data.get("carrier", "lora")),
            model_namespace=str(data["model_namespace"]),
            model_fingerprint=str(data["model_fingerprint"]),
            checksum=str(data["checksum"]),
            state=str(data.get("state", "prepared")),
            owner_unit_version=data.get("owner_unit_version"),
            parent_block_id=data.get("parent_block_id"),
            rank=data.get("rank"),
            alpha=float(data["alpha"]) if data.get("alpha") is not None else None,
            dtype=str(data.get("dtype", "float32")),
            layers=[LayerGeometry.from_dict(item) for item in data.get("layers", [])],
            shape=list(data["shape"]) if data.get("shape") is not None else None,
            generator_fingerprint=data.get("generator_fingerprint"),
            doc_id=data.get("doc_id"),
            unit_id=data.get("unit_id"),
            content_hash=data.get("content_hash"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class UnitRecord:
    unit_id: str
    doc_id: str
    unit_version_id: str
    content: str
    content_hash: str
    entity: str | None = None
    attribute: str | None = None
    answer: str | None = None
    question: str | None = None
    event_id: str | None = None
    namespace: str = "default"
    semantic_texts: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MappingSnapshot:
    """Read-only Active (M_g) or Pinned (M_v) mapping emitted by Control Plane."""

    version_id: str | None
    generation: int
    is_pinned: bool
    unit_to_block: dict[str, str]
    units: dict[str, dict[str, Any]] = field(default_factory=dict)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(self.unit_to_block[u] for u in sorted(self.unit_to_block))


@dataclass(frozen=True)
class CatalogSnapshot:
    workspace_id: str
    carrier: str
    model_namespace: str
    model_fingerprint: str
    generation: int
    head_version_id: str | None
    active_mapping: dict[str, str]
    versions: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    gate_mode: str  # "full_gate" | "manifest_only" | "behavioral_only" | "no_gate"
    reasons: tuple[str, ...] = ()
    manifest_passed: bool = True
    behavioral_passed: bool = True
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteRequest:
    query: str = ""
    event_id: str | None = None
    doc_id: str | None = None
    unit_id: str | None = None
    entity_id: str | None = None
    attribute: str | None = None
    namespace: str | None = None


@dataclass(frozen=True)
class RankedCandidate:
    block_id: str
    unit_id: str
    score: float
    doc_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteDecision:
    request: RouteRequest
    block_ids: tuple[str, ...]  # Enforces |A(q)| <= 1
    candidates: tuple[RankedCandidate, ...]
    fallback: bool
    reason: str
    matched_by: tuple[str, ...]
    catalog_generation: int
    document_version: str | None
    score: float
    margin: float
    threshold: float
    margin_threshold: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["block_ids"] = list(self.block_ids)
        value["matched_by"] = list(self.matched_by)
        value["candidates"] = [asdict(candidate) for candidate in self.candidates]
        return value


@dataclass(frozen=True)
class RequestExecutionContext:
    runtime_id: str
    request_id: str
    block_id: str | None
    document_version: str | None = None
    route_reason: str | None = None


@dataclass(frozen=True)
class AuditEntry:
    timestamp: float
    plane: str  # "validation_plane" | "control_plane"
    category: str  # "reject" | "commit" | "governance"
    operation: str
    status: str  # "aborted" | "committed" | "recovered" | "conflict"
    unit_id: str | None = None
    block_id: str | None = None
    parent_block_id: str | None = None
    version_id: str | None = None
    txn_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
