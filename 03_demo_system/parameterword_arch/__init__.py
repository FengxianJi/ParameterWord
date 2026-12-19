"""ParameterWord three-plane architecture.

- lifecycle/: 7 Lifecycle Operations (Write, Read, Local Update, Deactivate, Version Switch, Rollback, Crash Recovery)
- validation_plane/: Write-side optimization (PW LoRA v4 / PW KV v7) & pre-commit gating
- control_plane/: CoW catalog, version head, atomic commit & crash recovery
- parameter_plane/: Read-side isolated routing (|A(q)| <= 1) & request-scoped execution
- block_store/: Modular Block Store (immutable CoW LoRA / KV safetensors)
- backbone/: Frozen LLM Backbone & ContextVar request-scoped activation/restore
- audit/: Unified Audit Log (Validation Reject + Control Commit Log)
- shared/: Immutable schemas, PathConfig, text normalization & protocol guards
"""

from __future__ import annotations

from .lifecycle.engine import ParameterWordEngine

__all__ = ["ParameterWordEngine"]
