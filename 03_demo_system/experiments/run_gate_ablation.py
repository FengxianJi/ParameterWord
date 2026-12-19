"""Pre-commit Validation Gate Ablation entrypoint (Suite A normal + Suite B fault injection)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from parameterword_arch.audit.audit_log import AuditLog
from parameterword_arch.validation_plane.gating import GATE_MODES, PreCommitGate, check_manifest

from .metrics import compute_gate_metrics


def evaluate_four_gate_modes(
    *,
    manifest: dict[str, Any],
    tensor_path: Path,
    expected_carrier: str,
    expected_namespace: str,
    expected_fingerprint: str,
    expected_geometry: dict[str, Any],
    behavioral_passed: bool,
    expected_head: str = "v_head",
) -> dict[str, bool]:
    """Evaluate all 4 gate modes (no_gate, manifest_only, behavioral_only, full_gate)."""
    audit = AuditLog()
    gate = PreCommitGate(audit)
    decisions: dict[str, bool] = {}
    for mode in GATE_MODES:
        dec = gate.evaluate(
            operation="gate_ablation",
            unit_id=str(manifest.get("unit_id", "u0")),
            block_id=str(manifest.get("block_id", "b0")),
            gate_mode=mode,
            manifest_check=lambda: check_manifest(
                manifest,
                tensor_path,
                expected_carrier=expected_carrier,
                expected_namespace=expected_namespace,
                expected_fingerprint=expected_fingerprint,
                expected_geometry=expected_geometry,
                expected_head=expected_head,
            ),
            behavioral_gate=lambda: {"passed": behavioral_passed},
        )
        decisions[mode] = dec.passed
    return decisions


__all__ = ["compute_gate_metrics", "evaluate_four_gate_modes"]
