"""Pre-commit manifest, compatibility, tensor, and behavioral validation gating."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from ..audit.audit_log import AuditLog
from ..backbone.lora_runtime import BlockedLoRALinear
from ..shared.schemas import GateDecision
from ..shared.text_utils import file_sha

GATE_MODES = ("full_gate", "manifest_only", "behavioral_only", "no_gate")

REQUIRED_MANIFEST_FIELDS = (
    "schema",
    "block_id",
    "unit_id",
    "carrier",
    "model_namespace",
    "model_fingerprint",
    "geometry",
    "base_version",
    "sha256",
)


class TensorValidationError(RuntimeError):
    pass


def check_manifest(
    manifest: dict[str, Any],
    tensor_path: Path,
    *,
    expected_carrier: str,
    expected_namespace: str,
    expected_fingerprint: str,
    expected_geometry: dict[str, Any],
    expected_head: str = "v_head",
    tensors_loaded: dict[str, torch.Tensor] | torch.Tensor | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for f in REQUIRED_MANIFEST_FIELDS:
        if f not in manifest or manifest[f] in (None, ""):
            reasons.append(f"missing_field:{f}")
    if not tensor_path.is_file():
        reasons.append("missing_tensor_file")
        return False, reasons
    if manifest.get("sha256") != file_sha(tensor_path):
        reasons.append("sha256_mismatch")
    if manifest.get("carrier") != expected_carrier:
        reasons.append("carrier_mismatch")
    if manifest.get("model_namespace") != expected_namespace:
        reasons.append("namespace_mismatch")
    if manifest.get("model_fingerprint") != expected_fingerprint:
        reasons.append("fingerprint_mismatch")
    if manifest.get("base_version") != expected_head:
        reasons.append("stale_base_version")

    geo = manifest.get("geometry") or {}
    if expected_carrier == "lora":
        if geo.get("rank") != expected_geometry["rank"] or geo.get("alpha") != expected_geometry["alpha"]:
            reasons.append("lora_geometry_mismatch")
        if sorted(geo.get("layers", [])) != expected_geometry["layers"]:
            reasons.append("lora_layers_mismatch")
        if isinstance(tensors_loaded, dict):
            for v in tensors_loaded.values():
                if not torch.isfinite(v).all():
                    reasons.append("nonfinite_tensor")
                    break
    else:
        if geo.get("shape") != expected_geometry["shape"] or geo.get("dtype") != expected_geometry["dtype"]:
            reasons.append("kv_geometry_mismatch")
        if isinstance(tensors_loaded, torch.Tensor) and not torch.isfinite(tensors_loaded).all():
            reasons.append("nonfinite_tensor")

    return len(reasons) == 0, reasons


@dataclass(frozen=True)
class TensorProbe:
    layer_name: str
    inputs: torch.Tensor
    expected_delta: torch.Tensor
    kind: str = "target"
    forbidden_delta: torch.Tensor | None = None
    max_relative_mse: float = 0.01
    min_forbidden_relative_mse: float = 0.05
    probe_id: str | None = None

    @staticmethod
    def _relative_mse(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
        mse = torch.mean((actual.float() - expected.float()) ** 2)
        scale = torch.mean(expected.float() ** 2).clamp_min(1e-12)
        return float(mse.detach().cpu()), float((mse / scale).detach().cpu())

    def evaluate(self, runtimes: dict[str, BlockedLoRALinear]) -> dict[str, Any]:
        if self.layer_name not in runtimes:
            raise KeyError(f"probe references unknown runtime layer: {self.layer_name}")
        runtime = runtimes[self.layer_name]
        device, dtype = runtime.base.weight.device, runtime.base.weight.dtype
        inputs = self.inputs.to(device=device, dtype=dtype)
        actual = runtime.combined_delta(inputs)
        expected = self.expected_delta.to(device=device, dtype=dtype)
        mse, relative = self._relative_mse(actual, expected)
        passed = relative <= self.max_relative_mse
        forbidden_relative: float | None = None
        if self.forbidden_delta is not None:
            forbidden = self.forbidden_delta.to(device=device, dtype=dtype)
            _, forbidden_relative = self._relative_mse(actual, forbidden)
            passed = passed and forbidden_relative >= self.min_forbidden_relative_mse
        return {
            "probe_id": self.probe_id,
            "kind": self.kind,
            "layer_name": self.layer_name,
            "mse": mse,
            "relative_mse": relative,
            "max_relative_mse": self.max_relative_mse,
            "forbidden_relative_mse": forbidden_relative,
            "passed": passed,
        }


class TensorValidationGate:
    def __init__(self, probes: list[TensorProbe]) -> None:
        self.probes = list(probes)

    def __call__(self, runtimes: dict[str, BlockedLoRALinear]) -> dict[str, Any]:
        results = [probe.evaluate(runtimes) for probe in self.probes]
        return {
            "passed": all(item["passed"] for item in results),
            "results": results,
        }


class PreCommitGate:
    """Orchestrates manifest + behavioral pre-commit gating with AuditLog reject reporting."""

    def __init__(self, audit_log: AuditLog, *, default_mode: str = "full_gate") -> None:
        if default_mode not in GATE_MODES:
            raise ValueError(f"unsupported gate mode: {default_mode}")
        self.audit_log = audit_log
        self.default_mode = default_mode

    def evaluate(
        self,
        *,
        operation: str,
        unit_id: str,
        block_id: str,
        txn_id: str | None = None,
        gate_mode: str | None = None,
        manifest_check: Callable[[], tuple[bool, list[str]]] | None = None,
        behavioral_gate: Callable[[], dict[str, Any]] | None = None,
    ) -> GateDecision:
        mode = gate_mode or self.default_mode
        if mode not in GATE_MODES:
            raise ValueError(f"unsupported gate mode: {mode}")

        manifest_ok = True
        reasons: list[str] = []
        if manifest_check is not None:
            manifest_ok, m_reasons = manifest_check()
            reasons.extend(m_reasons)

        behav_ok = True
        behav_metrics: dict[str, Any] = {}
        if behavioral_gate is not None:
            behav_metrics = behavioral_gate()
            if "passed" not in behav_metrics:
                raise ValueError("behavioral gate result has no 'passed' field")
            behav_ok = bool(behav_metrics["passed"])
            if not behav_ok:
                reasons.append(str(behav_metrics.get("reason", "behavioral_gate_failed")))

        if mode == "no_gate":
            passed = True
        elif mode == "manifest_only":
            passed = manifest_ok
        elif mode == "behavioral_only":
            passed = behav_ok
        else:
            passed = manifest_ok and behav_ok

        decision = GateDecision(
            passed=passed,
            gate_mode=mode,
            reasons=tuple(reasons),
            manifest_passed=manifest_ok,
            behavioral_passed=behav_ok,
            metrics=behav_metrics,
        )
        if not passed:
            self.audit_log.record_reject(
                operation=operation,
                unit_id=unit_id,
                block_id=block_id,
                txn_id=txn_id,
                detail={
                    "gate_mode": mode,
                    "reasons": list(reasons),
                    "manifest_passed": manifest_ok,
                    "behavioral_passed": behav_ok,
                    "metrics": behav_metrics,
                },
            )
        return decision
