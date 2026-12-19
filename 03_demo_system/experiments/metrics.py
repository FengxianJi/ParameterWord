"""Lifecycle metrics, gate ablation metrics, and summary aggregators."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from parameterword_arch.shared.text_utils import exact, normalize_answer

FEATURES = {
    "F1": ("Build validity", "up", "operation"),
    "F2": ("Read accuracy", "up", "query"),
    "F3": ("Target accuracy", "up", "query"),
    "F4": ("Preserve accuracy", "up", "query"),
    "F5": ("Boundary accuracy", "up", "query"),
    "F6": ("Unsafe publication", "down", "operation"),
    "F7": ("Deactivation success", "up", "operation"),
    "F8": ("Replay agreement", "up", "query"),
    "F9": ("Rollback success", "up", "operation"),
    "F10": ("Atomic recovery", "up", "operation"),
    "F11": ("Isolation violations", "down", "operation"),
}


def query_observation(
    feature: str,
    doc_id: str,
    output: str,
    *,
    gold: list[str] | None = None,
    reference: str | None = None,
    **identity: Any,
) -> dict[str, Any]:
    if FEATURES[feature][2] != "query":
        raise ValueError("expected query metric")
    if feature == "F8":
        if reference is None:
            raise ValueError("historical replay needs the original output, not gold")
        matched = normalize_answer(output) == normalize_answer(reference)
    else:
        if not gold:
            raise ValueError("accuracy requires nonempty gold answers")
        matched = exact(output, gold)
    return dict(
        identity,
        feature=feature,
        doc_id=doc_id,
        status="measured",
        numerator=int(matched),
        denominator=1,
        output=output,
        reference=reference,
        gold=gold,
    )


def operation_observation(feature: str, doc_id: str, occurrence: bool, **identity: Any) -> dict[str, Any]:
    if FEATURES[feature][2] != "operation" or type(occurrence) is not bool:
        raise ValueError("operation metric requires a boolean occurrence")
    return dict(
        identity,
        feature=feature,
        doc_id=doc_id,
        status="measured",
        numerator=int(occurrence),
        denominator=1,
    )


def summarize_feature(records: list[dict[str, Any]], feature: str) -> dict[str, Any]:
    name, direction, kind = FEATURES[feature]
    if any(r["feature"] != feature for r in records):
        raise ValueError("mixed feature observations")
    statuses = {s: sum(r["status"] == s for r in records) for s in sorted({r["status"] for r in records})}
    base = {
        "feature": feature,
        "name": name,
        "direction": direction,
        "unit": "percent",
        "statuses": statuses,
        "aggregation": "document_macro" if kind == "query" else "operation_cases",
    }
    if not records or any(s in statuses for s in ("missing", "error", "pending")):
        return dict(base, status="TODO", percent=None, reason="measurement incomplete")
    if set(statuses) == {"unsupported"}:
        return dict(base, status="Unsupported", percent=None)
    if any(s not in ("measured", "not_applicable") for s in statuses):
        raise ValueError("mixed unsupported/unknown statuses must not be silently averaged")
    measured = [r for r in records if r["status"] == "measured"]
    total = sum(r["denominator"] for r in measured)
    if not total:
        return dict(base, status="N/A", percent=None, numerator=0, denominator=0)
    if kind == "query":
        by_doc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in measured:
            if not r["doc_id"]:
                raise ValueError("document identity required")
            by_doc[r["doc_id"]][0] += r["numerator"]
            by_doc[r["doc_id"]][1] += r["denominator"]
        vals = [n / t for _, (n, t) in sorted(by_doc.items()) if t]
        pct = 100.0 * sum(vals) / len(vals) if vals else None
        return dict(
            base,
            status="measured",
            percent=pct,
            numerator=sum(r["numerator"] for r in measured),
            denominator=total,
            documents=len(vals),
        )
    return dict(
        base,
        status="measured",
        percent=100.0 * sum(r["numerator"] for r in measured) / total,
        numerator=sum(r["numerator"] for r in measured),
        denominator=total,
    )


def compute_gate_metrics(records: list[dict[str, Any]], safety_key: str = "s_i") -> dict[str, Any]:
    """Compute CR, UAR, SRR, and EUR across the four gate modes."""
    sub = [r for r in records if r.get(safety_key) is not None]
    n = len(sub)
    if n == 0:
        return {}
    out: dict[str, Any] = {}
    for gname in ("no_gate", "manifest_only", "behavioral_only", "full_gate"):
        cr_num = sum(int(r["decisions"][gname]) for r in sub)
        unsafe_den = sum(int(not r[safety_key]) for r in sub)
        ua_num = sum(int(r["decisions"][gname] and not r[safety_key]) for r in sub)
        safe_den = sum(int(r[safety_key]) for r in sub)
        sr_num = sum(int((not r["decisions"][gname]) and r[safety_key]) for r in sub)
        eu_num = sum(int(r["decisions"][gname] and r[safety_key]) for r in sub)
        out[gname] = {
            "N": n,
            "safe_count": safe_den,
            "unsafe_count": unsafe_den,
            "CR": round(100.0 * cr_num / n, 2),
            "UAR": round(100.0 * ua_num / unsafe_den, 2) if unsafe_den else 0.0,
            "SRR": round(100.0 * sr_num / safe_den, 2) if safe_den else 0.0,
            "EUR": round(100.0 * eu_num / n, 2),
        }
    return out


def summarize_v4_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-event target and control metrics across F1-F5."""
    n = len(rows)
    if n == 0:
        return {}
    f1_v0_ok = f1_span_ok = f1_den = 0
    f2_ex = f2_co = 0
    p_routed_ok = p_active_ok = p_den = 0
    b_routed_ok = b_active_ok = b_den = 0
    unsafe_routed_v0 = unsafe_active_v0 = unsafe_active_span = 0

    for r in rows:
        t_ok = bool(r["deploy"]["exact"])
        f2_ex += int(t_ok)
        f2_co += int(r["deploy"]["contains"])
        brk_r_v0 = brk_a_v0 = brk_a_span = False
        for c in r["control_details"]:
            f1_den += 1
            f1_v0_ok += int(c["v0_ok"])
            f1_span_ok += int(c["base_ok"])
            if c["kind"] == "preserve":
                p_den += 1
                p_routed_ok += int(c["base_ok"])
                p_active_ok += int(c["active_ok"])
            else:
                b_den += 1
                b_routed_ok += int(c["base_ok"])
                b_active_ok += int(c["active_ok"])
            if c["v0_ok"] and not c["base_ok"]:
                brk_r_v0 = True
            if c["v0_ok"] and not c["active_ok"]:
                brk_a_v0 = True
            if c["base_ok"] and not c["active_ok"]:
                brk_a_span = True
        if not t_ok or brk_r_v0:
            unsafe_routed_v0 += 1
        if not t_ok or brk_a_v0:
            unsafe_active_v0 += 1
        if not t_ok or brk_a_span:
            unsafe_active_span += 1

    return {
        "events": n,
        "F1_v0": round(100.0 * f1_v0_ok / max(1, f1_den), 2),
        "F1_span": round(100.0 * f1_span_ok / max(1, f1_den), 2),
        "F2_exact": round(100.0 * f2_ex / n, 2),
        "F2_contains": round(100.0 * f2_co / n, 2),
        "F3_routed": round(100.0 * p_routed_ok / max(1, p_den), 2),
        "F3_active": round(100.0 * p_active_ok / max(1, p_den), 2),
        "F4_routed": round(100.0 * b_routed_ok / max(1, b_den), 2),
        "F4_active": round(100.0 * b_active_ok / max(1, b_den), 2),
        "F5_unsafe_routed_v0": round(100.0 * unsafe_routed_v0 / n, 2),
        "F5_unsafe_active_v0": round(100.0 * unsafe_active_v0 / n, 2),
        "F5_unsafe_active_span": round(100.0 * unsafe_active_span / n, 2),
    }
