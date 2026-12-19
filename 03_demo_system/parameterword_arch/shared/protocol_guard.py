"""Protocol guards preventing target-answer leakage and control-probe contamination."""

from __future__ import annotations

import re

from .text_utils import normalize_answer

WRITE_CHANNELS = {"prefix", "adapter", "static", "index"}
ACTIVATIONS = {"routed", "always_active", "no_update"}
READOUTS = {"cut_doc", "retrieval", "full_doc", "evidence"}


class ProtocolError(RuntimeError):
    pass


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", normalize_answer(text or "")))


def contains(text: str, answer: str) -> bool:
    a = norm(answer)
    return bool(a) and a in norm(text)


def weak_answer(answer: str) -> bool:
    """Short/numeric answers occur in citations and numbers; skip strict phrase matching."""
    n = norm(answer)
    return len(n) < 4 or len(n.split()) < 2


def assert_no_target_leak(prompt: str, new_answer: str, *, channel: str, stage: str) -> None:
    """Target answer must not be readable from the prompt unless it is an index write."""
    if weak_answer(new_answer):
        return
    if channel not in WRITE_CHANNELS:
        raise ProtocolError(f"unknown write channel: {channel}")
    if channel == "index":
        if stage not in ("pre", "post"):
            raise ProtocolError(f"unknown stage: {stage}")
        if stage == "pre" and contains(prompt, new_answer):
            raise ProtocolError("pre-update index prompt already contains the new answer")
        return
    if stage != "post":
        raise ProtocolError("parameter/prefix/static write must be checked at post stage")
    if contains(prompt, new_answer):
        raise ProtocolError(f"target answer leaked into {channel} prompt: {new_answer!r}")


def assert_controls_not_trained(pairs, controls) -> None:
    """Raise if any control question or answer appears in the training pairs."""
    cq = {norm(c["question"]) for c in controls}
    ca = {norm(a) for c in controls for a in c.get("answers", [])}
    for question, answer in pairs:
        if norm(question) in cq or norm(answer) in ca:
            raise ProtocolError("control probe entered the training pairs")


def assert_split_disjoint(train_ids, test_ids) -> None:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ProtocolError(f"TEST events in training split: {sorted(overlap)[:3]}")


def protocol(
    *,
    readout: str,
    write_channel: str,
    activation: str,
    commit: str = "unconditional",
    denominator: str = "absolute",
    events: int = 76,
    controls_per_event: int = 6,
) -> dict:
    if readout not in READOUTS:
        raise ProtocolError(f"unknown readout: {readout}")
    if write_channel not in WRITE_CHANNELS:
        raise ProtocolError(f"unknown write channel: {write_channel}")
    if activation not in ACTIVATIONS:
        raise ProtocolError(f"unknown activation: {activation}")
    if denominator != "absolute":
        raise ProtocolError("new table requires absolute denominators")
    return dict(
        readout=readout,
        write_channel=write_channel,
        activation=activation,
        commit=commit,
        denominator=denominator,
        events=events,
        controls_per_event=controls_per_event,
    )


def validate_rows(rows, *, protocol_expected: dict, expected_events: set) -> None:
    if len(rows) != protocol_expected["events"]:
        raise ProtocolError(f"row count {len(rows)} != {protocol_expected['events']}")
    ids = [r["event_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ProtocolError("duplicate event ids")
    if set(ids) != expected_events:
        raise ProtocolError("event set differs from the frozen TEST set")
    for r in rows:
        probes = r.get("probes")
        if not probes:
            raise ProtocolError(f"{r['event_id']}: missing per-probe records")
        kinds = [p["kind"] for p in probes]
        if kinds.count("target") != 1:
            raise ProtocolError(f"{r['event_id']}: target probe missing/duplicated")
        if kinds.count("preserve") + kinds.count("boundary") != protocol_expected["controls_per_event"]:
            raise ProtocolError(f"{r['event_id']}: control denominator mismatch")
        for p in probes:
            if "pre" not in p or "post" not in p or "gold" not in p:
                raise ProtocolError(f"{r['event_id']}/{p.get('id')}: incomplete probe record")
        for p in probes:
            if p["kind"] == "target" and protocol_expected["write_channel"] != "static":
                assert_no_target_leak(
                    p["post_prompt"],
                    p["gold"][0],
                    channel=protocol_expected["write_channel"],
                    stage="post",
                )
    if protocol_expected["activation"] == "routed":
        for r in rows:
            if r.get("f4_mode") not in (None, "base"):
                raise ProtocolError(f"{r['event_id']}: routed row has unexpected f4_mode={r.get('f4_mode')!r}")
