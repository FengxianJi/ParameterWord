#!/usr/bin/env python3
"""Validate the full130 corpus: literal uniqueness, splits, and probe evidence."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]


def main() -> None:
    docs = {json.loads(l)["doc_id"]: json.loads(l)["text"]
            for l in (OUT / "dataset" / "documents.jsonl").read_text(encoding="utf-8").splitlines()}
    events = [json.loads(l) for l in (OUT / "dataset" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    probes = [json.loads(l) for l in (OUT / "dataset" / "probes.jsonl").read_text(encoding="utf-8").splitlines()]
    kv = {json.loads(l)["probe_id"]: json.loads(l)
          for l in (OUT / "dataset" / "kv_normalized_probes.jsonl").read_text(encoding="utf-8").splitlines()}

    by_event = defaultdict(list)
    for p in probes:
        by_event[p["event_id"]].append(p)

    issues = Counter()
    doc_splits = {}
    for e in events:
        text = docs[e["doc_id"]]
        old, new = e["edit"]["old_answer"], e["edit"]["new_answer"]
        if text.count(old) != 1:
            issues["old_not_unique"] += 1
        if new.casefold() in text.casefold():
            issues["new_present_in_doc"] += 1
        if doc_splits.setdefault(e["doc_id"], e["split"]) != e["split"]:
            issues["doc_split_conflict"] += 1
        kinds = Counter(p["kind"] for p in by_event[e["event_id"]])
        if kinds["target"] != 1 or kinds["preserve"] != 3 or kinds["boundary"] != 3:
            issues["bad_probe_mix"] += 1
        for p in by_event[e["event_id"]]:
            gold = p["expected_answers"][0]
            if text.count(gold) != 1:
                issues["gold_not_unique"] += 1
            if not kv.get(p["source_probe_id"], {}).get("metadata", {}).get("source_sentence"):
                issues["missing_sentence"] += 1

    splits = Counter(e["split"] for e in events)
    doc_docs = Counter(doc_splits.values())
    print(json.dumps({
        "documents": len(docs), "events": len(events), "probes": len(probes),
        "events_per_split": dict(splits), "documents_per_split": dict(doc_docs),
        "issues": dict(issues),
        "events_with_missing_sentence": len({
            e["event_id"] for e in events
            for p in by_event[e["event_id"]]
            if not kv.get(p["source_probe_id"], {}).get("metadata", {}).get("source_sentence")}),
    }, indent=2))


if __name__ == "__main__":
    main()
