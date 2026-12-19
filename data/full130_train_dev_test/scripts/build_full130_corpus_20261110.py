#!/usr/bin/env python3
"""Phase 1: build a 100/15/15 document-level corpus from SKD-MindMapEval-130."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / '03_demo_system/parameterword_arch/shared'))
from text_utils import normalize_answer
import re
from collections import Counter, defaultdict

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MAX_EVENTS_PER_DOC = 8
MAX_ANSWER_CHARS = 40


def flatten(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        parts = []
        for item in value:
            parts.extend(flatten(item))
        return parts
    if isinstance(value, dict):
        parts = []
        for item in value.values():
            parts.extend(flatten(item))
        return parts
    return []


def sentence_for(text: str, answer: str) -> str | None:
    spans = [m.span() for m in re.finditer(r"[^.!?]+[.!?]?", text)]
    hits = [text[a:b].strip() for a, b in spans if answer in text[a:b]]
    unique = [s for s in hits if text.count(s) == 1 and s.count(answer) == 1]
    return unique[0] if unique else None


def main() -> None:
    docs = {}
    for line in (ROOT / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        parsed = doc["text"]
        if isinstance(parsed, str) and parsed.lstrip().startswith("["):
            parsed = json.loads(parsed)
        text = "\n".join(p.strip() for p in flatten(parsed) if p and p.strip())
        docs[doc["doc_id"]] = {"text": text, "source": doc.get("source")}

    probes_by_doc = defaultdict(list)
    pool_by_type = defaultdict(set)
    for line in (ROOT / "probes.jsonl").read_text(encoding="utf-8").splitlines():
        probe = json.loads(line)
        answer = (probe.get("answer") or "").strip()
        question = (probe.get("question") or "").strip()
        if not answer or not question.endswith(("?", "？")):
            continue
        if len(answer) > MAX_ANSWER_CHARS or not any(ch.isalnum() for ch in answer):
            continue
        pool_by_type[probe.get("task_type") or "other"].add(answer)
        doc = docs.get(probe["doc_id"])
        if not doc:
            continue
        if doc["text"].count(answer) != 1:
            continue
        probes_by_doc[probe["doc_id"]].append(probe)

    all_answers = sorted({a for values in pool_by_type.values() for a in values})

    doc_ids = sorted(docs)
    train = doc_ids[:100]
    dev = doc_ids[100:115]
    test = doc_ids[115:]
    split_of = {d: "train" for d in train}
    split_of.update({d: "dev" for d in dev})
    split_of.update({d: "test" for d in test})

    events, probes, kv_probes = [], [], []
    stats = Counter()
    for doc_id in doc_ids:
        text = docs[doc_id]["text"]
        usable = sorted(probes_by_doc.get(doc_id, []), key=lambda p: p["probe_id"])
        targets = usable[:MAX_EVENTS_PER_DOC]
        for index, target in enumerate(targets):
            answer = target["answer"].strip()
            sentence = sentence_for(text, answer)
            if not sentence:
                stats["skip_no_sentence"] += 1
                continue
            replacement = None
            for candidate in sorted(pool_by_type.get(target.get("task_type") or "other", set())):
                if (candidate.casefold() != answer.casefold()
                        and normalize_answer(candidate) != normalize_answer(answer)
                        and candidate.casefold() not in text.casefold()
                        and len(candidate) <= MAX_ANSWER_CHARS):
                    replacement = candidate
                    break
            if not replacement:
                for candidate in all_answers:
                    if (candidate.casefold() != answer.casefold()
                            and normalize_answer(candidate) != normalize_answer(answer)
                            and candidate.casefold() not in text.casefold()):
                        replacement = candidate
                        break
            if not replacement:
                stats["skip_no_counterfactual"] += 1
                continue
            others = [p for p in usable if p["probe_id"] != target["probe_id"]]
            others = [p for p in others if p["answer"].strip().casefold() != answer.casefold()]
            others = [p for p in others if text.count(p["answer"].strip()) == 1]
            same_type = [p for p in others if p.get("task_type") == target.get("task_type")]
            preserve = others[:3]
            boundary_pool = [p for p in same_type if p not in preserve] or others[3:]
            boundary = boundary_pool[:3]
            if len(preserve) < 3 or len(boundary) < 3:
                stats["skip_not_enough_controls"] += 1
                continue
            event_id = f"pw-{doc_id.split('_', 1)[-1][:12]}-{index:02d}"
            unit_id = (target.get("required_unit_ids") or [target["probe_id"]])[0]
            events.append({
                "event_id": event_id, "doc_id": doc_id, "split": split_of[doc_id],
                "edit": {"unit_id": unit_id, "old_answer": answer, "new_answer": replacement,
                         "statement": f"In the updated document, the answer to \"{target['question']}\" is {replacement}."},
            })
            target_id = f"{event_id}:target:00"
            probes.append({"event_id": event_id, "probe_id": target_id, "kind": "target",
                           "question": target["question"], "expected_answers": [answer],
                           "source_probe_id": target["probe_id"]})
            kv_probes.append({"probe_id": target["probe_id"], "doc_id": doc_id,
                              "metadata": {"source_sentence": sentence}})
            for i, probe in enumerate(preserve, start=1):
                probes.append({"event_id": event_id, "probe_id": f"{event_id}:preserve:{i:02d}",
                               "kind": "preserve", "question": probe["question"],
                               "expected_answers": [probe["answer"].strip()],
                               "source_probe_id": probe["probe_id"]})
                kv_probes.append({"probe_id": probe["probe_id"], "doc_id": doc_id,
                                  "metadata": {"source_sentence": sentence_for(text, probe["answer"].strip()) or ""}})
            for i, probe in enumerate(boundary, start=4):
                probes.append({"event_id": event_id, "probe_id": f"{event_id}:boundary:{i:02d}",
                               "kind": "boundary", "question": probe["question"],
                               "expected_answers": [probe["answer"].strip()],
                               "source_probe_id": probe["probe_id"]})
                kv_probes.append({"probe_id": probe["probe_id"], "doc_id": doc_id,
                                  "metadata": {"source_sentence": sentence_for(text, probe["answer"].strip()) or ""}})
            stats["events"] += 1

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset").mkdir(exist_ok=True)
    with (OUT / "dataset" / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for doc_id in doc_ids:
            handle.write(json.dumps({"doc_id": doc_id, "text": docs[doc_id]["text"]}, ensure_ascii=False) + "\n")
    (OUT / "dataset" / "events.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")
    (OUT / "dataset" / "probes.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in probes) + "\n", encoding="utf-8")
    (OUT / "dataset" / "kv_normalized_probes.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in kv_probes) + "\n", encoding="utf-8")
    manifest = {"schema": "parameterword.full130-selection.v1",
                "events": [{"event_id": e["event_id"], "doc_id": e["doc_id"], "split": e["split"]} for e in events]}
    (OUT / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    per_split = Counter(e["split"] for e in events)
    docs_per_split = Counter(split_of.values())
    receipt = {
        "schema": "parameterword.full130-corpus-receipt.v1",
        "documents": len(doc_ids), "documents_per_split": dict(docs_per_split),
        "events": len(events), "events_per_split": dict(per_split),
        "probes": len(probes), "kv_probes": len(kv_probes),
        "max_events_per_doc": MAX_EVENTS_PER_DOC,
        "stats": dict(stats),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in [OUT / "dataset" / "documents.jsonl", OUT / "dataset" / "events.jsonl",
                            OUT / "dataset" / "probes.jsonl", OUT / "dataset" / "kv_normalized_probes.jsonl",
                            OUT / "selection_manifest.json"]},
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
