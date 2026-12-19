"""Continuous lifecycle evaluation scenarios (L6-L10) over document edit chains."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from parameterword_arch.validation_plane.span_context import edited_document


def build_chain_docs(doc_eps: list[dict[str, Any]], active_indices: set[int]) -> tuple[str, str]:
    """Return ``(full_revised_for_rag_d2l, span_cut_for_pw)`` for a subset of active edits."""
    source = json.loads(Path(doc_eps[0]["source"]["path"]).read_text(encoding="utf-8"))["text"]
    doc_full = source
    doc_cut = source
    for idx, e in enumerate(doc_eps):
        if idx in active_indices:
            _, trace = edited_document(
                source, e["source_sentence"], e["old_answer"], e["new_answer"], e["edit_statement"]
            )
            ss = e["source_sentence"]
            rs = trace["revised_sentence"]
            redacted = rs.replace(e["new_answer"], "[PARAM_SLOT]") if (e["new_answer"] and e["new_answer"] in rs) else ""
            if ss in doc_full:
                doc_full = doc_full.replace(ss, rs, 1)
            elif e["old_answer"] and e["old_answer"] in doc_full:
                doc_full = doc_full.replace(e["old_answer"], e["new_answer"], 1)
            else:
                doc_full = doc_full + "\n" + rs

            if ss in doc_cut:
                doc_cut = doc_cut.replace(ss, redacted, 1)
            elif e["old_answer"] and e["old_answer"] in doc_cut:
                doc_cut = doc_cut.replace(e["old_answer"], "[PARAM_SLOT]", 1)
    return doc_full, doc_cut


def build_doc_scenarios(
    doc_eps: list[dict[str, Any]],
) -> dict[str, list[tuple[set[int], set[int], list[tuple[str, list[str], int | None]]]]]:
    """Build deterministic L6-L10 lifecycle scenarios for one document chain of length K >= 2."""
    k = len(doc_eps)
    all_set = set(range(k))

    def target_queries(truth_set: set[int]):
        qs = []
        for i, e in enumerate(doc_eps):
            gold = [e["new_answer"]] if i in truth_set else [e["old_answer"]]
            qs.append((e["target"]["question"], gold, i if i in truth_set else None))
        return qs

    j_deact = k // 2
    s_l6 = all_set - {j_deact}
    q_l6 = target_queries(s_l6)
    for c in doc_eps[j_deact]["controls"][:2]:
        q_l6.append((c["question"], c["answers"], None))

    h_replay = max(0, k // 2 - 1)
    s_l7 = set(range(h_replay + 1))
    q_l7 = target_queries(s_l7)

    s_l8 = all_set - {k - 2} if k >= 2 else set()
    q_l8 = target_queries(s_l8)

    s_l9 = set(range(max(1, k - 1)))
    q_l9 = target_queries(s_l9)

    sessions = []
    for m in range(min(4, k)):
        s_m = set(range(m + 1))
        sessions.append((s_m, s_m, target_queries(s_m)))

    return {
        "L6": [(s_l6, s_l6, q_l6)],
        "L7": [(s_l7, s_l7, q_l7)],
        "L8": [(s_l8, s_l8, q_l8)],
        "L9": [(s_l9, s_l9, q_l9)],
        "L10": sessions,
    }
