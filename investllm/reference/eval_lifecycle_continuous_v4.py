"""Reference functions loaded by the experiment drivers."""
from __future__ import annotations
def build_chain_docs(doc_eps: list[dict], active_indices: set[int]) -> tuple[str, str]:
    """Return (full_revised_for_rag_d2l, span_cut_for_pw) for a subset of active edits."""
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

def bm25_retrieve(tok, doc_text: str, query: str, chunk_tokens: int = 256, overlap: int = 32, top_k: int = 5, max_ctx_tokens: int = 1024) -> str:
    ids = tok(doc_text, add_special_tokens=False).input_ids
    stride = max(1, chunk_tokens - overlap)
    chunks = []
    for start in range(0, len(ids), stride):
        piece = ids[start : start + chunk_tokens]
        if not piece:
            continue
        chunks.append(tok.decode(piece, skip_special_tokens=True))
        if start + chunk_tokens >= len(ids):
            break
    if not chunks:
        return ""
    tokenized_chunks = [re.findall(r"[a-z0-9]+", c.lower()) for c in chunks]
    q_terms = re.findall(r"[a-z0-9]+", query.lower())
    n_docs = len(tokenized_chunks)
    avgdl = sum(len(d) for d in tokenized_chunks) / max(1, n_docs)
    df = Counter()
    for d in tokenized_chunks:
        for w in set(d):
            df[w] += 1
    k1, b = 1.5, 0.75
    scores = []
    for idx, d in enumerate(tokenized_chunks):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for q in q_terms:
            if q not in tf:
                continue
            idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            s += idf * (tf[q] * (k1 + 1.0)) / max(1e-6, tf[q] + k1 * (1.0 - b + b * dl / max(1e-6, avgdl)))
        scores.append((s, idx))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return fit_tokens(tok, "\n\n".join(chunks[idx] for _, idx in scores[:top_k]), max_ctx_tokens)

def build_doc_scenarios(doc_eps: list[dict]) -> dict[str, list[tuple[set[int], set[int], list[tuple[str, list[str], int | None]]]]]:
    """Build deterministic lifecycle scenarios for one document chain of length K >= 2.
    Each scenario item is (pw_active_set, target_truth_set, queries) where
    queries = [(question, gold_answers, unit_idx_or_None), ...].
    """
    K = len(doc_eps)
    all_set = set(range(K))

    def target_queries(truth_set: set[int]):
        qs = []
        for i, e in enumerate(doc_eps):
            gold = [e["new_answer"]] if i in truth_set else [e["old_answer"]]
            qs.append((e["target"]["question"], gold, i if i in truth_set else None))
        return qs

    # L6: Selective Deactivation of edit j = K // 2
    j_deact = K // 2
    s_l6 = all_set - {j_deact}
    q_l6 = target_queries(s_l6)
    # Also include 2 preserve controls from the deactivated episode
    for c in doc_eps[j_deact]["controls"][:2]:
        q_l6.append((c["question"], c["answers"], None))

    # L7: Historical Replay at v_h (h = max(1, K // 2))
    h = max(1, K // 2)
    s_l7 = set(range(h))

    # L8: Rollback edit K-2 (when K>=3) or K-1 (when K==2), then commit K-1
    if K >= 3:
        rb_idx = K - 2
        s_l8 = all_set - {rb_idx}
        s_l8_pre_rb = all_set  # uncommitted rollback failure state for non-rollback baselines
    else:
        rb_idx = 0
        s_l8 = {1}
        s_l8_pre_rb = {0, 1}

    # L9: Crash recovery (last committed = 0..K-2, crashed/dirty write = K-1)
    s_l9_committed = set(range(K - 1))
    s_l9_dirty = all_set

    # L10: Concurrent sessions (up to 4 distinct versions interleaved)
    m_sess = min(4, K)
    sess_sets = [set(range(s + 1)) for s in range(m_sess)]

    return {
        "L6": [(s_l6, s_l6, q_l6)],
        "L7": [(s_l7, s_l7, target_queries(s_l7))],
        "L8": [(s_l8, s_l8, target_queries(s_l8)), (s_l8_pre_rb, s_l8, target_queries(s_l8))],
        "L9": [(s_l9_committed, s_l9_committed, target_queries(s_l9_committed)), (s_l9_dirty, s_l9_committed, target_queries(s_l9_committed))],
        "L10": [(ss, ss, target_queries(ss)) for ss in sess_sets],
    }
