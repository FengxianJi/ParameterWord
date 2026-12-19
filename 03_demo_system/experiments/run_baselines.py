"""Baseline retrieval & comparison utilities (RAG BM25, Static LoRA, Doc-to-LoRA)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from parameterword_arch.validation_plane.span_context import fit_tokens


def bm25_retrieve(
    tok: Any,
    doc_text: str,
    query: str,
    *,
    chunk_tokens: int = 256,
    overlap: int = 32,
    top_k: int = 5,
    max_ctx_tokens: int = 1024,
) -> str:
    """Exact BM25 retrieval over current source document (RAG-current-index baseline)."""
    ids = tok(doc_text, add_special_tokens=False).input_ids
    stride = max(1, chunk_tokens - overlap)
    chunks: list[str] = []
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
    df: Counter[str] = Counter()
    for d in tokenized_chunks:
        for w in set(d):
            df[w] += 1
    k1, b = 1.5, 0.75
    scores: list[tuple[float, int]] = []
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
