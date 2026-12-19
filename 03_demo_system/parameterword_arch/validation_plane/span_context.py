"""Deterministic document editing, [PARAM_SLOT] span redaction, and multi-slot cut views."""

from __future__ import annotations

import random
import re
from typing import Any, Callable


def fit_tokens(tok: Any, text: str, limit: int) -> str:
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) <= limit:
        return text
    return tok.decode(ids[-limit:], skip_special_tokens=True)


def build_span_cut(revised: str, revised_sentence: str, new_answer: str) -> str:
    """Redact only the edited target span with [PARAM_SLOT], preserving co-occurring facts."""
    if new_answer and new_answer in revised_sentence:
        redacted = revised_sentence.replace(new_answer, "[PARAM_SLOT]")
        return revised.replace(revised_sentence, redacted)
    return revised.replace(revised_sentence, "")


def build_multislot_cut(cut_eval: str, seed: int, num_slots: int = 4) -> str:
    """Deterministically redact up to ``num_slots`` unrelated sentences with [PARAM_SLOT]."""
    sents = re.split(r"(?<=[.!?])\s+", cut_eval)
    cand_indices = [
        i for i, s in enumerate(sents)
        if "[PARAM_SLOT]" not in s and len(s.split()) >= 6
    ]
    if not cand_indices:
        return cut_eval
    rng = random.Random(seed)
    chosen = set(rng.sample(cand_indices, min(num_slots, len(cand_indices))))
    out_sents = []
    for i, s in enumerate(sents):
        if i in chosen:
            words = s.split()
            mid = len(words) // 2
            span_len = min(3, max(1, len(words) // 4))
            start = max(1, mid - span_len // 2)
            end = min(len(words) - 1, start + span_len)
            if start < end:
                out_sents.append(" ".join(words[:start] + ["[PARAM_SLOT]"] + words[end:]))
            else:
                out_sents.append(s)
        else:
            out_sents.append(s)
    return " ".join(out_sents)


def edited_document(
    source: str,
    source_sentence: str,
    old_answer: str,
    new_answer: str,
    edit_statement: str = "",
    *,
    rewrite: Callable[[str, str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Apply an event edit to ``source`` and return ``(revised_text, trace)``."""
    if source_sentence and source_sentence in source:
        if old_answer and old_answer in source_sentence:
            revised_sentence = source_sentence.replace(old_answer, new_answer, 1)
            mode = "sentence_span_replace"
        elif rewrite is not None and edit_statement:
            revised_sentence = rewrite(source_sentence, edit_statement)
            mode = "sentence_rewrite"
        else:
            revised_sentence = f"{source_sentence} ({new_answer})"
            mode = "sentence_append"
        revised = source.replace(source_sentence, revised_sentence, 1)
    elif old_answer and old_answer in source:
        revised_sentence = edit_statement or new_answer
        revised = source.replace(old_answer, new_answer, 1)
        mode = "global_span_replace"
    else:
        revised_sentence = edit_statement or new_answer
        revised = source.rstrip() + "\n" + revised_sentence
        mode = "document_append"
    return revised, {
        "mode": mode,
        "source_sentence": source_sentence,
        "revised_sentence": revised_sentence,
    }


def get_stop_token_ids(tok: Any, model: Any) -> list[int]:
    ids: list[int] = []
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, list):
        ids.extend(int(x) for x in gc_eos if x is not None)
    elif gc_eos is not None:
        ids.append(int(gc_eos))
    for candidate in (
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|eot_id|>"),
        tok.convert_tokens_to_ids("<|end_of_text|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ):
        if isinstance(candidate, int) and candidate >= 0 and candidate not in ids:
            ids.append(candidate)
    return ids


def pick_primary_eos(tok: Any) -> int:
    for sym in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(sym)
        if isinstance(tid, int) and tid >= 0:
            try:
                templated = tok.apply_chat_template(
                    [{"role": "user", "content": "hi"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if sym in templated:
                    return int(tid)
            except Exception:
                return int(tid)
    return int(tok.eos_token_id)
