"""Reference functions loaded by the experiment drivers."""
from __future__ import annotations
ANCHOR_PROMPTS = [
    "What is the first named person, system, or concept mentioned in the records?",
    "What specific dataset, location, or object is described in the records?",
    "What numerical quantity, date, or time period is stated in the records?",
    "What is the main topic of the first paragraph of the records?",
    "What specific entity or fact is mentioned near the end of the records?",
]

def build_span_cut(revised: str, revised_sentence: str, new_answer: str) -> str:
    """Redact only the edited target span with [PARAM_SLOT], preserving co-occurring facts."""
    if new_answer and new_answer in revised_sentence:
        redacted = revised_sentence.replace(new_answer, "[PARAM_SLOT]")
        return revised.replace(revised_sentence, redacted)
    return revised.replace(revised_sentence, "")
