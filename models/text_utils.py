"""Answer matching and tensor integrity checks shared with Studio."""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_answer(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def exact(prediction: str | None, golds: list[str] | tuple[str, ...]) -> bool:
    norm_pred = normalize_answer(prediction)
    return bool(norm_pred) and any(norm_pred == normalize_answer(g) for g in golds if g)


def file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
