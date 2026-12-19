"""Deterministic text normalization, exact-match scoring, and cryptographic digests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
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


def norm_txt(s: str | None) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", normalize_answer(s or "")))


def contains_ans(answer: str | None, gold: str | None) -> bool:
    g = norm_txt(gold)
    return bool(g) and g in norm_txt(answer)


def digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def normalized_identity_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def content_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: Any) -> str:
    encoded = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"pw:{prefix}:{hashlib.sha256(encoded).hexdigest()}"
