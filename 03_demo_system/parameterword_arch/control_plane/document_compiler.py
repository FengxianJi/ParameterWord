"""Document compilation into stable ParameterWord units and incremental diff manifests."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from ..shared.text_utils import content_hash, normalized_identity_text, stable_id


def split_sentences(text: str) -> list[str]:
    return [
        item.strip()
        for item in re.split(r"(?<=[.!?。！？])\s+|(?<=[。！？])", text)
        if item.strip()
    ]


def extract_fact(sentence: str, section_path: tuple[str, ...]) -> tuple[str, str, str] | None:
    possessive = re.match(
        r"^(.+?)['’]s\s+([\w -]{2,40})\s+(?:is|was|are|were)\s+(.+)$",
        sentence,
        re.IGNORECASE,
    )
    if possessive:
        return tuple(value.strip(" .") for value in possessive.groups())  # type: ignore[return-value]
    colon = re.match(r"^([^:|]{1,80})\s*[:|]\s*(.+)$", sentence)
    if colon:
        return colon.group(1).strip(), "value", colon.group(2).strip(" .")
    copula = re.match(
        r"^(.{1,100}?)\s+(?:is|was|are|were)\s+(.+)$",
        sentence,
        re.IGNORECASE,
    )
    if copula:
        return copula.group(1).strip(), "description", copula.group(2).strip(" .")
    if section_path:
        return section_path[-1], "statement", sentence.strip(" .")
    return None


class DocumentCompiler:
    SCHEMA = "parameterword.document-build-manifest.v1"
    _HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

    def compile_text(
        self,
        text: str,
        *,
        external_key: str,
        namespace: str = "default",
        source_path: str = "<memory>",
        previous_manifest: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source_hash = content_hash(text)
        doc_id = stable_id("document", namespace, external_key)
        document_version_id = stable_id("document-version", doc_id, source_hash)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
        units: list[dict[str, Any]] = []
        occurrences: dict[tuple[tuple[str, ...], str], int] = {}
        heading_stack: list[tuple[int, str]] = []

        for p_idx, paragraph in enumerate(paragraphs):
            lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
            body_lines: list[str] = []
            for ln in lines:
                m = self._HEADING_RE.match(ln)
                if m:
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))
                else:
                    body_lines.append(ln)
            if not body_lines:
                continue
            section_path: tuple[str, ...] = tuple(title for _, title in heading_stack)
            body_text = " ".join(body_lines)
            for s_idx, sentence in enumerate(split_sentences(body_text)):
                normalized = normalized_identity_text(sentence).casefold()
                fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                key = (section_path, fingerprint)
                duplicate = occurrences.get(key, 0)
                occurrences[key] = duplicate + 1
                unit_id = stable_id("unit", doc_id, "sentence", section_path, fingerprint, duplicate)
                fact = extract_fact(sentence, section_path)
                entity, attribute, answer = (fact if fact else (None, "statement", sentence))
                question = f"What is {entity}'s {attribute}?" if entity and attribute != "statement" else None
                units.append(
                    {
                        "unit_id": unit_id,
                        "unit_version_id": stable_id(
                            "unit-version", unit_id, document_version_id, content_hash(sentence)
                        ),
                        "doc_id": doc_id,
                        "document_version_id": document_version_id,
                        "kind": "sentence",
                        "section_path": list(section_path),
                        "content": sentence,
                        "content_hash": content_hash(sentence),
                        "source_hash": source_hash,
                        "entity": entity,
                        "attribute": attribute,
                        "answer": answer,
                        "question": question,
                        "namespace": namespace,
                        "semantic_texts": [v for v in (question, sentence, entity, attribute) if v],
                        "source_locator": {
                            "source_path": source_path,
                            "paragraph_index": p_idx,
                            "sentence_index": s_idx,
                        },
                    }
                )

        previous_ids = {item["unit_id"] for item in (previous_manifest or {}).get("units", [])}
        current_ids = {item["unit_id"] for item in units}
        return {
            "schema": self.SCHEMA,
            "status": "success",
            "document": {
                "doc_id": doc_id,
                "external_key": external_key,
                "namespace": namespace,
                "document_version_id": document_version_id,
                "source_hash": source_hash,
                "metadata": metadata or {},
            },
            "units": units,
            "incremental": {
                "previous_manifest": previous_manifest is not None,
                "retained_unit_ids": sorted(previous_ids & current_ids),
                "invalidated_unit_ids": sorted(previous_ids - current_ids),
                "new_unit_ids": sorted(current_ids - previous_ids),
            },
            "counts": {"units": len(units)},
        }

    def resolve_target_unit(
        self,
        manifest: dict[str, Any],
        sentence: str,
    ) -> dict[str, Any] | None:
        """Locate the compiled unit matching ``sentence`` by normalized text or substring."""
        target_norm = normalized_identity_text(sentence).casefold()
        if not target_norm:
            return None
        for unit in manifest.get("units", []):
            if normalized_identity_text(unit["content"]).casefold() == target_norm:
                return unit
        for unit in manifest.get("units", []):
            u_norm = normalized_identity_text(unit["content"]).casefold()
            if target_norm in u_norm or u_norm in target_norm:
                return unit
        return None

    def compile_file(
        self,
        path: str | Path,
        *,
        external_key: str | None = None,
        namespace: str = "default",
        previous_manifest: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = Path(path)
        text = source.read_text(encoding="utf-8")
        return self.compile_text(
            text,
            external_key=external_key or source.stem,
            namespace=namespace,
            source_path=str(source),
            previous_manifest=previous_manifest,
            metadata=metadata,
        )
