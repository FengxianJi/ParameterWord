"""Catalog-aware exact, structured, and BM25 semantic Router enforcing |A(q)| <= 1."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..shared.schemas import MappingSnapshot, RankedCandidate, RouteDecision, RouteRequest


def normalize_identity(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _terms(value: str) -> Counter[str]:
    text = normalize_identity(value)
    words = re.findall(r"[^\W_]+", text, re.UNICODE)
    result: Counter[str] = Counter(words)
    compact = "".join(character for character in text if character.isalnum())
    for index in range(max(0, len(compact) - 2)):
        result[f"#3:{compact[index:index + 3]}"] += 0.35
    return result


@dataclass(frozen=True)
class CatalogRouteEntry:
    block_id: str
    unit_id: str
    doc_id: str
    texts: tuple[str, ...]
    event_id: str | None = None
    entity_id: str | None = None
    attribute: str | None = None
    namespace: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class InvertedBM25Index:
    """Dependency-free BM25 whose query cost follows postings, not entry count."""

    def __init__(self, entries: Iterable[CatalogRouteEntry]) -> None:
        self.entries = tuple(entries)
        self.by_block = {entry.block_id: entry for entry in self.entries}
        if len(self.by_block) != len(self.entries):
            raise ValueError("Block IDs must be unique in semantic index")
        self.lengths: dict[str, float] = {}
        self.postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for entry in self.entries:
            counts: Counter[str] = Counter()
            for text in entry.texts:
                counts.update(_terms(text))
            self.lengths[entry.block_id] = float(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((entry.block_id, float(frequency)))
        self.average_length = (
            sum(self.lengths.values()) / len(self.lengths) if self.lengths else 1.0
        )
        self.document_frequency = {
            term: len(posting) for term, posting in self.postings.items()
        }
        self.last_postings_visited = 0

    def rank(
        self,
        query: str,
        *,
        allowed_blocks: set[str] | None = None,
        top_k: int = 5,
    ) -> list[RankedCandidate]:
        counts = _terms(query)
        scores: defaultdict[str, float] = defaultdict(float)
        self.last_postings_visited = 0
        total = max(1, len(self.entries))
        k1, b = 1.5, 0.75
        for term, query_frequency in counts.items():
            posting = self.postings.get(term, ())
            frequency = self.document_frequency.get(term, 0)
            idf = math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))
            for block_id, term_frequency in posting:
                if allowed_blocks is not None and block_id not in allowed_blocks:
                    continue
                self.last_postings_visited += 1
                length = self.lengths[block_id]
                denominator = term_frequency + k1 * (
                    1.0 - b + b * length / max(self.average_length, 1e-9)
                )
                scores[block_id] += (
                    idf
                    * term_frequency
                    * (k1 + 1.0)
                    / denominator
                    * (1.0 + math.log(max(1.0, float(query_frequency))))
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            RankedCandidate(
                block_id,
                self.by_block[block_id].unit_id,
                float(score),
                self.by_block[block_id].doc_id,
                dict(self.by_block[block_id].metadata),
            )
            for block_id, score in ranked
        ]


class HybridCatalogRouter:
    """Select at most one visible Block (|A(q)| <= 1) from a MappingSnapshot or fall back."""

    def __init__(
        self,
        *,
        threshold: float = 0.0,
        margin_threshold: float = 0.0,
        top_k_report: int = 5,
    ) -> None:
        self.threshold = float(threshold)
        self.margin_threshold = float(margin_threshold)
        self.top_k_report = max(2, int(top_k_report))
        self._generation = -1
        self._version_id: str | None = None
        self._entries: tuple[CatalogRouteEntry, ...] = ()
        self._indices: dict[str, dict[str, set[str]]] = {}
        self._semantic: InvertedBM25Index | None = None

    @staticmethod
    def _entry(
        unit_id: str, block_id: str, unit: dict[str, Any], document: dict[str, Any]
    ) -> CatalogRouteEntry:
        metadata = dict(unit.get("metadata", {}))
        merged = {**metadata, **unit}

        def first(*names: str) -> str | None:
            for name in names:
                if merged.get(name) not in (None, ""):
                    return str(merged[name])
            return None

        raw_texts = merged.get("semantic_texts") or merged.get("texts") or []
        if isinstance(raw_texts, str):
            raw_texts = [raw_texts]
        texts = [str(value) for value in raw_texts if str(value).strip()]
        for name in ("question", "statement", "text", "content", "anchor"):
            if merged.get(name):
                texts.append(str(merged[name]))
        entity = first("canonical_entity_id", "entity_id", "entity")
        attribute = first("attribute", "attribute_type", "predicate")
        if entity or attribute:
            texts.append(f"{entity or ''} {attribute or ''}")
        return CatalogRouteEntry(
            block_id=block_id,
            unit_id=unit_id,
            doc_id=str(unit.get("doc_id", "")),
            texts=tuple(dict.fromkeys(texts)) or (unit_id,),
            event_id=first("event_id"),
            entity_id=entity,
            attribute=attribute,
            namespace=first("namespace") or document.get("namespace"),
            metadata=metadata,
        )

    def sync_mapping(self, mapping: MappingSnapshot, *, force: bool = False) -> bool:
        if not force and mapping.generation == self._generation and mapping.version_id == self._version_id:
            return False
        entries: list[CatalogRouteEntry] = []
        for unit_id, block_id in sorted(mapping.unit_to_block.items()):
            unit = mapping.units.get(unit_id) or {"unit_id": unit_id, "doc_id": ""}
            document = mapping.documents.get(unit.get("doc_id", ""), {})
            entries.append(self._entry(unit_id, block_id, unit, document))
        self._entries = tuple(entries)
        indices: dict[str, dict[str, set[str]]] = {
            name: defaultdict(set)
            for name in ("event_id", "doc_id", "unit_id", "entity_id", "attribute", "namespace")
        }
        for entry in entries:
            for name in indices:
                value = entry.unit_id if name == "unit_id" else getattr(entry, name)
                if value:
                    indices[name][normalize_identity(str(value))].add(entry.block_id)
        self._indices = indices
        self._semantic = InvertedBM25Index(entries) if entries else None
        self._generation = mapping.generation
        self._version_id = mapping.version_id
        return True

    def _decision(
        self,
        request: RouteRequest,
        started: int,
        *,
        block_id: str | None = None,
        candidates: Iterable[RankedCandidate] = (),
        reason: str,
        matched_by: Iterable[str] = (),
        score: float = 0.0,
        margin: float = 0.0,
    ) -> RouteDecision:
        return RouteDecision(
            request=request,
            block_ids=(block_id,) if block_id else (),
            candidates=tuple(candidates),
            fallback=block_id is None,
            reason=reason,
            matched_by=tuple(matched_by),
            catalog_generation=self._generation,
            document_version=self._version_id,
            score=float(score),
            margin=float(margin),
            threshold=self.threshold,
            margin_threshold=self.margin_threshold,
            latency_ms=(time.perf_counter_ns() - started) / 1_000_000.0,
        )

    def route(
        self,
        mapping: MappingSnapshot,
        request: RouteRequest | None = None,
        **kwargs: Any,
    ) -> RouteDecision:
        started = time.perf_counter_ns()
        if request is not None and kwargs:
            raise ValueError("pass request or keyword fields, not both")
        request = request or RouteRequest(**kwargs)
        self.sync_mapping(mapping)

        exact_names = ("event_id", "doc_id", "unit_id")
        supplied = [
            (name, normalize_identity(getattr(request, name)))
            for name in exact_names
            if getattr(request, name)
        ]
        if supplied:
            found = [(name, set(self._indices[name].get(value, set()))) for name, value in supplied]
            recognized = [(name, values) for name, values in found if values]
            if recognized and len(recognized) != len(found):
                return self._decision(
                    request, started, reason="selector_conflict", matched_by=[n for n, _ in recognized]
                )
            if recognized:
                matches = set.intersection(*(values for _, values in recognized))
                if not matches:
                    return self._decision(
                        request, started, reason="selector_conflict", matched_by=[n for n, _ in recognized]
                    )
                if len(matches) == 1:
                    return self._decision(
                        request, started, block_id=next(iter(matches)),
                        reason="exact_match", matched_by=[n for n, _ in recognized],
                    )
                return self._decision(
                    request,
                    started,
                    reason="insufficient_identity" if supplied == [("doc_id", supplied[0][1])] else "ambiguity",
                    matched_by=[n for n, _ in recognized],
                )
            if not request.query and not request.entity_id and not request.attribute:
                return self._decision(request, started, reason="no_match")

        allowed = {entry.block_id for entry in self._entries}
        filters: list[str] = []
        for name in ("doc_id", "namespace"):
            value = normalize_identity(getattr(request, name))
            if value:
                selected = set(self._indices[name].get(value, set()))
                if not selected:
                    return self._decision(request, started, reason="no_match")
                allowed &= selected
                filters.append(name)

        entity, attribute = normalize_identity(request.entity_id), normalize_identity(request.attribute)
        if entity or attribute:
            if not entity or not attribute:
                return self._decision(request, started, reason="insufficient_identity", matched_by=filters)
            structured = (
                set(self._indices["entity_id"].get(entity, set()))
                & set(self._indices["attribute"].get(attribute, set()))
                & allowed
            )
            if len(structured) == 1:
                return self._decision(
                    request, started, block_id=next(iter(structured)),
                    reason="structured_match", matched_by=filters + ["entity_id", "attribute"],
                )
            if len(structured) > 1:
                return self._decision(
                    request, started, reason="ambiguity", matched_by=filters + ["entity_id", "attribute"]
                )
            if not request.query:
                return self._decision(
                    request, started, reason="no_match", matched_by=filters + ["entity_id", "attribute"]
                )

        query = request.query.strip()
        if not query:
            return self._decision(request, started, reason="insufficient_identity", matched_by=filters)
        normalized_query = normalize_identity(query)
        pronouns = {"it", "its", "they", "their", "he", "she", "this", "that", "它", "其", "他", "她", "这个", "那个"}
        words = re.findall(r"[^\W_]+", normalized_query, re.UNICODE)
        if len(words) <= 2 and any(word in pronouns for word in words):
            return self._decision(request, started, reason="insufficient_identity", matched_by=filters)
        if self._semantic is None:
            return self._decision(request, started, reason="no_match", matched_by=filters)

        candidates = self._semantic.rank(query, allowed_blocks=allowed, top_k=self.top_k_report)
        if not candidates:
            return self._decision(request, started, reason="no_match", matched_by=filters)
        score = candidates[0].score
        second = candidates[1].score if len(candidates) > 1 else 0.0
        margin = score - second
        if score < self.threshold:
            return self._decision(
                request, started, candidates=candidates, reason="low_score",
                matched_by=filters, score=score, margin=margin,
            )
        if margin < self.margin_threshold:
            return self._decision(
                request, started, candidates=candidates, reason="low_margin",
                matched_by=filters, score=score, margin=margin,
            )
        return self._decision(
            request, started, block_id=candidates[0].block_id, candidates=candidates,
            reason="semantic_match", matched_by=filters + ["semantic"], score=score, margin=margin,
        )
