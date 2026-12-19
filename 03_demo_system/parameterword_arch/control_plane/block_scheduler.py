"""Ordered document edits backed by immutable LoRA blocks and one CoW commit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from ..block_store.lora_store import LoRABlockStore
from ..shared.text_utils import content_hash, digest
from .cow_catalog import CatalogConflictError, CoWCatalog
from .head_storage import exclusive_file_lock


class CapacityError(ValueError):
    """The edit cannot fit within the configured active document slots."""


class ProbeRejected(RuntimeError):
    """The proposed document failed validation and was not published."""


@dataclass(frozen=True)
class Block:
    unit_id: str
    content: str
    slot: int
    position: int
    block_role: str = "local"
    block_id: str | None = None


@dataclass(frozen=True)
class Edit:
    kind: str
    index: int = 0
    stop: int | None = None
    text: tuple[str, ...] = ()
    version: str | None = None
    span: tuple[int, int] | None = None


class BlockScheduler:
    """Map ordered document units to fixed-width logical rank slots.

    Slot 0 is reserved for document-wide information. Reusing a logical slot
    never overwrites the immutable artifact it held in an earlier version.
    """

    def __init__(
        self,
        catalog: CoWCatalog,
        store: LoRABlockStore,
        *,
        slots: int,
        rank: int,
        capacity: int,
        measure: Callable[[str], int],
        summarize: Callable[[tuple[str, ...]], str],
    ) -> None:
        if min(slots, rank, capacity) < 1 or catalog.carrier != "lora":
            raise ValueError("a LoRA catalog and positive slot, rank, and capacity limits are required")
        self.catalog = catalog
        self.store = store
        self.slots = slots
        self.rank = rank
        self.capacity = capacity
        self.measure = measure
        self.summarize = summarize

    def read(self, doc_id: str, version: str | None = None) -> tuple[Block, ...]:
        self.catalog.reload()
        mapping = (
            self.catalog.pinned_mapping(version) if version is not None else self.catalog.active_mapping()
        )
        records = []
        for unit_id, block_id in mapping.unit_to_block.items():
            meta = mapping.units[unit_id]
            if meta["doc_id"] != doc_id:
                continue
            if "block_role" not in meta:
                raise CatalogConflictError(f"document has unmanaged units: {doc_id}")
            if (
                meta["capacity"] != self.capacity or meta["slot_count"] != self.slots
                or meta["rank_range"] != [meta["slot"] * self.rank, (meta["slot"] + 1) * self.rank]
            ):
                raise ValueError("scheduler geometry differs from the persisted layout")
            records.append(Block(unit_id, meta["content"], meta["slot"], meta["position"],
                                 meta["block_role"], block_id))
        return tuple(sorted(records, key=lambda block: block.position))

    def _split(self, text: str) -> list[str]:
        if not text:
            raise ValueError("an edit unit must contain text")
        parts = []
        while self.measure(text) > self.capacity:
            low, high = 1, len(text) - 1
            prefix = 0
            while low <= high:
                middle = (low + high) // 2
                if self.measure(text[:middle]) <= self.capacity:
                    prefix = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if not prefix:
                raise CapacityError("a single character exceeds block capacity")
            boundary = 1 + max(text.rfind(delimiter, 0, prefix) for delimiter in (" ", "\n", "\t"))
            if boundary >= prefix // 2 and boundary > 0 and self.measure(text[:boundary]) <= self.capacity:
                prefix = boundary
            parts.append(text[:prefix])
            text = text[prefix:]
        return [*parts, text]

    def plan(self, doc_id: str, edit: Edit, expected_version: str) -> tuple[Block, ...]:
        old = self.read(doc_id, expected_version)
        local = [block for block in old if block.block_role == "local"]
        global_block = next((block for block in old if block.block_role == "global"), None)
        index = edit.index
        if edit.kind == "move":
            if edit.stop is None or not 0 <= index < len(local) or not 0 <= edit.stop < len(local):
                raise IndexError("move position outside document")
            local.insert(edit.stop, local.pop(index))
            index, stop, texts = 0, 0, ()
        elif edit.span is not None:
            if edit.kind not in {"insert", "replace", "delete"} or not 0 <= index < len(local):
                raise ValueError("a character span requires an active unit and a text edit")
            start, end = edit.span
            content = local[index].content
            if not 0 <= start <= end <= len(content) or (edit.kind == "insert" and start != end):
                raise ValueError("invalid character span")
            insertion = "" if edit.kind == "delete" else "".join(edit.text)
            if edit.kind != "delete" and not insertion:
                raise ValueError("a span insertion or replacement requires text")
            result = content[:start] + insertion + content[end:]
            stop, texts = index + 1, (result,) if result else ()
        elif edit.kind == "import":
            if local:
                raise CatalogConflictError("document already has active units")
            stop, texts = 0, edit.text
        elif edit.kind in {"append", "insert", "copy", "reactivate"}:
            if edit.kind == "append":
                index = len(local)
            if not 0 <= index <= len(local):
                raise IndexError("insertion position outside document")
            stop, texts = index, edit.text
            if edit.kind in {"copy", "reactivate"}:
                historical = (
                    self.read(doc_id, edit.version) if edit.version is not None else tuple(local)
                )
                source = [block for block in historical if block.block_role == "local"]
                if edit.stop is None or not 0 <= edit.stop < len(source):
                    raise IndexError("source position outside document")
                source_block = source[edit.stop]
                if edit.kind == "copy":
                    texts = (source_block.content,)
                else:
                    if edit.version is None or any(block.unit_id == source_block.unit_id for block in local):
                        raise CatalogConflictError("reactivation requires a historical, currently inactive unit")
                    texts = ()
        elif edit.kind in {"replace", "delete", "deactivate"}:
            stop = index + 1 if edit.stop is None else edit.stop
            if not 0 <= index < stop <= len(local):
                raise IndexError("edit range outside document")
            texts = edit.text if edit.kind == "replace" else ()
        else:
            raise ValueError(f"unknown document edit: {edit.kind}")

        if edit.span is None and edit.kind in {"import", "append", "insert", "replace"} and not texts:
            raise ValueError("edit requires replacement text")
        parts = [part for text in texts for part in self._split(text)]
        previous = local[index:stop]
        new = [
            replace(previous[i], content=part,
                    block_id=previous[i].block_id if part == previous[i].content else None)
            if i < len(previous) else Block(uuid4().hex, part, -1, 0)
            for i, part in enumerate(parts)
        ]
        if edit.kind == "reactivate":
            occupied = {block.slot for block in local}
            preferred = source_block.slot if source_block.slot not in occupied else -1
            new = [replace(source_block, slot=preferred)]

        layout = local[:index] + new + local[stop:]
        free = set(range(1, self.slots + 1)) - {block.slot for block in layout}
        if len(layout) > self.slots:
            raise CapacityError(f"edit needs {len(layout)} local blocks, budget is {self.slots}")
        for i, block in enumerate(layout):
            if block.slot == -1:
                left = layout[i - 1].slot if i else -1
                right = next((peer.slot for peer in layout[i + 1:] if peer.slot > 0), 1)
                anchor = left if left > 0 else right
                slot = min(free, key=lambda candidate: (abs(candidate - anchor), candidate))
                free.remove(slot)
                block = replace(block, slot=slot)
            layout[i] = replace(block, position=i)
        if layout:
            summary = self.summarize(tuple(block.content for block in layout))
            if not summary or self.measure(summary) > self.capacity:
                raise CapacityError("global information exceeds its reserved block")
            if global_block is None:
                global_block = Block(f"{doc_id}/global", summary, 0, -1, "global")
            elif summary != global_block.content:
                global_block = replace(global_block, content=summary, block_id=None)
            layout.insert(0, global_block)
        return tuple(layout)

    def apply(
        self,
        doc_id: str,
        edit: Edit,
        *,
        expected_version: str,
        txn_id: str,
        write: Callable[[Block], tuple[dict[str, Any], float]],
        probe: Callable[[tuple[Block, ...]], bool],
        crash_at: str | None = None,
    ) -> str:
        if not doc_id or not txn_id:
            raise ValueError("doc_id and txn_id must be nonempty")
        with exclusive_file_lock(self.catalog.staging_lock_path):
            fingerprint = digest([doc_id, expected_version, asdict(edit), self.slots, self.rank, self.capacity])
            replay = self.catalog.ordered_edit_version(txn_id, fingerprint)
            if replay is not None:
                return replay
            if self.catalog.head != expected_version:
                raise CatalogConflictError(f"expected version {expected_version!r} but head is {self.catalog.head!r}")
            layout = self.plan(doc_id, edit, expected_version)
            original = {block.unit_id: block for block in self.read(doc_id, expected_version)}
            staged = {}
            prepared = []
            try:
                for block in layout:
                    if block.block_id is None:
                        tensors, alpha = write(block)
                        block_id = uuid4().hex
                        parent = original.get(block.unit_id)
                        manifest = self.store.prepare(
                            block_id, tensors,
                            alpha=alpha,
                            model_namespace=self.catalog.model_namespace,
                            model_fingerprint=self.catalog.model_fingerprint,
                            parent_block_id=parent.block_id if parent else None,
                            metadata={"unit_id": block.unit_id, "doc_id": doc_id,
                                      "content_hash": content_hash(block.content)},
                        )
                        staged[block_id] = manifest.to_dict()
                        block = replace(block, block_id=block_id)
                    manifest = self.store.manifest(block.block_id)
                    if (
                        manifest.rank != self.rank or manifest.model_namespace != self.catalog.model_namespace
                        or manifest.model_fingerprint != self.catalog.model_fingerprint
                        or manifest.metadata.get("unit_id") != block.unit_id
                        or manifest.metadata.get("doc_id") != doc_id
                        or manifest.metadata.get("content_hash") != content_hash(block.content)
                    ):
                        raise ValueError(f"incompatible block: {block.block_id}")
                    self.store.verify(block.block_id)
                    prepared.append(block)
                if not probe(tuple(prepared)):
                    self.catalog.audit_log.record_governance(
                        operation="ordered_edit", status="probe_rejected", version_id=expected_version,
                        txn_id=txn_id, detail={"doc_id": doc_id, "edit": edit.kind},
                    )
                    raise ProbeRejected(edit.kind)
                units = [
                    {**asdict(block), "rank_range": [block.slot * self.rank, (block.slot + 1) * self.rank],
                     "capacity": self.capacity, "slot_count": self.slots}
                    for block in prepared
                ]
                return self.catalog.commit_ordered_edit(
                    doc_id=doc_id, units=units, new_blocks=staged, expected_version=expected_version,
                    txn_id=txn_id, payload_digest=fingerprint, edit=edit.kind, crash_at=crash_at,
                )
            finally:
                # A crash or an audit failure can happen after the head was published.
                # Only discard this invocation's staged IDs absent from every version.
                live = self.catalog.reload().referenced_block_ids()
                for block_id in staged.keys() - live:
                    self.store.discard(block_id)


def open_lora_scheduler(
    root: Path,
    *,
    model: str,
    fingerprint: str,
    slots: int,
    rank: int,
    capacity: int,
    measure: Callable[[str], int],
    summarize: Callable[[tuple[str, ...]], str],
) -> BlockScheduler:
    catalog = CoWCatalog(root / "catalog", workspace_id="investllm", carrier="lora",
                         model_namespace=model, model_fingerprint=fingerprint)
    return BlockScheduler(catalog, LoRABlockStore(root / "blocks"), slots=slots, rank=rank,
                          capacity=capacity, measure=measure, summarize=summarize)
