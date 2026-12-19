"""Atomic CoW safetensors store for document-conditioned KV prefix blocks."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ..shared.text_utils import digest, file_sha


class KVBlockIntegrityError(RuntimeError):
    pass


def _safe_fsync(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError:
        pass


def _fsync_dir(folder: Path) -> None:
    if sys.platform == "win32":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class KVBlockStore:
    """Immutable CoW safetensors store for raw KV prefix tensors."""

    def __init__(self, root: str | Path, *, expected_prefix_shape: tuple[int, int, int, int, int] | None = None) -> None:
        """``expected_prefix_shape`` = (num_attention_layers, 2, 1, kv_heads, head_dim)."""
        self.root = Path(root)
        self.blocks_dir = self.root / "blocks"
        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        self.expected_prefix_shape = expected_prefix_shape

    def check_raw(self, raw: torch.Tensor) -> None:
        if raw.ndim != 6 or raw.shape[-2] < 1 or not raw.is_floating_point() or not torch.isfinite(raw).all():
            raise ValueError("invalid generated KV tensor")
        if self.expected_prefix_shape is not None:
            n_layers, kv_dim, batch, kv_heads, head_dim = self.expected_prefix_shape
            if tuple(raw.shape[:4]) != (n_layers, kv_dim, batch, kv_heads) or raw.shape[-1] != head_dim:
                raise ValueError("invalid generated KV tensor geometry")

    def prepare(
        self,
        *,
        doc_id: str,
        unit_id: str,
        content: str,
        raw: torch.Tensor,
        generator_fingerprint: str,
    ) -> tuple[str, dict[str, Any]]:
        if not doc_id or not unit_id or not isinstance(content, str) or not content:
            raise ValueError("empty document/unit/content")
        self.check_raw(raw)
        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        temp = self.blocks_dir / f".prepare-{os.getpid()}-{time.time_ns()}"
        tensor = raw.detach().cpu().contiguous()
        save_file({"raw_kv": tensor}, str(temp))
        with temp.open("rb") as stream:
            _safe_fsync(stream.fileno())
        entry: dict[str, Any] = {
            "doc_id": doc_id,
            "unit_id": unit_id,
            "content": content,
            "content_hash": digest(content),
            "sha256": file_sha(temp),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "generator_fingerprint": generator_fingerprint,
        }
        block_id = digest(entry)
        entry["file"] = f"blocks/{block_id}.safetensors"
        path = self.root / entry["file"]
        if path.exists():
            if file_sha(path) != entry["sha256"]:
                temp.unlink(missing_ok=True)
                raise KVBlockIntegrityError("existing KV block is corrupt")
            temp.unlink()
        else:
            os.replace(temp, path)
        _fsync_dir(self.blocks_dir)
        return block_id, entry

    def verify_entry(self, block_id: str, entry: dict[str, Any]) -> None:
        if block_id != digest({k: v for k, v in entry.items() if k != "file"}):
            raise KVBlockIntegrityError("block metadata binding mismatch")
        if entry.get("file") != f"blocks/{block_id}.safetensors":
            raise KVBlockIntegrityError("unsafe block path")
        path = self.root / entry["file"]
        if not path.is_file() or file_sha(path) != entry["sha256"]:
            raise KVBlockIntegrityError("KV tensor integrity mismatch")
        data = load_file(str(path), device="cpu")
        if set(data) != {"raw_kv"}:
            raise KVBlockIntegrityError("unexpected KV payload")
        raw = data["raw_kv"]
        self.check_raw(raw)
        if list(raw.shape) != entry["shape"] or str(raw.dtype) != entry["dtype"]:
            raise KVBlockIntegrityError("KV metadata/geometry mismatch")
        if digest(entry["content"]) != entry["content_hash"]:
            raise KVBlockIntegrityError("source content hash mismatch")

    def load(self, block_id: str, entry: dict[str, Any] | None = None, *, device: str = "cpu") -> torch.Tensor:
        if entry is not None:
            self.verify_entry(block_id, entry)
        path = self.blocks_dir / f"{block_id}.safetensors"
        if not path.is_file():
            raise KVBlockIntegrityError(f"missing KV block artifact: {block_id}")
        return load_file(str(path), device=device)["raw_kv"]

    def discard(self, block_id: str) -> None:
        path = self.blocks_dir / f"{block_id}.safetensors"
        if path.exists():
            path.unlink()
