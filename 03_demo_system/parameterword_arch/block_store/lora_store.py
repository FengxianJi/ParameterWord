"""Atomic CoW safetensors store for cross-layer logical LoRA blocks.

Never overwrites parent blocks; every load verifies SHA-256 integrity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ..shared.schemas import BlockManifest, LayerGeometry


class TensorBlockIntegrityError(RuntimeError):
    pass


def _safe_fsync(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError:
        pass


class LoRABlockStore:
    """Immutable copy-on-write safetensors store for LoRA blocks."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(block_id: str) -> str:
        return hashlib.sha256(block_id.encode("utf-8")).hexdigest()

    def _directory(self, block_id: str) -> Path:
        return self.root / self._safe_name(block_id)

    def artifact_path(self, block_id: str) -> Path:
        return self._directory(block_id) / "adapter.safetensors"

    @staticmethod
    def _checksum(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _geometry(tensors: dict[str, torch.Tensor]) -> tuple[int, list[LayerGeometry]]:
        layer_names = sorted(
            key[: -len(".lora_A")] for key in tensors if key.endswith(".lora_A")
        )
        if not layer_names:
            raise ValueError("a logical block needs at least one layer pair")
        geometries: list[LayerGeometry] = []
        ranks: set[int] = set()
        expected_keys: set[str] = set()
        for layer_name in layer_names:
            a_key, b_key = f"{layer_name}.lora_A", f"{layer_name}.lora_B"
            expected_keys.update((a_key, b_key))
            if b_key not in tensors:
                raise ValueError(f"missing tensor: {b_key}")
            a, b = tensors[a_key], tensors[b_key]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(
                    f"invalid LoRA geometry for {layer_name}: A={a.shape}, B={b.shape}"
                )
            rank = int(a.shape[0])
            ranks.add(rank)
            geometries.append(
                LayerGeometry(
                    layer_name=layer_name,
                    in_features=int(a.shape[1]),
                    out_features=int(b.shape[0]),
                    rank=rank,
                )
            )
        unexpected = set(tensors).difference(expected_keys)
        if unexpected:
            raise ValueError(f"unexpected tensor keys: {sorted(unexpected)}")
        if len(ranks) != 1:
            raise ValueError(f"all aligned layers must use one rank, found {sorted(ranks)}")
        return ranks.pop(), geometries

    def prepare(
        self,
        block_id: str,
        tensors: dict[str, torch.Tensor],
        *,
        model_namespace: str,
        model_fingerprint: str,
        alpha: float,
        owner_unit_version: str | None = None,
        parent_block_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BlockManifest:
        destination = self._directory(block_id)
        if destination.exists():
            raise ValueError(f"tensor block already exists: {block_id}")
        normalized = {
            key: value.detach().cpu().contiguous() for key, value in tensors.items()
        }
        rank, geometries = self._geometry(normalized)
        dtypes = {
            str(value.dtype).removeprefix("torch.") for value in normalized.values()
        }
        if len(dtypes) != 1:
            raise ValueError(
                f"all aligned tensors must use one dtype, found {sorted(dtypes)}"
            )

        temporary = Path(
            tempfile.mkdtemp(prefix=f".{destination.name}-", dir=self.root)
        )
        try:
            tensor_path = temporary / "adapter.safetensors"
            save_file(normalized, str(tensor_path))
            with tensor_path.open("rb") as stream:
                _safe_fsync(stream.fileno())
            manifest = BlockManifest(
                block_id=block_id,
                carrier="lora",
                model_namespace=model_namespace,
                model_fingerprint=model_fingerprint,
                rank=rank,
                alpha=float(alpha),
                dtype=dtypes.pop(),
                layers=geometries,
                checksum=self._checksum(tensor_path),
                owner_unit_version=owner_unit_version,
                parent_block_id=parent_block_id,
                metadata=dict(metadata or {}),
            )
            manifest_path = temporary / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with manifest_path.open("rb") as stream:
                _safe_fsync(stream.fileno())
            os.replace(temporary, destination)
            return manifest
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def contains(self, block_id: str) -> bool:
        directory = self._directory(block_id)
        return (directory / "adapter.safetensors").is_file() and (
            directory / "manifest.json"
        ).is_file()

    def manifest(self, block_id: str) -> BlockManifest:
        value = json.loads(
            (self._directory(block_id) / "manifest.json").read_text(encoding="utf-8")
        )
        return BlockManifest.from_dict(value)

    def list_manifests(self) -> list[BlockManifest]:
        result: list[BlockManifest] = []
        for manifest_path in sorted(self.root.glob("*/manifest.json")):
            try:
                result.append(BlockManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return result

    def load(
        self, block_id: str, *, device: str | torch.device = "cpu"
    ) -> dict[str, torch.Tensor]:
        self.verify(block_id)
        return load_file(
            str(self._directory(block_id) / "adapter.safetensors"), device=str(device)
        )

    def verify(self, block_id: str) -> None:
        if not self.contains(block_id):
            raise TensorBlockIntegrityError(f"missing tensor block artifact: {block_id}")
        manifest = self.manifest(block_id)
        actual = self._checksum(self.artifact_path(block_id))
        if actual != manifest.checksum:
            raise TensorBlockIntegrityError(f"tensor block checksum mismatch: {block_id}")

    def _write_manifest(self, block_id: str, manifest: BlockManifest) -> None:
        destination = self._directory(block_id) / "manifest.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with temporary.open("rb") as stream:
            _safe_fsync(stream.fileno())
        os.replace(temporary, destination)

    def set_state(self, block_id: str, state: str) -> None:
        manifest = self.manifest(block_id)
        manifest.state = state
        self._write_manifest(block_id, manifest)

    def bind_owner(self, block_id: str, owner_unit_version: str) -> None:
        manifest = self.manifest(block_id)
        if manifest.owner_unit_version not in (None, owner_unit_version):
            raise ValueError(
                f"block {block_id} already belongs to {manifest.owner_unit_version}"
            )
        manifest.owner_unit_version = owner_unit_version
        self._write_manifest(block_id, manifest)

    def discard(self, block_id: str) -> None:
        directory = self._directory(block_id)
        if directory.parent != self.root:
            raise ValueError("refusing to discard outside tensor store")
        shutil.rmtree(directory, ignore_errors=True)
