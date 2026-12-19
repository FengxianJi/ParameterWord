"""Frozen nn.Linear wrapped with independently addressable LoRA blocks and ContextVar isolation."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn


class _LoRABlock(nn.Module):
    def __init__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        alpha: float,
        trainable: bool,
    ) -> None:
        super().__init__()
        self.lora_A = nn.Parameter(a, requires_grad=trainable)
        self.lora_B = nn.Parameter(b, requires_grad=trainable)
        self.rank = int(a.shape[0])
        self.scale = float(alpha) / self.rank

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        compute_inputs = inputs.to(dtype=self.lora_A.dtype)
        delta = (
            (compute_inputs @ self.lora_A.transpose(0, 1))
            @ self.lora_B.transpose(0, 1)
            * self.scale
        )
        return delta.to(dtype=inputs.dtype)


class BlockedLoRALinear(nn.Module):
    """A frozen Linear plus independently addressable LoRA rank blocks."""

    def __init__(self, base: nn.Linear, *, freeze_base: bool = True) -> None:
        super().__init__()
        self.base = base
        if freeze_base:
            self.base.requires_grad_(False)
        self.blocks = nn.ModuleDict()
        self._keys: dict[str, str] = {}
        self._active: list[str] = []
        self._request_active: ContextVar[tuple[str, ...] | None] = ContextVar(
            f"parameterword_active_blocks_{id(self)}", default=None
        )

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @staticmethod
    def _module_key(block_id: str) -> str:
        return "b_" + hashlib.sha256(block_id.encode("utf-8")).hexdigest()

    def install(
        self,
        block_id: str,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        alpha: float,
        activate: bool = False,
        trainable: bool = False,
        parameter_dtype: torch.dtype | None = None,
    ) -> None:
        if block_id in self._keys:
            raise ValueError(f"block already installed: {block_id}")
        if lora_a.ndim != 2 or lora_a.shape[1] != self.in_features:
            raise ValueError(f"A must be [rank,{self.in_features}], got {tuple(lora_a.shape)}")
        if lora_b.ndim != 2 or lora_b.shape != (self.out_features, lora_a.shape[0]):
            raise ValueError(
                f"B must be [{self.out_features},{lora_a.shape[0]}], got {tuple(lora_b.shape)}"
            )
        key = self._module_key(block_id)
        dtype, device = self.base.weight.dtype, self.base.weight.device
        block_dtype = dtype if parameter_dtype is None else parameter_dtype
        self.blocks[key] = _LoRABlock(
            lora_a.to(device=device, dtype=block_dtype),
            lora_b.to(device=device, dtype=block_dtype),
            alpha=alpha,
            trainable=trainable,
        )
        self._keys[block_id] = key
        if activate:
            self.activate(block_id)

    def uninstall(self, block_id: str) -> None:
        self.deactivate(block_id)
        key = self._keys.pop(block_id)
        del self.blocks[key]

    def activate(self, block_id: str) -> None:
        if block_id not in self._keys:
            raise KeyError(f"block is not installed: {block_id}")
        if block_id not in self._active:
            self._active.append(block_id)

    def deactivate(self, block_id: str) -> None:
        self._active = [item for item in self._active if item != block_id]

    def _validated_block_ids(self, block_ids: Iterable[str]) -> tuple[str, ...]:
        requested = tuple(dict.fromkeys(block_ids))
        missing = set(requested).difference(self._keys)
        if missing:
            raise KeyError(f"blocks are not installed: {sorted(missing)}")
        return requested

    def set_active(self, block_ids: Iterable[str]) -> None:
        self._active = list(self._validated_block_ids(block_ids))

    @contextmanager
    def using_blocks(self, block_ids: Iterable[str]) -> Iterator[tuple[str, ...]]:
        """Temporarily override active Blocks in the current request context."""
        requested = self._validated_block_ids(block_ids)
        token = self._request_active.set(requested)
        try:
            yield requested
        finally:
            self._request_active.reset(token)

    @property
    def active_blocks(self) -> tuple[str, ...]:
        request_active = self._request_active.get()
        return tuple(self._active) if request_active is None else request_active

    @property
    def default_active_blocks(self) -> tuple[str, ...]:
        return tuple(self._active)

    @property
    def installed_blocks(self) -> tuple[str, ...]:
        return tuple(self._keys)

    def block_delta(self, block_id: str, inputs: torch.Tensor) -> torch.Tensor:
        return self.blocks[self._keys[block_id]](inputs)

    def combined_delta(self, inputs: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(
            (*inputs.shape[:-1], self.out_features),
            device=inputs.device,
            dtype=inputs.dtype,
        )
        for block_id in self.active_blocks:
            total = total + self.block_delta(block_id, inputs)
        return total

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        for block_id in self.active_blocks:
            output = output + self.block_delta(block_id, inputs)
        return output

    def export(self, block_id: str) -> tuple[torch.Tensor, torch.Tensor, float]:
        block = self.blocks[self._keys[block_id]]
        return (
            block.lora_A.detach().cpu().contiguous(),
            block.lora_B.detach().cpu().contiguous(),
            float(block.scale * block.rank),
        )
