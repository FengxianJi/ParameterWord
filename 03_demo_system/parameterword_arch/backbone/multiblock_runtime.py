"""Atomic multi-layer Block installation and request-scoped activation/restore."""

from __future__ import annotations

import hashlib
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Executor, Future
from contextlib import ExitStack, contextmanager
from typing import Any, TypeVar

import torch

from ..shared.schemas import RequestExecutionContext
from .lora_runtime import BlockedLoRALinear

T = TypeVar("T")


class MultiBlockRuntime:
    """Install many Blocks while exposing at most one to each request."""

    def __init__(self, layers: Mapping[str, BlockedLoRALinear]) -> None:
        if not layers:
            raise ValueError("at least one routed LoRA layer is required")
        self.layers = dict(layers)
        self.runtime_id = f"pw:runtime:{uuid.uuid4().hex}"
        self._lock = threading.RLock()
        self._installed: set[str] = set()
        self._retired: set[str] = set()
        self._references: Counter[str] = Counter()
        for runtime in self.layers.values():
            runtime.set_active(())
        self._base_hashes = self.base_weight_hashes()

    @staticmethod
    def _hash(tensor: torch.Tensor) -> str:
        value = tensor.detach().cpu().contiguous()
        h = hashlib.sha256()
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def base_weight_hashes(self) -> dict[str, str]:
        return {
            name: self._hash(runtime.base.weight)
            for name, runtime in sorted(self.layers.items())
        }

    @property
    def base_weight_zero_drift(self) -> bool:
        return self.base_weight_hashes() == self._base_hashes

    @staticmethod
    def _tensor_pairs(
        tensors: Mapping[str, torch.Tensor],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        names = {key[: -len(".lora_A")] for key in tensors if key.endswith(".lora_A")}
        expected = {f"{name}.lora_A" for name in names} | {
            f"{name}.lora_B" for name in names
        }
        if not names or set(tensors) != expected:
            raise ValueError("tensor keys must be complete aligned .lora_A/.lora_B pairs")
        return {
            name: (tensors[f"{name}.lora_A"], tensors[f"{name}.lora_B"])
            for name in names
        }

    def install(
        self,
        block_id: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        alpha: float,
        parameter_dtype: torch.dtype | None = None,
    ) -> None:
        pairs = self._tensor_pairs(tensors)
        if set(pairs) != set(self.layers):
            raise ValueError(
                f"Block layer set mismatch: expected {sorted(self.layers)}, found {sorted(pairs)}"
            )
        with self._lock:
            if block_id in self._installed:
                raise ValueError(f"Block already installed: {block_id}")
            installed_layers: list[BlockedLoRALinear] = []
            try:
                for name, runtime in self.layers.items():
                    a, b = pairs[name]
                    runtime.install(
                        block_id, a, b, alpha=alpha, parameter_dtype=parameter_dtype
                    )
                    installed_layers.append(runtime)
                self._installed.add(block_id)
                self._retired.discard(block_id)
            except Exception:
                for runtime in reversed(installed_layers):
                    if block_id in runtime.installed_blocks:
                        runtime.uninstall(block_id)
                raise

    def _uninstall_now(self, block_id: str) -> None:
        for runtime in self.layers.values():
            if block_id in runtime.installed_blocks:
                runtime.uninstall(block_id)
        self._installed.discard(block_id)
        self._retired.discard(block_id)
        self._references.pop(block_id, None)

    def retire(self, block_id: str) -> bool:
        """Prevent new use; return True when physical removal was immediate."""
        with self._lock:
            if block_id not in self._installed:
                raise KeyError(f"Block is not installed: {block_id}")
            self._retired.add(block_id)
            if self._references[block_id] == 0:
                self._uninstall_now(block_id)
                return True
            return False

    @property
    def installed_blocks(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._installed))

    @property
    def retired_blocks(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._retired))

    @property
    def active_references(self) -> dict[str, int]:
        with self._lock:
            return {k: v for k, v in sorted(self._references.items()) if v}

    @property
    def active_state_empty(self) -> bool:
        return not self.active_references and all(
            runtime.active_blocks == () and runtime.default_active_blocks == ()
            for runtime in self.layers.values()
        )

    def context(
        self,
        block_id: str | None,
        *,
        request_id: str | None = None,
        document_version: str | None = None,
        route_reason: str | None = None,
    ) -> RequestExecutionContext:
        with self._lock:
            if block_id is not None and (
                block_id not in self._installed or block_id in self._retired
            ):
                raise KeyError(f"Block unavailable for new request: {block_id}")
        return RequestExecutionContext(
            self.runtime_id,
            request_id or f"pw:request:{uuid.uuid4().hex}",
            block_id,
            document_version,
            route_reason,
        )

    @contextmanager
    def activate(
        self, context: RequestExecutionContext
    ) -> Iterator[RequestExecutionContext]:
        if context.runtime_id != self.runtime_id:
            raise ValueError("execution context belongs to another runtime")
        block_id = context.block_id
        with self._lock:
            if block_id is not None:
                if block_id not in self._installed or block_id in self._retired:
                    raise KeyError(f"Block unavailable for request: {block_id}")
                self._references[block_id] += 1
        try:
            with ExitStack() as stack:
                selection = () if block_id is None else (block_id,)
                for runtime in self.layers.values():
                    stack.enter_context(runtime.using_blocks(selection))
                yield context
        finally:
            with self._lock:
                if block_id is not None:
                    self._references[block_id] -= 1
                    if self._references[block_id] <= 0:
                        self._references.pop(block_id, None)
                        if block_id in self._retired:
                            self._uninstall_now(block_id)

    def execute(
        self,
        context: RequestExecutionContext,
        function: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        with self.activate(context):
            return function(*args, **kwargs)

    def submit(
        self,
        executor: Executor,
        context: RequestExecutionContext,
        function: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> Future[T]:
        return executor.submit(self.execute, context, function, *args, **kwargs)

    def forward_layer(self, layer_name: str, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers[layer_name](inputs)

    def audit_state(self) -> dict[str, Any]:
        return {
            "runtime_id": self.runtime_id,
            "installed_blocks": list(self.installed_blocks),
            "retired_blocks": list(self.retired_blocks),
            "active_references": self.active_references,
            "layer_active": {
                name: list(runtime.active_blocks)
                for name, runtime in self.layers.items()
            },
            "layer_default_active": {
                name: list(runtime.default_active_blocks)
                for name, runtime in self.layers.items()
            },
            "base_weight_zero_drift": self.base_weight_zero_drift,
        }
