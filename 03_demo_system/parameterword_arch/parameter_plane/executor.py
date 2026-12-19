"""Read-side Parameter Plane Executor supporting routed, always-active, and pinned-mapping modes.

Enforces ``Activate & Restore (request-scoped)`` over ``MultiBlockRuntime`` (LoRA)
or ``KVBackbone`` (KV) while strictly respecting Control Plane's ``MappingSnapshot``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

from ..backbone.multiblock_runtime import MultiBlockRuntime
from ..shared.schemas import MappingSnapshot, RouteDecision, RouteRequest
from .router import HybridCatalogRouter


class ParameterPlaneExecutor:
    """Executes read requests against a frozen backbone using at most one routed block."""

    def __init__(
        self,
        *,
        router: HybridCatalogRouter | None = None,
        lora_runtime: MultiBlockRuntime | None = None,
    ) -> None:
        self.router = router or HybridCatalogRouter()
        self.lora_runtime = lora_runtime

    def route_request(self, mapping: MappingSnapshot, request: RouteRequest) -> RouteDecision:
        return self.router.route(mapping, request)

    @contextmanager
    def activate_routed(
        self,
        mapping: MappingSnapshot,
        request: RouteRequest,
    ) -> Iterator[RouteDecision]:
        """Interactive routed mode: Route (|A(q)| <= 1) -> Activate & Restore (request-scoped)."""
        decision = self.route_request(mapping, request)
        block_id = decision.block_ids[0] if decision.block_ids else None
        if self.lora_runtime is not None:
            ctx = self.lora_runtime.context(
                block_id,
                document_version=mapping.version_id,
                route_reason=decision.reason,
            )
            with self.lora_runtime.activate(ctx):
                yield decision
        else:
            yield decision

    @contextmanager
    def activate_pinned(
        self,
        mapping: MappingSnapshot,
        *,
        unit_id: str | None = None,
    ) -> Iterator[str | None]:
        """Benchmark deterministic pinned-mapping mode (F6-F10 / L6-L10) or always-active (F2-F5)."""
        if unit_id is not None:
            block_id = mapping.unit_to_block.get(unit_id)
        else:
            blocks = mapping.block_ids
            block_id = blocks[0] if len(blocks) == 1 else None
        if self.lora_runtime is not None:
            ctx = self.lora_runtime.context(
                block_id,
                document_version=mapping.version_id,
                route_reason="pinned_mapping",
            )
            with self.lora_runtime.activate(ctx):
                yield block_id
        else:
            yield block_id

    def execute_routed(
        self,
        mapping: MappingSnapshot,
        request: RouteRequest,
        fn: Callable[[RouteDecision], Any],
    ) -> Any:
        with self.activate_routed(mapping, request) as decision:
            return fn(decision)
