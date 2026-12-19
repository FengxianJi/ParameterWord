"""Frozen LLM Backbone and request-scoped activation/restore runtimes."""

from .hf_backbone import HFBackbone
from .kv_backbone import (
    DocToKV,
    KVBackbone,
    KVEngineWithLoRA,
    KVGeometry,
    PerceiverBlock,
    clone_base_cache,
    encode_document,
    forward_logits_tail,
    fresh_cache,
    generate_with_prefix,
    position_keys,
    splice_prefix_cache,
    text_backbone,
)
from .lora_runtime import BlockedLoRALinear
from .multiblock_runtime import MultiBlockRuntime

__all__ = [
    "BlockedLoRALinear",
    "DocToKV",
    "HFBackbone",
    "KVBackbone",
    "KVEngineWithLoRA",
    "KVGeometry",
    "MultiBlockRuntime",
    "PerceiverBlock",
    "clone_base_cache",
    "encode_document",
    "forward_logits_tail",
    "fresh_cache",
    "generate_with_prefix",
    "position_keys",
    "splice_prefix_cache",
    "text_backbone",
]
