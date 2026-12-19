"""Validation Plane: write-side optimization (PW LoRA v4 / PW KV v7) and pre-commit gating."""

from .gating import (
    GATE_MODES,
    REQUIRED_MANIFEST_FIELDS,
    PreCommitGate,
    TensorProbe,
    TensorValidationError,
    TensorValidationGate,
    check_manifest,
)
from .kv_writer import (
    ANCHOR_PROMPTS as KV_ANCHOR_PROMPTS,
    NULL_CALIB_PROMPTS,
    build_anchor_teachers as build_kv_anchor_teachers,
    calibrate_null_prefix,
    train_event_kv,
)
from .lora_writer import (
    ANCHOR_PROMPTS as LORA_ANCHOR_PROMPTS,
    WriterResult,
    build_anchor_teachers as build_lora_anchor_teachers,
    fit_low_rank_delta,
    train_event_lora,
)
from .span_context import (
    build_multislot_cut,
    build_span_cut,
    edited_document,
    fit_tokens,
    get_stop_token_ids,
    pick_primary_eos,
)

__all__ = [
    "GATE_MODES",
    "KV_ANCHOR_PROMPTS",
    "LORA_ANCHOR_PROMPTS",
    "NULL_CALIB_PROMPTS",
    "PreCommitGate",
    "REQUIRED_MANIFEST_FIELDS",
    "TensorProbe",
    "TensorValidationError",
    "TensorValidationGate",
    "WriterResult",
    "build_kv_anchor_teachers",
    "build_lora_anchor_teachers",
    "build_multislot_cut",
    "build_span_cut",
    "calibrate_null_prefix",
    "check_manifest",
    "edited_document",
    "fit_low_rank_delta",
    "fit_tokens",
    "get_stop_token_ids",
    "pick_primary_eos",
    "train_event_kv",
    "train_event_lora",
]
