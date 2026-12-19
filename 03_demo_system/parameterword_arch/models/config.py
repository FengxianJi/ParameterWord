"""Published hyperparameters shared by Qwen and Llama."""

from ..validation_plane.lora_writer import ANCHOR_PROMPTS

anchors = tuple(ANCHOR_PROMPTS)
hp = dict(
    rank=32, alpha=64.0, lr=0.0002, steps=120, eos_weight=3.0, kl_coef=8.0, l2_coef=0.05
)
kv = dict(prefix_length=32, lr=0.05, steps=144, kl_coef=10.0, l2_coef=1.0)
