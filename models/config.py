"""Published hyperparameters shared by Qwen and Llama."""

ANCHOR_PROMPTS = [
    "What is the first named person, system, or concept mentioned in the records?",
    "What specific dataset, location, or object is described in the records?",
    "What numerical quantity, date, or time period is stated in the records?",
    "What is the main topic of the first paragraph of the records?",
    "What specific entity or fact is mentioned near the end of the records?",
]

anchors = tuple(ANCHOR_PROMPTS)
hp = dict(
    rank=32, alpha=64.0, lr=0.0002, steps=120, eos_weight=3.0, kl_coef=8.0, l2_coef=0.05
)
kv = dict(prefix_length=32, lr=0.05, steps=144, kl_coef=10.0, l2_coef=1.0)
