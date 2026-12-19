"""Layerwise rank-eight adapter generation for PW-LoRA (D2L_train)."""

import torch
from torch.nn import functional as F

SCALE = 2 * 8**1.5


def hypernetwork(features, weights, mask=None):
    """Unpacked SDPA equivalent of the upstream Perceiver cross-attention path."""
    used = set()

    def weight(name):
        used.add(name)
        return weights[name]

    def mlp(x, prefix):
        gate = F.linear(x, weight(prefix + "gate_proj.weight"))
        up = F.linear(x, weight(prefix + "up_proj.weight"))
        return F.linear(F.silu(gate) * up, weight(prefix + "down_proj.weight"))

    def rms(x, prefix):
        return F.rms_norm(x, (512,), weight(prefix + ".weight"), eps=1e-6)

    base = "aggregator.perceiver."
    batched = features.ndim == 4
    if batched:
        batch, layers = features.shape[:2]
        features = features.flatten(0, 1)
        mask = mask.bool().repeat_interleave(layers, 0)[:, None, None, :]
    context = mlp(features.float(), base + "modality_projection.")
    for stage, depth in [("encoder", 9), ("decoder", 1)]:
        stem = base + stage + "."
        latent = weight(stem + "latents_q").expand(len(features), -1, -1)
        for i in range(depth):
            prefix = f"{stem}layers.{i}."
            query = rms(latent, prefix + "input_latents_layernorm")
            source = rms(context, prefix + "input_context_layernorm")

            def project(x, key):
                value = F.linear(
                    x, weight(prefix + "self_attn." + key + "_proj.weight")
                )
                return value.unflatten(-1, (-1, 128)).transpose(1, 2)

            attention = F.scaled_dot_product_attention(
                project(query, "q"),
                project(source, "k").repeat_interleave(4, 1),
                project(source, "v").repeat_interleave(4, 1),
                attn_mask=mask if stage == "encoder" else None,
            )
            update = F.linear(
                attention.transpose(1, 2).flatten(2),
                weight(prefix + "self_attn.o_proj.weight"),
            )
            latent = latent + rms(update, prefix + "post_attention_layernorm")
            update = mlp(rms(latent, prefix + "pre_ff_layernorm"), prefix + "mlp.")
            latent = latent + rms(update, prefix + "post_ff_layernorm")
        context = rms(latent, stem + "layernorm")

    if batched:
        context = context.unflatten(0, (batch, layers))

    def normalize(x, i):
        return F.layer_norm(
            x,
            (512,),
            weight(f"layers.0.layers.{i}.weight"),
            weight(f"layers.0.layers.{i}.bias"),
        )

    def mix(x, i):
        return (
            torch.einsum("...lrd,ldh->...lrh", x, weight(f"layers.0.layers.{i}.weight"))
            + weight(f"layers.0.layers.{i}.bias")[0, :, 0]
        )

    residual = mix(F.silu(mix(normalize(context, 0), 1)), 3)
    hidden = F.normalize(context + normalize(residual, 4), dim=-1)
    flat = torch.einsum("...lrd,ldh->...lrh", hidden, weight("head.weight"))
    a, b = flat.split(
        [weights["bias_A.down_proj"].size(-1), weights["bias_B.down_proj"].size(-1)],
        dim=-1,
    )
    a = a * weight("scaler_A.down_proj")[0]
    b = b * weight("scaler_B.down_proj")[0]
    assert set(weights) - used == {"bias_A.down_proj", "bias_B.down_proj"}
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a, b
