"""KV prefix geometry, positioning, cache splicing, and frozen KV Backbone."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .hf_backbone import HFBackbone


@dataclass(frozen=True)
class KVGeometry:
    model_type: str
    hidden_size: int
    num_layers: int
    attention_layers: tuple[int, ...]
    kv_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config: Any) -> KVGeometry:
        config = getattr(config, "text_config", config)
        if config.model_type not in ("llama", "qwen3_5_text"):
            raise ValueError(f"unsupported Doc-to-KV architecture: {config.model_type}")
        types = getattr(config, "layer_types", ["full_attention"] * config.num_hidden_layers)
        indices = tuple(i for i, kind in enumerate(types) if kind == "full_attention")
        if not indices:
            raise ValueError("no full-attention layers")
        return cls(
            config.model_type,
            config.hidden_size,
            config.num_hidden_layers,
            indices,
            config.num_key_value_heads,
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
        )


class PerceiverBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        query = query + self.cross(
            self.query_norm(query), self.context_norm(context), self.context_norm(context), need_weights=False
        )[0]
        return query + self.ff(self.ff_norm(query))


class DocToKV(nn.Module):
    """Shared layer-conditioned hypernetwork mapping document activations to KV prefixes."""

    def __init__(self, geometry: KVGeometry, prefix_tokens: int = 20, width: int = 256, depth: int = 2, heads: int = 8) -> None:
        super().__init__()
        if min(prefix_tokens, width, depth, heads) <= 0 or width % heads:
            raise ValueError("invalid hypernetwork geometry")
        self.geometry = geometry
        self.settings = dict(prefix_tokens=prefix_tokens, width=width, depth=depth, heads=heads)
        self.input_norm = nn.LayerNorm(geometry.hidden_size)
        self.project = nn.Linear(geometry.hidden_size, width)
        self.queries = nn.Parameter(torch.randn(prefix_tokens, width) * 0.02)
        self.layers = nn.Parameter(torch.randn(len(geometry.attention_layers), 1, width) * 0.02)
        self.blocks = nn.ModuleList([PerceiverBlock(width, heads) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 2 * geometry.kv_heads * geometry.head_dim)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def configuration(self) -> dict[str, Any]:
        return {
            "geometry": asdict(self.geometry),
            "settings": self.settings,
            "parameterization": "pre_norm_pre_rope_K_and_V",
            "implementation": "parameterword_doc_to_kv_local_adaptation_v1",
        }

    def forward(self, document_features: torch.Tensor) -> torch.Tensor:
        g = self.geometry
        if (
            document_features.ndim != 3
            or document_features.shape[0] != len(g.attention_layers)
            or document_features.shape[-1] != g.hidden_size
            or document_features.shape[1] == 0
        ):
            raise ValueError("document features do not match the target model geometry")
        context = self.project(self.input_norm(document_features.float()))
        query = self.queries[None] + self.layers
        for block in self.blocks:
            query = block(query, context)
        output = self.output(self.output_norm(query))
        return output.reshape(
            len(g.attention_layers), self.settings["prefix_tokens"], 2, g.kv_heads, g.head_dim
        ).permute(0, 2, 3, 1, 4).unsqueeze(2)


def text_backbone(model: Any) -> Any:
    if hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


@torch.no_grad()
def encode_document(model: Any, input_ids: torch.Tensor, geometry: KVGeometry) -> torch.Tensor:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("document encoding requires one nonempty token sequence")
    backbone = text_backbone(model)
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def capture(index: int):
        def hook(module, args, kwargs):
            value = kwargs.get("hidden_states", args[0] if args else None)
            if value is None:
                raise ValueError("attention input unavailable")
            captured[index] = value.detach()[0].float()
        return hook

    try:
        for index in geometry.attention_layers:
            hooks.append(
                backbone.layers[index].self_attn.register_forward_pre_hook(
                    capture(index), with_kwargs=True
                )
            )
        backbone(input_ids=input_ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    if set(captured) != set(geometry.attention_layers):
        raise ValueError("not every full-attention layer encoded the document")
    return torch.stack([captured[i] for i in geometry.attention_layers])


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def position_keys(model: Any, raw: torch.Tensor, geometry: KVGeometry) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Apply each target layer's key norm and real RoPE, preserving gradients."""
    expected = (len(geometry.attention_layers), 2, 1, geometry.kv_heads)
    if raw.ndim != 6 or tuple(raw.shape[:4]) != expected or raw.shape[-1] != geometry.head_dim:
        raise ValueError("generated KV shape mismatch")
    if not torch.isfinite(raw).all():
        raise ValueError("nonfinite generated memory")
    backbone = text_backbone(model)
    dtype = backbone.embed_tokens.weight.dtype
    raw = raw.to(dtype=dtype)
    count = raw.shape[-2]
    positions = torch.arange(count, device=raw.device)[None]
    rope_positions = positions[None].expand(3, -1, -1) if geometry.model_type == "qwen3_5_text" else positions
    dummy = torch.empty(1, count, geometry.hidden_size, dtype=dtype, device=raw.device)
    cos, sin = backbone.rotary_emb(dummy, rope_positions)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    result: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for offset, index in enumerate(geometry.attention_layers):
        key, value = raw[offset].unbind(0)
        attention = backbone.layers[index].self_attn
        if hasattr(attention, "k_norm"):
            key = attention.k_norm(key)
        k_rot, k_pass = key[..., :rotary_dim], key[..., rotary_dim:]
        k_rot = (k_rot * cos) + (_rotate_half(k_rot) * sin)
        key = torch.cat((k_rot, k_pass), dim=-1) if k_pass.shape[-1] else k_rot
        result[index] = (key, value)
    return result


def fresh_cache(model_config: Any, positioned: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> Any:
    from transformers.cache_utils import DynamicCache

    text_config = getattr(model_config, "text_config", model_config)
    cache = DynamicCache(config=text_config)
    for index, (key, value) in positioned.items():
        cache.update(key, value, index)
    return cache


def _clone_detached(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_detached(v) for v in obj)
    return obj


def _copy_linear_layer_state(src_layer: Any, dst_layer: Any, *, no_inplace_update: bool = False) -> None:
    if dst_layer is None or not hasattr(src_layer, "conv_states"):
        return
    if src_layer.conv_states is not None:
        dst_layer.conv_states = _clone_detached(src_layer.conv_states)
    if getattr(src_layer, "recurrent_states", None) is not None:
        dst_layer.recurrent_states = _clone_detached(src_layer.recurrent_states)
    for dict_attr in (
        "has_previous_state",
        "is_conv_states_initialized",
        "is_recurrent_states_initialized",
        "conv_kernel_size",
    ):
        val = getattr(src_layer, dict_attr, None)
        if isinstance(val, dict):
            setattr(dst_layer, dict_attr, dict(val))
    for scalar_attr in ("dtype", "device", "record_past"):
        if hasattr(src_layer, scalar_attr):
            setattr(dst_layer, scalar_attr, getattr(src_layer, scalar_attr))
    if no_inplace_update:
        dst_layer.record_past = True
        dst_layer.update_recurrent_state = lambda recurrent_states, *args, **kwargs: recurrent_states


def splice_prefix_cache(model_config: Any, doc_past: Any, pos_live: dict[int, tuple[torch.Tensor, torch.Tensor]], prefix_len: int) -> Any:
    from transformers.cache_utils import DynamicCache

    text_config = getattr(model_config, "text_config", model_config)
    c = DynamicCache(config=text_config)
    if hasattr(c, "layers") and hasattr(doc_past, "layers"):
        for idx, layer in enumerate(doc_past.layers):
            if idx in pos_live:
                k_live, v_live = pos_live[idx]
                k_doc = layer.keys[:, :, prefix_len:, :].detach()
                v_doc = layer.values[:, :, prefix_len:, :].detach()
                c.update(torch.cat([k_live, k_doc], dim=-2), torch.cat([v_live, v_doc], dim=-2), idx)
            else:
                target_layer = c.layers[idx] if idx < len(c.layers) else None
                _copy_linear_layer_state(layer, target_layer, no_inplace_update=True)
    else:
        for idx, (k_old, v_old) in enumerate(doc_past):
            k_live, v_live = pos_live[idx]
            c.update(
                torch.cat([k_live, k_old[:, :, prefix_len:, :].detach()], dim=-2),
                torch.cat([v_live, v_old[:, :, prefix_len:, :].detach()], dim=-2),
                idx,
            )
    return c


def clone_base_cache(model_config: Any, base_past: Any) -> Any:
    from transformers.cache_utils import DynamicCache

    text_config = getattr(model_config, "text_config", model_config)
    c = DynamicCache(config=text_config)
    if hasattr(c, "layers") and hasattr(base_past, "layers"):
        for idx, layer in enumerate(base_past.layers):
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                c.update(layer.keys.detach().clone(), layer.values.detach().clone(), idx)
            else:
                target_layer = c.layers[idx] if idx < len(c.layers) else None
                _copy_linear_layer_state(layer, target_layer, no_inplace_update=False)
    else:
        for idx, (k, v) in enumerate(base_past):
            c.update(k.detach().clone(), v.detach().clone(), idx)
    return c


def forward_logits_tail(model: Any, ans_len: int, **kwargs: Any) -> torch.Tensor:
    try:
        out = model(**kwargs, logits_to_keep=ans_len + 1)
        return out.logits[0, -(ans_len + 1) : -1, :]
    except TypeError:
        out = model(**kwargs)
        return out.logits[0, -(ans_len + 1) : -1, :]


def generate_with_prefix(
    model: Any,
    tok: Any,
    prompt: str,
    cache: Any,
    prefix_len: int,
    stop_ids: set[int],
    max_new: int = 32,
) -> str:
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    base_len = prefix_len + ids.shape[1]
    out: list[int] = []
    past = cache
    with torch.inference_mode():
        for step in range(max_new):
            if step == 0:
                pos = torch.arange(prefix_len, base_len, device="cuda").unsqueeze(0)
                mask = torch.ones(1, base_len, dtype=torch.long, device="cuda")
            else:
                pos = torch.tensor([[base_len + len(out) - 1]], device="cuda")
                mask = torch.ones(1, base_len + len(out), dtype=torch.long, device="cuda")
            try:
                res = model(
                    input_ids=ids,
                    position_ids=pos,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
            except TypeError:
                res = model(
                    input_ids=ids,
                    position_ids=pos,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                )
            past = res.past_key_values
            nxt = int(res.logits[:, -1].argmax(-1).item())
            if nxt in stop_ids:
                break
            out.append(nxt)
            ids = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
    return tok.decode(out, skip_special_tokens=True).strip()


class KVBackbone(HFBackbone):
    """Frozen backbone supporting request-local KV prefix injection via ContextVar."""

    def __init__(self, spec: dict[str, Any], settings: dict[str, Any], hypernetwork: DocToKV | None = None) -> None:
        super().__init__(spec, settings, adapters=False)
        self.model.set_attn_implementation("eager")
        self.geometry = KVGeometry.from_config(self.model.config)
        self.hypernetwork = hypernetwork
        self._raw: ContextVar[torch.Tensor | None] = ContextVar(f"kv_backbone_raw_{id(self)}", default=None)
        self.base_versions = {n: p._version for n, p in self.model.named_parameters()}

    @contextmanager
    def use_raw(self, raw: torch.Tensor | None):
        token = self._raw.set(raw)
        try:
            yield
        finally:
            self._raw.reset(token)

    def assert_base_frozen(self) -> None:
        if any(
            p.requires_grad or p.grad is not None or p._version != self.base_versions[n]
            for n, p in self.model.named_parameters()
        ):
            raise ValueError("frozen base was mutated")


class KVEngineWithLoRA(KVBackbone):
    """Hybrid backbone exposing both KV prefix ContextVar and LoRA runtimes."""

    def __init__(self, spec: dict[str, Any], settings: dict[str, Any]) -> None:
        HFBackbone.__init__(self, spec, settings, adapters=True)
        self.model.set_attn_implementation("eager")
        self.geometry = KVGeometry.from_config(self.model.config)
        self.hypernetwork = None
        self._raw = ContextVar(f"kv_lora_engine_{id(self)}", default=None)
        self.base_versions = {n: p._version for n, p in self.model.named_parameters()}
