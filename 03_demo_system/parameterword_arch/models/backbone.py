"""Frozen backbone, text encoding, adapter hooks and greedy decoding."""

import os
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)
from .hypernetwork import hypernetwork, SCALE


class FrozenBackbone:
    def __init__(self, mode, model_root="link/models"):
        if mode not in ("qwen", "llama"):
            raise ValueError("Expected qwen or llama")
        self.model_root = Path(model_root)
        self.generator_weights = None
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.rank = rank
        torch.cuda.set_device(rank)
        self.llama = mode == "llama"
        path = self.model_root / ("Llama-3.1-8B" if self.llama else "Qwen3.5-4B")
        self.tok = tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.model = (
            (AutoModelForCausalLM if self.llama else AutoModelForImageTextToText)
            .from_pretrained(path, dtype=torch.bfloat16, device_map={"": rank})
            .eval()
            .requires_grad_(False)
        )
        self.lm = self.model.model if self.llama else self.model.model.language_model
        self.active = None
        self.stops = (
            [tok.eos_token_id] if self.llama else [tok.eos_token_id, tok.pad_token_id]
        )
        if self.llama:
            self.stops += tok.encode("\n", add_special_tokens=False)
        for j, layer in enumerate(self.lm.layers):
            layer.mlp.down_proj.register_forward_hook(self.hook(j))

    def load_generator(self):
        if self.generator_weights is None:
            pattern = (
                "*/" + ("llama*" if self.llama else "qwen*") + "/best_dev.safetensors"
            )
            paths = list((self.model_root / "ParameterWord").glob(pattern))
            if len(paths) != 1:
                raise ValueError(
                    f"Expected exactly one checkpoint matching {pattern}, found {len(paths)}"
                )
            weights = load_file(str(paths[0]), device=f"cuda:{self.rank}")
            if weights["bias_B.down_proj"].count_nonzero():
                raise ValueError("Unexpected nonzero output bias")
            self.generator_weights = weights
        return self.generator_weights

    def hook(self, j):
        def apply(m, args, y):
            if self.active is None:
                return
            a, b = self.active
            return (
                y.float()
                + SCALE * ((args[0].float() @ a[:, j].transpose(1, 2)) @ b[:, j])
            ).to(y.dtype)

        return apply

    def prompt(self, q, ctx):
        sys = "Answer the factual question with only the answer. Do not explain. Use the supplied knowledge records."
        msg = "Knowledge records:\n" + ctx + "\n\n" + q
        if self.llama and not self.tok.chat_template:
            return (
                self.tok.bos_token
                + sys
                + "\n\nKnowledge records:\n"
                + ctx
                + "\n\nQuestion: "
                + q
                + "\nAnswer:"
            )
        return self.tok.apply_chat_template(
            [dict(role="system", content=sys), dict(role="user", content=msg)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def encode(self, texts, side="left"):
        self.tok.padding_side = side
        x = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        return dict(
            input_ids=x.input_ids.cuda(), attention_mask=x.attention_mask.cuda()
        )

    @torch.no_grad()
    def factors(self, es):
        self.active = None
        aa = []
        bb = []
        for e in es:
            x = self.encode([e["block"]])
            hs = self.lm(**x, output_hidden_states=True, use_cache=False).hidden_states
            assert len(hs) == 33
            states = torch.cat(hs[:32], 0)
            states[-1:] = self.lm.norm(states[-1:])
            a, b = hypernetwork(states, self.load_generator())
            aa.append(a)
            bb.append(b)
        assert all(b.norm().item() > 0 for b in bb)
        return torch.stack(aa), torch.stack(bb)

    @torch.no_grad()
    def generate(self, ps, factors=None, n=32, raw=False):
        x = self.encode(ps)
        self.active = factors
        try:
            seq = self.model.generate(
                **x,
                do_sample=False,
                max_new_tokens=n,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.stops,
                use_cache=True,
            )[:, x["input_ids"].size(1) :].tolist()
        finally:
            self.active = None
        seq = [
            s[: next((j + 1 for j, k in enumerate(s) if k in self.stops), len(s))]
            for s in seq
        ]
        if raw:
            return seq
        return [s.strip() for s in self.tok.batch_decode(seq, skip_special_tokens=True)]
