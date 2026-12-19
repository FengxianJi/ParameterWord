"""Final-layer replay, PW-LoRA projections and PW-KV attention prefixes."""

import re
import torch
from torch.nn import functional as F
from .config import hp, kv, anchors
from .backbone import FrozenBackbone
from .spans import answer_pattern


class LocalCompiler(FrozenBackbone):
    def prefix(self, mod, args, kw):
        if self.llama:
            return self.direct_prefix(mod, args, kw)
        return self.anchored_prefix(mod, args, kw)

    def ids(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def projection_hook(self, key):
        def apply(mod, args, out):
            if self.lora is None:
                return
            a, b = self.lora[key + "a"], self.lora[key + "b"]
            x = args[0].float()
            return out + (
                (x @ a.transpose(1, 2) @ b.transpose(1, 2)) * (hp["alpha"] / hp["rank"])
            ).to(out.dtype)

        return apply

    @torch.no_grad()
    def cache(self, pairs):
        seq = []
        labels = []
        index = []
        weights = []
        for i, (p, a) in enumerate(pairs):
            p = self.ids(p)
            seq.append(p + a)
            labels += a
            index.extend((i, j) for j in range(len(p) - 1, len(p) + len(a) - 1))
            weights += [1.0] * (len(a) - 1) + [hp["eos_weight"]]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(s) for s in seq],
            batch_first=True,
            padding_value=self.tok.pad_token_id,
        ).cuda()
        mask = (
            torch.arange(x.shape[1], device="cuda")[None, :]
            < torch.tensor(list(map(len, seq)), device="cuda")[:, None]
        )
        saved = []
        handle = self.layer.register_forward_pre_hook(
            lambda m, args, kw: saved.append((args, kw)), with_kwargs=True
        )
        try:
            y = self.lm(
                input_ids=x, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state
        finally:
            handle.remove()
        row, pos = torch.tensor(index, device="cuda").T
        args, kw = saved[0]
        z = self.lm.norm(self.layer(*args, **kw))[row, pos]
        assert torch.allclose(y[row, pos], z, atol=0.001)
        w = torch.tensor(weights, device="cuda")
        w = w / torch.zeros(len(seq), device="cuda").scatter_add_(0, row, w)[row]
        return args, kw, row, pos, torch.tensor(labels, device="cuda"), w

    def logits(self, c):
        args, kw, row, pos, _, _ = c
        return self.model.lm_head(
            self.lm.norm(self.layer(*args, **kw))[row, pos]
        ).float()

    def init(self):
        self.layer = self.lm.layers[-1]
        self.lora = None
        a = self.layer.self_attn
        self.a = a
        self.params = None
        self.ps = [self.prompt(q, "") for q in anchors]
        ans = self.generate(self.ps, n=12, raw=True)
        self.anchors = [(p, t) for p, t in zip(self.ps, ans)]
        for k in "qv":
            getattr(a, k + "_proj").register_forward_hook(self.projection_hook(k))
        a.register_forward_pre_hook(self.prefix, with_kwargs=True)

    def direct_prefix(self, mod, args, kw):
        if self.params is None:
            return
        past = kw.get("past_key_values")
        params = self.params

        class Prefix:
            def update(self, k, v, i):
                if past is not None:
                    k, v = past.update(k, v, i)
                return tuple(
                    torch.cat([params[name].to(x.dtype), x], 2)
                    for name, x in zip("kv", (k, v))
                )

        kw["past_key_values"] = Prefix()
        mask = kw.get("attention_mask")
        n, l = kw["hidden_states"].shape[:2]
        if mask is None:
            if l == 1:
                return
            mask = torch.ones(l, l, device="cuda", dtype=torch.bool).tril()[None, None]
        kw["attention_mask"] = F.pad(
            mask, (params["k"].size(2), 0), value=1 if mask.dtype == torch.bool else 0
        )

    def activate(self, p):
        self.params = p if p and "k" in p else None
        self.lora = p if p and "qa" in p else None

    def fitpw(self, es, kind):
        n = len(es)
        self.activate(None)
        pairs = []
        for e in es:
            q = re.sub(
                re.escape(e["new_answer"]),
                "[PARAM_SLOT]",
                e["target"]["question"],
                flags=re.I,
            )
            p = self.prompt(q, e["cut"])
            assert not answer_pattern(e["new_answer"]).search(p)
            pairs.append((p, self.ids(e["new_answer"]) + [self.tok.eos_token_id]))
        tc = self.cache(pairs)
        ac = []
        for pa in self.anchors:
            c = self.cache([pa] * n)
            ac.append((c, self.logits(c).softmax(-1)))
        a = self.a
        p = {}
        if kind == "lora":
            for k in "qv":
                mod = getattr(a, k + "_proj")
                p[k + "a"] = (
                    torch.randn(n, hp["rank"], mod.in_features, device="cuda") * 0.01
                )
                p[k + "b"] = torch.zeros(n, mod.out_features, hp["rank"], device="cuda")
            cfg = hp
        else:
            for k in "kv":
                p[k] = (
                    torch.randn(
                        n,
                        a.k_proj.out_features // a.head_dim,
                        kv["prefix_length"],
                        a.head_dim,
                        device="cuda",
                    )
                    * 0.05
                )
            cfg = kv
        lr, steps, kl, l2 = (cfg[k] for k in ("lr", "steps", "kl_coef", "l2_coef"))
        self.activate(p)
        for t in p.values():
            t.requires_grad_()
        opt = torch.optim.AdamW(p.values(), lr=lr, weight_decay=0.0, fused=True)
        hist = []
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.logits(tc), tc[4], reduction="none") * tc[5]
            ce = torch.zeros(n, device="cuda").scatter_add_(0, tc[2], loss)
            ce.sum().backward()
            c, ref = ac[step % len(ac)]
            div = (
                F.kl_div(self.logits(c).log_softmax(-1), ref, reduction="none")
                .sum(-1)
                .view(n, -1)
                .mean(1)
            )
            reg = sum(t.flatten(1).square().mean(1) for t in p.values()) / len(p)
            (kl * div + l2 * reg).sum().backward()
            norm = sum(t.grad.flatten(1).square().sum(1) for t in p.values()).sqrt()
            for t in p.values():
                t.grad.flatten(1).div_(norm.clamp_min(1)[:, None])
            opt.step()
            if step in (0, steps - 1):
                hist.append(ce.detach())
        self.activate(None)
        assert all(torch.isfinite(t).all() for t in p.values())
        return {k: v.detach() for k, v in p.items()}, dict(
            lr=lr, steps=steps, kl=kl, l2=l2, ce=torch.stack(hist).tolist()
        )

    def anchored_prefix(self, mod, args, kw):
        if self.params is None:
            return
        past = kw.get("past_key_values")
        params = self.params
        mask = kw.get("attention_mask")
        n, l = kw["hidden_states"].shape[:2]
        if l > 1:
            self.start = (
                mask[:, 0, -1].int().argmax(-1)
                if mask is not None and mask.dtype == torch.bool
                else torch.zeros(n, dtype=torch.long, device="cuda")
            )
            self.start = self.start.expand(n)
        start = self.start

        class Prefix:
            def update(self, k, v, i):
                if past is not None:
                    k, v = past.update(k, v, i)
                u = k[torch.arange(n, device="cuda"), :, start, :].unsqueeze(2)
                kp = (u.float() + params["k"] * 4).to(k.dtype)
                vp = (params["v"] * 12).to(v.dtype)
                return torch.cat([kp, k], 2), torch.cat([vp, v], 2)

        kw["past_key_values"] = Prefix()
        if mask is None:
            if l == 1:
                return
            mask = torch.ones(l, l, device="cuda", dtype=torch.bool).tril()[None, None]
        kw["attention_mask"] = F.pad(
            mask, (kv["prefix_length"], 0), value=1 if mask.dtype == torch.bool else 0
        )
