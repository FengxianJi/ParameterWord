"""PW v4 objective on the generated final down projection, independent per edit."""

import torch
import torch.nn.functional as F
from .config import hp, anchors
from .hypernetwork import SCALE
from .spans import answer_pattern


def tune(run, es, params):
    n = len(es)
    a, b = [p[:, -1].clone().requires_grad_() for p in params]
    opt = torch.optim.AdamW([a, b], lr=hp["lr"], weight_decay=0.0)
    layer = run.lm.layers[-1]

    def replay(c):
        x, y, res, row, pos = c[:5]
        delta = SCALE * ((x @ a.transpose(1, 2)) @ b)
        return run.lm.norm(res + (y.float() + delta).to(y.dtype))[row, pos]

    @torch.no_grad()
    def cache(ps, answers, teacher):
        ids = [run.tok.encode(p, add_special_tokens=False) for p in ps]
        seq = [torch.tensor(p + t) for p, t in zip(ids, answers)]
        x = torch.nn.utils.rnn.pad_sequence(
            seq, batch_first=True, padding_value=run.tok.pad_token_id
        ).cuda()
        lens = lambda z: torch.tensor(list(map(len, z)), device="cuda")[:, None]
        mask = (torch.arange(x.shape[1], device="cuda") < lens(seq)).long()
        idx = torch.arange(max(map(len, answers)), device="cuda")[None, :]
        row, pos = (idx < lens(answers)).nonzero(as_tuple=True)
        pick = (
            torch.arange(n, device="cuda")[:, None],
            (lens(ids) - 1 + idx).clamp_max(x.size(1) - 1),
        )
        c = [None] * 3

        def capture(m, args, y):
            c[0] = args[0][pick].float()
            c[1] = y[pick]

        h = layer.mlp.down_proj.register_forward_hook(capture, prepend=True)
        r = layer.post_attention_layernorm.register_forward_pre_hook(
            lambda m, args: c.__setitem__(2, args[0][pick])
        )
        run.active = params
        try:
            z = run.lm(
                input_ids=x, attention_mask=mask, use_cache=False
            ).last_hidden_state[pick][row, pos]
        finally:
            run.active = None
            h.remove()
            r.remove()
        c.extend([row, pos])
        diff = (z.float() - replay(c).float()).norm() / z.float().norm()
        assert diff.item() < 0.002, diff.item()
        w = torch.ones_like(row, dtype=torch.float)
        if teacher:
            z = run.lm(
                input_ids=x, attention_mask=mask, use_cache=False
            ).last_hidden_state[pick][row, pos]
            target = run.model.lm_head(z).float().softmax(-1)
        else:
            target = torch.tensor(sum(answers, []), device="cuda")
            w[target == run.tok.eos_token_id] = hp["eos_weight"]
        w = w / torch.zeros(n, device="cuda").scatter_add_(0, row, w)[row]
        return c + [target, w]

    ps = [run.prompt(e["target"]["question"], e["cut"]) for e in es]
    assert all(not answer_pattern(e["new_answer"]).search(p) for e, p in zip(es, ps))
    t = cache(
        ps,
        [
            run.tok.encode(e["new_answer"], add_special_tokens=False)
            + [run.tok.eos_token_id]
            for e in es
        ],
        False,
    )
    aps = [[run.prompt(q, e["cut"]) for e in es] for q in anchors]
    ans = run.generate(sum(aps, []), n=20, raw=True)
    cs = [cache(p, ans[i * n : i * n + n], True) for i, p in enumerate(aps)]

    def loss(c, kl):
        logits = run.model.lm_head(replay(c)).float()
        per = (
            F.kl_div(logits.log_softmax(-1), c[5], reduction="none").sum(-1)
            if kl
            else F.cross_entropy(logits, c[5], reduction="none")
        )
        return torch.zeros(n, device="cuda").scatter_add_(0, c[3], per * c[6])

    meta = {"steps": hp["steps"], "trainable": "last down_proj generated A,B"}
    for step in range(hp["steps"]):
        opt.zero_grad(set_to_none=True)
        ce = loss(t, False)
        ce.sum().backward()
        kl = 0.0
        for i in range(3):
            k = loss(cs[(3 * step + i) % len(cs)], True) / 3
            (hp["kl_coef"] * k.sum()).backward()
            kl = kl + k.detach()
        (
            hp["l2_coef"] * sum(p.square().mean((1, 2)).sum() for p in (a, b)) / 2
        ).backward()
        norm = sum(p.grad.square().sum((1, 2)) for p in (a, b)).sqrt()
        for p in (a, b):
            p.grad.div_((norm + 1e-6).clamp_min(1)[:, None, None])
        opt.step()
        if step in (0, hp["steps"] - 1):
            meta[str(step + 1)] = dict(ce=ce.detach().tolist(), kl=kl.tolist())
    with torch.no_grad():
        for p, u in zip(params, (a, b)):
            assert torch.isfinite(u).all()
            p[:, -1].copy_(u)
    return params, meta
