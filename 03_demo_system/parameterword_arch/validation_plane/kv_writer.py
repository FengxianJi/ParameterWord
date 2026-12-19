"""PW KV v7 write-side leak-free optimization:
1. Document-agnostic Null-Prefix Calibration (``calibrate_null_prefix`` across 5 RoPE offsets)
2. Residual Parameterization (``raw = raw_null + delta``)
3. Dual-view span-cut + multi-slot cut (``build_multislot_cut``)
4. 4-anchor rotating forward-KL distillation + Layer-Weighted & Value-Weighted Residual L2
5. Strict zero control-QA leakage & zero target-answer prompt leakage
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..backbone.kv_backbone import (
    KVBackbone,
    clone_base_cache,
    forward_logits_tail,
    fresh_cache,
    generate_with_prefix,
    position_keys,
    splice_prefix_cache,
)
from ..shared.protocol_guard import assert_controls_not_trained, assert_no_target_leak
from ..shared.text_utils import exact
from .span_context import build_multislot_cut, get_stop_token_ids, pick_primary_eos

NULL_CALIB_PROMPTS = [
    "Summarize the main point concisely.",
    "What is the capital of France?",
    "Define photosynthesis briefly.",
    "Explain why water boils at 100 degrees Celsius.",
    "List three primary colors.",
    "What does HTTP stand for?",
]

ANCHOR_PROMPTS = [
    "What is the first named person, system, or concept mentioned in the records?",
    "What specific dataset, location, or object is described in the records?",
    "What numerical quantity, date, or time period is stated in the records?",
    "What is the main topic of the first paragraph of the records?",
    "What specific entity or fact is mentioned near the end of the records?",
    "What organization, institution, or group is referenced in the records?",
    "What method, algorithm, or mechanism is described in the records?",
    "What event, action, or outcome is reported in the records?",
    "What comparison, difference, or relationship is noted in the records?",
    "What category, type, or property is assigned in the records?",
]


def longest_common_prefix_len(seqs: list[list[int]]) -> int:
    if not seqs:
        return 0
    limit = min(len(s) for s in seqs)
    for i in range(limit):
        v = seqs[0][i]
        if any(s[i] != v for s in seqs[1:]):
            return i
    return limit


def calibrate_null_prefix(
    eng: KVBackbone,
    prefix_len: int,
    seed: int,
    steps: int = 64,
    lr: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Calibrate a document-agnostic identity-preserving key prefix k_null (v_null=0)."""
    tok = eng.tokenizer
    model = eng.model
    geo = eng.geometry
    model.eval()
    rope_offsets = (0, 1024, 3072, 6144, 10240)

    teachers = []
    with torch.no_grad():
        for pq in NULL_CALIB_PROMPTS:
            p_str = eng.prompt(pq, "")
            p_ids = tok(p_str, add_special_tokens=False).input_ids
            enc = {
                "input_ids": torch.tensor([p_ids], device="cuda", dtype=torch.long),
                "attention_mask": torch.ones(1, len(p_ids), device="cuda", dtype=torch.long),
            }
            out = model.generate(
                **enc, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id
            )
            ans_ids = out[0, len(p_ids) :].tolist() or [int(tok.eos_token_id)]
            full_ids = torch.tensor([p_ids + ans_ids], device="cuda", dtype=torch.long)
            t_slice = forward_logits_tail(
                model,
                len(ans_ids),
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                use_cache=False,
            ).float()
            t_probs = F.softmax(t_slice, dim=-1).detach().clone()
            mask = torch.ones(1, prefix_len + full_ids.shape[1], device="cuda", dtype=torch.long)
            pos_by_off = {
                off: torch.arange(
                    prefix_len + off, prefix_len + off + full_ids.shape[1], device="cuda", dtype=torch.long
                ).unsqueeze(0)
                for off in rope_offsets
            }
            teachers.append(
                {
                    "ans_len": len(ans_ids),
                    "full_ids": full_ids,
                    "pos_by_off": pos_by_off,
                    "mask": mask,
                    "teacher_probs": t_probs,
                }
            )

    n_layers = len(geo.attention_layers)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k_null = (
        torch.randn(
            n_layers, 1, 1, geo.kv_heads, prefix_len, geo.head_dim,
            device="cuda", dtype=torch.float32, generator=gen,
        )
        * 0.05
    ).requires_grad_(True)
    v_null = torch.zeros_like(k_null)

    opt = torch.optim.AdamW([k_null], lr=lr, weight_decay=0.0)
    kl_first = None
    kl_last = 999.0
    steps_run = 0

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        kl_sum = 0.0
        for idx_tc, tc in enumerate(teachers):
            off = rope_offsets[(step + idx_tc) % len(rope_offsets)]
            raw_null = torch.cat([k_null, v_null], dim=1)
            cache = fresh_cache(model.config, position_keys(model, raw_null, geo))
            s_slice = forward_logits_tail(
                model,
                tc["ans_len"],
                input_ids=tc["full_ids"],
                position_ids=tc["pos_by_off"][off],
                attention_mask=tc["mask"],
                past_key_values=cache,
                use_cache=False,
            ).float()
            loss_kl = F.kl_div(F.log_softmax(s_slice, dim=-1), tc["teacher_probs"], reduction="batchmean")
            (loss_kl / len(teachers)).backward()
            kl_sum += float(loss_kl.detach().cpu())
            del cache, raw_null, s_slice, loss_kl
        kl_last = kl_sum / len(teachers)
        if kl_first is None:
            kl_first = kl_last
        torch.nn.utils.clip_grad_norm_([k_null], 1.0)
        opt.step()
        steps_run = step + 1
        if step + 1 >= len(rope_offsets) * 4 and kl_last < 0.0005:
            break

    raw_null_final = torch.cat([k_null.detach(), v_null], dim=1)
    kl_by_offset = {}
    with torch.no_grad():
        for off in rope_offsets:
            off_sum = 0.0
            for tc in teachers:
                cache = fresh_cache(model.config, position_keys(model, raw_null_final, geo))
                s_slice = forward_logits_tail(
                    model,
                    tc["ans_len"],
                    input_ids=tc["full_ids"],
                    position_ids=tc["pos_by_off"][off],
                    attention_mask=tc["mask"],
                    past_key_values=cache,
                    use_cache=False,
                ).float()
                off_sum += float(
                    F.kl_div(F.log_softmax(s_slice, dim=-1), tc["teacher_probs"], reduction="batchmean").cpu()
                )
            kl_by_offset[str(off)] = round(off_sum / len(teachers), 6)

    meta = {
        "steps": steps_run,
        "kl_first": round(kl_first or 0.0, 6),
        "kl_last": round(kl_last, 6),
        "kl_by_offset": kl_by_offset,
        "k_null_rms": round(float(k_null.detach().pow(2).mean().sqrt().cpu()), 6),
    }
    return raw_null_final, meta


def build_anchor_teachers(
    eng: KVBackbone,
    cut_eval: str,
    prefix_len: int,
    t_p_ids: list[int],
    max_anchor_tokens: int = 16,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    tok = eng.tokenizer
    model = eng.model
    model.eval()
    stop_ids = set(get_stop_token_ids(tok, model))
    anchor_prompt_ids = [
        tok(eng.prompt(aq, cut_eval), add_special_tokens=False).input_ids for aq in ANCHOR_PROMPTS
    ]
    shared_len = longest_common_prefix_len([t_p_ids] + anchor_prompt_ids)
    shared_ids = t_p_ids[:shared_len]
    t_suf_p_ids = t_p_ids[shared_len:]

    anchors: list[dict[str, Any]] = []
    with torch.no_grad():
        if shared_len > 0:
            s_tensor = torch.tensor([shared_ids], device="cuda", dtype=torch.long)
            s_pos = torch.arange(0, shared_len, device="cuda", dtype=torch.long).unsqueeze(0)
            s_mask = torch.ones(1, shared_len, device="cuda", dtype=torch.long)
            try:
                base_shared = model(
                    input_ids=s_tensor, position_ids=s_pos, attention_mask=s_mask, use_cache=True, logits_to_keep=1
                ).past_key_values
            except TypeError:
                base_shared = model(
                    input_ids=s_tensor, position_ids=s_pos, attention_mask=s_mask, use_cache=True
                ).past_key_values
        else:
            base_shared = None

        for aq, ap_ids in zip(ANCHOR_PROMPTS, anchor_prompt_ids):
            suf_p_ids = ap_ids[shared_len:]
            if base_shared is not None:
                c_gen = clone_base_cache(model.config, base_shared)
                cur_ids = torch.tensor([suf_p_ids], device="cuda", dtype=torch.long)
                gen_out: list[int] = []
                for step in range(max_anchor_tokens):
                    pos = (
                        torch.arange(
                            shared_len + len(suf_p_ids) + step - cur_ids.shape[1],
                            shared_len + len(suf_p_ids) + step,
                            device="cuda",
                            dtype=torch.long,
                        ).unsqueeze(0)
                        if step > 0
                        else torch.arange(
                            shared_len, shared_len + len(suf_p_ids), device="cuda", dtype=torch.long
                        ).unsqueeze(0)
                    )
                    mask = torch.ones(1, shared_len + len(suf_p_ids) + step, device="cuda", dtype=torch.long)
                    try:
                        res = model(
                            input_ids=cur_ids, position_ids=pos, attention_mask=mask,
                            past_key_values=c_gen, use_cache=True, logits_to_keep=1,
                        )
                    except TypeError:
                        res = model(
                            input_ids=cur_ids, position_ids=pos, attention_mask=mask,
                            past_key_values=c_gen, use_cache=True,
                        )
                    c_gen = res.past_key_values
                    nxt = int(res.logits[:, -1].argmax(-1).item())
                    if nxt in stop_ids:
                        break
                    gen_out.append(nxt)
                    cur_ids = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
                ans_ids = gen_out or [int(tok.eos_token_id)]
                suf_full = suf_p_ids + ans_ids
                suf_tensor = torch.tensor([suf_full], device="cuda", dtype=torch.long)
                c_teach = clone_base_cache(model.config, base_shared)
                t_slice = forward_logits_tail(
                    model,
                    len(ans_ids),
                    input_ids=suf_tensor,
                    position_ids=torch.arange(shared_len, shared_len + len(suf_full), device="cuda", dtype=torch.long).unsqueeze(0),
                    attention_mask=torch.ones(1, shared_len + len(suf_full), device="cuda", dtype=torch.long),
                    past_key_values=c_teach,
                    use_cache=False,
                ).float()
            else:
                enc = torch.tensor([ap_ids], device="cuda", dtype=torch.long)
                out = model.generate(
                    input_ids=enc, attention_mask=torch.ones_like(enc),
                    max_new_tokens=max_anchor_tokens, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
                )
                ans_ids = out[0, len(ap_ids) :].tolist() or [int(tok.eos_token_id)]
                suf_full = ap_ids + ans_ids
                suf_tensor = torch.tensor([suf_full], device="cuda", dtype=torch.long)
                t_slice = forward_logits_tail(
                    model, len(ans_ids), input_ids=suf_tensor, attention_mask=torch.ones_like(suf_tensor), use_cache=False
                ).float()
            t_probs = F.softmax(t_slice, dim=-1).detach().clone()
            anchors.append(
                {
                    "question": aq,
                    "ans_len": len(ans_ids),
                    "suf_ids": suf_tensor,
                    "suf_pos": torch.arange(
                        prefix_len + shared_len, prefix_len + shared_len + len(suf_full), device="cuda", dtype=torch.long
                    ).unsqueeze(0),
                    "suf_mask": torch.ones(1, prefix_len + shared_len + len(suf_full), device="cuda", dtype=torch.long),
                    "teacher_probs": t_probs,
                }
            )
        del base_shared
    return shared_ids, t_suf_p_ids, anchors


def train_event_kv(
    eng: KVBackbone,
    episode: dict[str, Any],
    cut_eval: str,
    hp: dict[str, Any],
    seed: int,
    stop_ids: set[int],
    raw_null: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Strictly leak-free PW KV v7 residual prefix optimization."""
    tok = eng.tokenizer
    model = eng.model
    geo = eng.geometry
    prefix_len = int(hp["prefix_len"])
    init_std = float(hp["init_std"])
    primary_eos = pick_primary_eos(tok)

    q = episode["target"]["question"]
    eval_prompt_str = eng.prompt(q, cut_eval)
    assert_no_target_leak(eval_prompt_str, episode["new_answer"], channel="prefix", stage="post")
    assert_controls_not_trained([(q, episode["new_answer"])], episode["controls"])

    t_p_ids = tok(eval_prompt_str, add_special_tokens=False).input_ids
    shared_ids, t_suf_p_ids, anchors = build_anchor_teachers(
        eng, cut_eval, prefix_len=prefix_len, t_p_ids=t_p_ids, max_anchor_tokens=int(hp.get("anchor_tokens", 16))
    )
    shared_len = len(shared_ids)

    a_ids = tok(episode["new_answer"], add_special_tokens=False).input_ids + [primary_eos]
    t_len = len(a_ids)
    t_targets = torch.tensor(a_ids, device="cuda", dtype=torch.long)
    tok_weights = torch.ones(t_len, device="cuda", dtype=torch.float32)
    tok_weights[-1] = float(hp["eos_weight"])
    tok_weights = tok_weights / tok_weights.sum()

    t_suf_full = torch.tensor([t_suf_p_ids + a_ids], device="cuda", dtype=torch.long)
    t_suf_pos = torch.arange(prefix_len + shared_len, prefix_len + shared_len + t_suf_full.shape[1], device="cuda", dtype=torch.long).unsqueeze(0)
    t_suf_mask = torch.ones(1, prefix_len + shared_len + t_suf_full.shape[1], device="cuda", dtype=torch.long)
    shared_tensor = torch.tensor([shared_ids], device="cuda", dtype=torch.long) if shared_len > 0 else None
    shared_pos = torch.arange(prefix_len, prefix_len + shared_len, device="cuda", dtype=torch.long).unsqueeze(0) if shared_len > 0 else None
    shared_mask = torch.ones(1, prefix_len + shared_len, device="cuda", dtype=torch.long) if shared_len > 0 else None

    cut_ms = build_multislot_cut(cut_eval, seed=seed, num_slots=4)
    ms_prompt_str = eng.prompt(q, cut_ms)
    ms_p_ids = tok(ms_prompt_str, add_special_tokens=False).input_ids
    ms_tail_len = min(64, max(16, len(ms_p_ids) // 4))
    ms_shared_ids = ms_p_ids[:-ms_tail_len] if len(ms_p_ids) > ms_tail_len else []
    ms_shared_len = len(ms_shared_ids)
    ms_suf_p_ids = ms_p_ids[ms_shared_len:]
    ms_suf_full = torch.tensor([ms_suf_p_ids + a_ids], device="cuda", dtype=torch.long)
    ms_suf_pos = torch.arange(prefix_len + ms_shared_len, prefix_len + ms_shared_len + ms_suf_full.shape[1], device="cuda", dtype=torch.long).unsqueeze(0)
    ms_suf_mask = torch.ones(1, prefix_len + ms_shared_len + ms_suf_full.shape[1], device="cuda", dtype=torch.long)
    ms_shared_tensor = torch.tensor([ms_shared_ids], device="cuda", dtype=torch.long) if ms_shared_len > 0 else None
    ms_shared_pos = torch.arange(prefix_len, prefix_len + ms_shared_len, device="cuda", dtype=torch.long).unsqueeze(0) if ms_shared_len > 0 else None
    ms_shared_mask = torch.ones(1, prefix_len + ms_shared_len, device="cuda", dtype=torch.long) if ms_shared_len > 0 else None

    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_layers = len(geo.attention_layers)
    delta = torch.zeros_like(raw_null)
    delta[:, 0].normal_(mean=0.0, std=init_std, generator=gen)
    delta.requires_grad_(True)

    early_l2_mult = float(hp.get("early_l2_mult", 4.0))
    v_l2_mult = float(hp.get("v_l2_mult", 2.0))
    layer_w = torch.ones((n_layers, 1, 1, 1, 1, 1), device="cuda", dtype=torch.float32)
    layer_w[: n_layers // 2] = early_l2_mult
    kv_w = torch.ones((1, 2, 1, 1, 1, 1), device="cuda", dtype=torch.float32)
    kv_w[:, 1] = v_l2_mult
    l2_weights = layer_w * kv_w

    opt = torch.optim.AdamW([delta], lr=float(hp["lr"]), weight_decay=0.0)
    max_steps = int(hp["steps"])
    min_steps = int(hp["min_steps"])
    check_every = int(hp["check_every"])
    refresh_every = int(hp.get("refresh_every", 8))
    kl_coef = float(hp["kl_coef"])
    l2_coef = float(hp["l2_coef"])
    stop_loss = float(hp["stop_loss"])
    kl_stop = float(hp["kl_stop"])

    t_loss_val = 999.0
    kl_val = 999.0
    first_t_loss = None
    first_kl = None
    stopped_step = max_steps
    train_exact_matched = False
    doc_past = None
    doc_past_ms = None

    def refresh_past(s_tensor, s_pos, s_mask):
        if s_tensor is None:
            return None
        with torch.no_grad():
            raw_cur = raw_null + delta.detach()
            c0 = fresh_cache(model.config, position_keys(model, raw_cur, geo))
            try:
                return model(
                    input_ids=s_tensor, position_ids=s_pos, attention_mask=s_mask,
                    past_key_values=c0, use_cache=True, logits_to_keep=1,
                ).past_key_values
            except TypeError:
                return model(
                    input_ids=s_tensor, position_ids=s_pos, attention_mask=s_mask,
                    past_key_values=c0, use_cache=True,
                ).past_key_values

    model.eval()
    for step in range(max_steps):
        if step % refresh_every == 0:
            doc_past = refresh_past(shared_tensor, shared_pos, shared_mask)
            doc_past_ms = refresh_past(ms_shared_tensor, ms_shared_pos, ms_shared_mask)

        opt.zero_grad(set_to_none=True)
        ms_w = float(hp.get("ms_weight", 0.25))
        full_w = 1.0 - ms_w

        pos_live = position_keys(model, raw_null + delta, geo)
        cache_t = splice_prefix_cache(model.config, doc_past, pos_live, prefix_len) if doc_past is not None else fresh_cache(model.config, pos_live)
        pred_t = forward_logits_tail(
            model, t_len, input_ids=t_suf_full, position_ids=t_suf_pos, attention_mask=t_suf_mask,
            past_key_values=cache_t, use_cache=False,
        ).float()
        loss_full = (F.cross_entropy(pred_t, t_targets, reduction="none") * tok_weights).sum()
        if not torch.isfinite(loss_full):
            raise FloatingPointError(f"nonfinite full loss at step {step}")
        (full_w * loss_full).backward()
        l_full_val = float(loss_full.detach().cpu())
        del cache_t, pos_live, pred_t, loss_full

        pos_live_ms = position_keys(model, raw_null + delta, geo)
        cache_ms = splice_prefix_cache(model.config, doc_past_ms, pos_live_ms, prefix_len) if doc_past_ms is not None else fresh_cache(model.config, pos_live_ms)
        pred_ms = forward_logits_tail(
            model, t_len, input_ids=ms_suf_full, position_ids=ms_suf_pos, attention_mask=ms_suf_mask,
            past_key_values=cache_ms, use_cache=False,
        ).float()
        loss_ms = (F.cross_entropy(pred_ms, t_targets, reduction="none") * tok_weights).sum()
        if not torch.isfinite(loss_ms):
            raise FloatingPointError(f"nonfinite ms loss at step {step}")
        (ms_w * loss_ms).backward()
        l_ms_val = float(loss_ms.detach().cpu())
        del cache_ms, pos_live_ms, pred_ms, loss_ms

        t_loss_val = full_w * l_full_val + ms_w * l_ms_val
        if first_t_loss is None:
            first_t_loss = t_loss_val

        kl_sum = 0.0
        for offset in range(4):
            anc = anchors[(step * 4 + offset) % len(anchors)]
            pos_live_a = position_keys(model, raw_null + delta, geo)
            cache_a = splice_prefix_cache(model.config, doc_past, pos_live_a, prefix_len) if doc_past is not None else fresh_cache(model.config, pos_live_a)
            s_slice = forward_logits_tail(
                model, anc["ans_len"],
                input_ids=anc["suf_ids"], position_ids=anc["suf_pos"], attention_mask=anc["suf_mask"],
                past_key_values=cache_a, use_cache=False,
            ).float()
            loss_kl = F.kl_div(F.log_softmax(s_slice, dim=-1), anc["teacher_probs"], reduction="batchmean")
            weighted_kl = (kl_coef / 4.0) * loss_kl
            if not torch.isfinite(weighted_kl):
                raise FloatingPointError(f"nonfinite anchor kl at step {step}")
            weighted_kl.backward()
            kl_sum += float(loss_kl.detach().cpu())
            del cache_a, pos_live_a, s_slice, loss_kl, weighted_kl
        kl_val = kl_sum / 4.0

        loss_l2 = (l2_weights * (delta ** 2)).mean()
        l2_term = l2_coef * loss_l2
        if not torch.isfinite(l2_term):
            raise FloatingPointError(f"nonfinite l2 loss at step {step}")
        l2_term.backward()
        if first_kl is None:
            first_kl = kl_val
        del loss_l2, l2_term

        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        opt.step()

        if step + 1 >= min_steps and ((step + 1) % check_every == 0 or step + 1 == max_steps):
            if t_loss_val < stop_loss and kl_val < kl_stop:
                with torch.no_grad():
                    chk_p1 = fresh_cache(model.config, position_keys(model, raw_null + delta, geo))
                gen_full = generate_with_prefix(model, tok, eval_prompt_str, chk_p1, prefix_len, stop_ids, max_new=32)
                if exact(gen_full, [episode["new_answer"]]):
                    stopped_step = step + 1
                    train_exact_matched = True
                    break

    raw_final = (raw_null + delta.detach()).detach()
    meta = {
        "seed": seed,
        "shared_tokens": shared_len,
        "steps_run": stopped_step,
        "max_steps": max_steps,
        "train_exact_matched": train_exact_matched,
        "loss_target_first_last": [round(first_t_loss or 0.0, 6), round(t_loss_val, 6)],
        "kl_first_last": [round(first_kl or 0.0, 6), round(kl_val, 6)],
    }
    return raw_final, meta
