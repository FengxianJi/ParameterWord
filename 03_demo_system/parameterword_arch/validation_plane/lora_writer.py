"""PW LoRA v4 write-side leak-free optimization & offline low-rank delta fitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..backbone.hf_backbone import HFBackbone
from ..shared.protocol_guard import assert_controls_not_trained, assert_no_target_leak
from ..shared.text_utils import digest, exact
from .span_context import get_stop_token_ids, pick_primary_eos

ANCHOR_PROMPTS = [
    "What is the first named person, system, or concept mentioned in the records?",
    "What specific dataset, location, or object is described in the records?",
    "What numerical quantity, date, or time period is stated in the records?",
    "What is the main topic of the first paragraph of the records?",
    "What specific entity or fact is mentioned near the end of the records?",
]


@dataclass(frozen=True)
class WriterResult:
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    alpha: float
    initial_mse: float
    final_mse: float
    steps: int


def fit_low_rank_delta(
    inputs: torch.Tensor,
    target_delta: torch.Tensor,
    *,
    rank: int,
    alpha: float | None = None,
    steps: int = 400,
    learning_rate: float = 0.05,
    seed: int = 0,
) -> WriterResult:
    """Fit one localized LoRA block while touching no base-model weights."""
    if inputs.ndim != 2 or target_delta.ndim != 2 or inputs.shape[0] != target_delta.shape[0]:
        raise ValueError("inputs and target_delta must be aligned 2-D batches")
    if rank <= 0 or rank > min(inputs.shape[1], target_delta.shape[1]):
        raise ValueError("rank is outside matrix dimensions")
    alpha = float(rank if alpha is None else alpha)
    generator = torch.Generator(device=inputs.device).manual_seed(seed)
    a = (
        torch.randn(
            rank,
            inputs.shape[1],
            generator=generator,
            device=inputs.device,
            dtype=inputs.dtype,
        )
        * 0.02
    )
    b = torch.zeros(
        target_delta.shape[1],
        rank,
        device=inputs.device,
        dtype=inputs.dtype,
    )
    a.requires_grad_(True)
    b.requires_grad_(True)
    optimizer = torch.optim.AdamW((a, b), lr=learning_rate, weight_decay=0.0)
    scale = alpha / rank

    def loss_value() -> torch.Tensor:
        prediction = (inputs @ a.transpose(0, 1)) @ b.transpose(0, 1) * scale
        return torch.mean((prediction - target_delta) ** 2)

    initial = float(loss_value().detach().cpu())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_value()
        loss.backward()
        optimizer.step()
    final = float(loss_value().detach().cpu())
    return WriterResult(
        lora_a=a.detach().cpu().contiguous(),
        lora_b=b.detach().cpu().contiguous(),
        alpha=alpha,
        initial_mse=initial,
        final_mse=final,
        steps=steps,
    )


def build_anchor_teachers(
    eng: HFBackbone, cut_train: str, max_anchor_tokens: int = 20
) -> list[dict[str, Any]]:
    """Precompute frozen base-model answers & teacher probs on generic anchors."""
    tok = eng.tokenizer
    model = eng.model
    eng.reset()
    model.eval()
    anchors: list[dict[str, Any]] = []
    with torch.no_grad():
        for aq in ANCHOR_PROMPTS:
            ap = eng.prompt(aq, cut_train)
            enc = tok(ap, return_tensors="pt", add_special_tokens=False).to("cuda")
            out = model.generate(
                **enc,
                max_new_tokens=max_anchor_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            p_len = enc.input_ids.shape[1]
            ans_ids = out[0, p_len:].tolist()
            if not ans_ids:
                ans_ids = [int(tok.eos_token_id)]
            full_ids = torch.tensor(
                [enc.input_ids[0].tolist() + ans_ids], device="cuda", dtype=torch.long
            )
            full_mask = torch.ones_like(full_ids)
            logits = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False).logits
            t_slice = logits[0, p_len - 1 : p_len - 1 + len(ans_ids), :].float()
            t_probs = F.softmax(t_slice, dim=-1).detach().clone()
            anchors.append(
                {
                    "question": aq,
                    "prompt_len": p_len,
                    "ans_len": len(ans_ids),
                    "full_ids": full_ids.clone(),
                    "full_mask": full_mask.clone(),
                    "teacher_probs": t_probs,
                }
            )
    return anchors


def train_event_lora(
    eng: HFBackbone,
    episode: dict[str, Any],
    cut_train: str,
    hp: dict[str, Any],
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Strictly leak-free PW LoRA v4 write-side optimization."""
    tok = eng.tokenizer
    model = eng.model
    primary_eos = pick_primary_eos(tok)
    stop_ids = get_stop_token_ids(tok, model)

    anchors = build_anchor_teachers(eng, cut_train, max_anchor_tokens=int(hp.get("anchor_tokens", 20)))

    q = episode["target"]["question"]
    train_prompt_str = eng.prompt(q, cut_train)
    assert_no_target_leak(train_prompt_str, episode["new_answer"], channel="adapter", stage="post")
    assert_controls_not_trained([(q, episode["new_answer"])], episode["controls"])

    p_ids = tok(train_prompt_str, add_special_tokens=False).input_ids
    a_ids = tok(episode["new_answer"], add_special_tokens=False).input_ids + [primary_eos]
    t_len = len(a_ids)
    t_full_ids = torch.tensor([p_ids + a_ids], device="cuda", dtype=torch.long)
    t_full_mask = torch.ones_like(t_full_ids)
    t_targets = torch.tensor(a_ids, device="cuda", dtype=torch.long)
    tok_weights = torch.ones(t_len, device="cuda", dtype=torch.float32)
    tok_weights[-1] = float(hp["eos_weight"])
    tok_weights = tok_weights / tok_weights.sum()

    torch.manual_seed(seed)
    eng.reset()
    params: list[torch.nn.Parameter] = []
    block_id = "__training_v4__"
    rank = int(hp["rank"])
    alpha = float(hp["alpha"])

    try:
        for name, runtime in eng.runtimes.items():
            gen = torch.Generator(device="cuda").manual_seed(
                (seed + int(digest(name)[:8], 16)) % (2**63 - 1)
            )
            a = torch.randn(rank, runtime.in_features, device="cuda", generator=gen, dtype=torch.float32) * 0.01
            b = torch.zeros(runtime.out_features, rank, device="cuda", dtype=torch.float32)
            runtime.install(block_id, a, b, alpha=alpha, activate=True, trainable=True, parameter_dtype=torch.float32)
            blk = runtime.blocks[runtime._keys[block_id]]
            params.extend([blk.lora_A, blk.lora_B])

        opt = torch.optim.AdamW(params, lr=float(hp["lr"]), weight_decay=0.0)
        max_steps = int(hp["steps"])
        min_steps = int(hp["min_steps"])
        check_every = int(hp["check_every"])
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

        t_enc = {
            "input_ids": torch.tensor([p_ids], device="cuda", dtype=torch.long),
            "attention_mask": torch.ones(1, len(p_ids), device="cuda", dtype=torch.long),
        }

        for step in range(max_steps):
            model.train()
            opt.zero_grad(set_to_none=True)

            logits_t = model(input_ids=t_full_ids, attention_mask=t_full_mask, use_cache=False).logits
            pred_slice = logits_t[0, len(p_ids) - 1 : len(p_ids) - 1 + t_len, :].float()
            ce_per_tok = F.cross_entropy(pred_slice, t_targets, reduction="none")
            loss_t = (ce_per_tok * tok_weights).sum()
            if not torch.isfinite(loss_t):
                raise FloatingPointError(f"nonfinite target loss at step {step}")
            loss_t.backward()
            t_loss_val = float(loss_t.detach().cpu())
            if first_t_loss is None:
                first_t_loss = t_loss_val
            del logits_t, pred_slice, ce_per_tok, loss_t

            kl_sum = 0.0
            for offset in (0, 1, 2):
                anc = anchors[(step * 3 + offset) % len(anchors)]
                logits_a = model(input_ids=anc["full_ids"], attention_mask=anc["full_mask"], use_cache=False).logits
                s_slice = logits_a[0, anc["prompt_len"] - 1 : anc["prompt_len"] - 1 + anc["ans_len"], :].float()
                loss_kl = F.kl_div(F.log_softmax(s_slice, dim=-1), anc["teacher_probs"], reduction="batchmean")
                weighted_kl = (kl_coef / 3.0) * loss_kl
                if not torch.isfinite(weighted_kl):
                    raise FloatingPointError(f"nonfinite anchor kl at step {step}")
                weighted_kl.backward()
                kl_sum += float(loss_kl.detach().cpu())
                del logits_a, s_slice, loss_kl, weighted_kl
            kl_val = kl_sum / 3.0

            loss_l2 = sum((p ** 2).mean() for p in params) / max(1, len(params))
            l2_term = l2_coef * loss_l2
            if not torch.isfinite(l2_term):
                raise FloatingPointError(f"nonfinite l2 loss at step {step}")
            l2_term.backward()
            if first_kl is None:
                first_kl = kl_val
            del loss_l2, l2_term

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if step + 1 >= min_steps and ((step + 1) % check_every == 0 or step + 1 == max_steps):
                if t_loss_val < stop_loss and kl_val < kl_stop:
                    model.eval()
                    with torch.inference_mode():
                        out = model.generate(
                            **t_enc,
                            max_new_tokens=32,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=stop_ids,
                        )
                    gen_txt = tok.decode(out[0, len(p_ids) :], skip_special_tokens=True).strip()
                    if exact(gen_txt, [episode["new_answer"]]):
                        stopped_step = step + 1
                        train_exact_matched = True
                        break

        tensors: dict[str, torch.Tensor] = {}
        for name, runtime in eng.runtimes.items():
            a_out, b_out, _ = runtime.export(block_id)
            tensors[f"{name}.lora_A"] = a_out
            tensors[f"{name}.lora_B"] = b_out
        meta = {
            "seed": seed,
            "steps_run": stopped_step,
            "max_steps": max_steps,
            "train_exact_matched": train_exact_matched,
            "loss_target_first_last": [round(first_t_loss or 0.0, 6), round(t_loss_val, 6)],
            "kl_first_last": [round(first_kl or 0.0, 6), round(kl_val, 6)],
        }
        return tensors, meta
    finally:
        model.eval()
        eng.reset()
