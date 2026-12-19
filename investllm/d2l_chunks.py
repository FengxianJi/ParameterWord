"""Per-chunk D2L diagnostics for the ParameterWord Qwen3.5 checkpoint."""
import json
import os
import random
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "link/investllm/jobs" / os.environ.get("SLURM_JOB_ID", "local")
MODEL = ROOT / "link/models/Qwen3.5-4B"
CHECKPOINT = ROOT / "link/models/ParameterWord/d2l_official_recipe_20261129/qwen35_4b_22k_v2/best_dev.safetensors"
SCALE = 2 * 8 ** 1.5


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
                value = F.linear(x, weight(prefix + "self_attn." + key + "_proj.weight"))
                return value.unflatten(-1, (-1, 128)).transpose(1, 2)

            attention = F.scaled_dot_product_attention(
                project(query, "q"), project(source, "k").repeat_interleave(4, 1),
                project(source, "v").repeat_interleave(4, 1),
                attn_mask=mask if stage == "encoder" else None,
            )
            update = F.linear(attention.transpose(1, 2).flatten(2), weight(prefix + "self_attn.o_proj.weight"))
            latent = latent + rms(update, prefix + "post_attention_layernorm")
            update = mlp(rms(latent, prefix + "pre_ff_layernorm"), prefix + "mlp.")
            latent = latent + rms(update, prefix + "post_ff_layernorm")
        context = rms(latent, stem + "layernorm")

    if batched:
        context = context.unflatten(0, (batch, layers))

    def normalize(x, i):
        return F.layer_norm(x, (512,), weight(f"layers.0.layers.{i}.weight"), weight(f"layers.0.layers.{i}.bias"))

    def mix(x, i):
        return torch.einsum("...lrd,ldh->...lrh", x, weight(f"layers.0.layers.{i}.weight")) + weight(f"layers.0.layers.{i}.bias")[0, :, 0]

    residual = mix(F.silu(mix(normalize(context, 0), 1)), 3)
    hidden = F.normalize(context + normalize(residual, 4), dim=-1)
    flat = torch.einsum("...lrd,ldh->...lrh", hidden, weight("head.weight"))
    a, b = flat.split([weights["bias_A.down_proj"].size(-1), weights["bias_B.down_proj"].size(-1)], dim=-1)
    a = a * weight("scaler_A.down_proj")[0]
    b = b * weight("scaler_B.down_proj")[0]
    assert set(weights) - used == {"bias_A.down_proj", "bias_B.down_proj"}
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a, b


def make_document(tokenizer):
    source = ROOT / "data/full130_train_dev_test/dataset"
    train = {row["doc_id"] for row in map(json.loads, (source / "events.jsonl").read_text().splitlines())
             if row["split"] == "train"}
    docs = [row for row in map(json.loads, (source / "documents.jsonl").read_text().splitlines())
            if row["doc_id"] in train]
    doc = max(docs, key=lambda row: len(row["text"]))
    tokens = tokenizer.encode(doc["text"], add_special_tokens=False)
    size = min(512, len(tokens) // 8)
    rng = random.Random(20261218)
    answers = iter(rng.sample([str(i) for i in range(1000, 10000) if str(i) not in doc["text"]], 24))
    chunks, cases = [], []
    for i in range(8):
        pieces = []
        for j, label in enumerate(("orchid", "willow", "maple")):
            start = i * size + j * size // 3
            end = i * size + (j + 1) * size // 3
            pieces.append(tokenizer.decode(tokens[start:end]))
            key = f"{label}-{i + 1}"
            answer = next(answers)
            pieces.append(f"The special magic number for {key} is {answer}.")
            cases.append({"block": i, "question": f"What is the special magic number for {key}?", "gold": answer})
        chunks.append("\n".join(pieces))
    return doc["doc_id"], chunks, cases


def dev_records():
    source = ROOT / "data/full130_train_dev_test/dataset"

    def rows(name):
        with (source / f"{name}.jsonl").open() as stream:
            yield from map(json.loads, stream)

    dev = {row["event_id"]: row["doc_id"] for row in rows("events") if row["split"] == "dev"}
    sentences = {p["probe_id"]: p["metadata"]["source_sentence"] for p in rows("kv_normalized_probes")}
    groups = {}
    for probe in rows("probes"):
        doc = dev.get(probe["event_id"])
        text = sentences.get(probe["source_probe_id"], "")
        if doc and probe["expected_answers"][0].casefold() in text.casefold():
            groups.setdefault(doc, {}).setdefault(text, probe)
    documents = sorted(doc for doc in groups if len(groups[doc]) >= 3)[:8]
    chunks, cases = [], []
    for index, doc in enumerate(documents):
        entries = list(groups[doc].items())[:3]
        chunks.append("\n".join(sentence for sentence, _ in entries))
        for _, probe in entries:
            cases.append({"block": index, "question": probe["question"], "gold": probe["expected_answers"][0],
                          "probe_id": probe["probe_id"], "answers": probe["expected_answers"]})
    return documents, chunks, cases


def score_grid(model, tokenizer, cases, factors, dev, activate):
    """Measure each answer under every individual block and each leave-one-out mask."""
    masks = {"base": [], "all": list(range(8))}
    for i in range(8):
        masks[f"only_{i}"] = [i]
        masks[f"without_{i}"] = [k for k in range(8) if k != i]
    rows = []
    for name in masks:
        for index, case in enumerate(cases):
            instruction = " Reply with only the short answer." if dev else " Reply with just the four digits."
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": case["question"] + instruction}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            target = tokenizer.encode(case["gold"], add_special_tokens=False)
            rows.append((name, index, prefix + target[:-1], target))
    bank = [torch.cat(axis, dim=1) for axis in zip(*factors)]
    scores = {key: [None] * len(cases) for key in masks}
    limit = 70 * 2**30
    row_bytes = bank[0].numel() * bank[0].element_size()
    max_length = max(len(row[2]) for row in rows)
    # Include space for activations, recurrent state and the final vocabulary projection.
    budget = limit - torch.cuda.memory_allocated() - 5 * 2**30
    batch_size = max(1, min(len(rows), budget // (row_bytes + max_length * 650000)))
    while rows:
        batch = rows[:batch_size]
        try:
            ids = tokenizer.pad([{"input_ids": row[2]} for row in batch], padding=True,
                                return_tensors="pt").to("cuda")
            mask = torch.tensor([[i in masks[row[0]] for i in range(8)] for row in batch],
                                device="cuda").repeat_interleave(8, dim=1)
            activate((bank[0][None] * mask[:, None, :, None], bank[1][None].expand(len(batch), -1, -1, -1)))
            positions = (ids.attention_mask.cumsum(1) - 1).clamp_min(0)
            hidden = model.model.language_model(**ids, position_ids=positions, use_cache=False).last_hidden_state
            vectors = torch.cat([hidden[i, -len(row[3]):] for i, row in enumerate(batch)])
            targets = torch.tensor([t for row in batch for t in row[3]], device="cuda")
            logp = -F.cross_entropy(model.lm_head(vectors).float(), targets, reduction="none")
            for row, part in zip(batch, logp.split([len(row[3]) for row in batch])):
                scores[row[0]][row[1]] = part.mean().item()
            print("grid batch", len(batch), "peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)
            rows = rows[len(batch):]
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
        finally:
            activate(None)
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    weights = load_file(str(CHECKPOINT), device="cuda:0")
    text_model = model.model.language_model
    doc_id, chunks, cases = dev_records() if args.dev else make_document(tokenizer)
    factors = []
    lengths = []
    for i, chunk in enumerate(chunks):
        inputs = tokenizer(chunk, return_tensors="pt", add_special_tokens=False).to("cuda")
        lengths.append(inputs.input_ids.size(1))
        features = text_model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        assert len(features) == 33
        stacked = torch.cat(features[:32], dim=0)
        stacked[-1:] = text_model.norm(stacked[-1:])
        a, b = hypernetwork(stacked, weights)
        print("block", i + 1, "tokens", lengths[-1], "norms", a.norm().item(), b.norm().item())
        factors.append((a, b))
    bias_a, bias_b = weights["bias_A.down_proj"], weights["bias_B.down_proj"]
    print("bias norms", bias_a.norm().item(), bias_b.norm().item())
    active = None
    scale = SCALE

    def adapter(layer):
        def hook(module, inputs, output):
            if active is None:
                return output
            a, b = active
            low = torch.bmm(inputs[0].float(), a[:, layer].transpose(1, 2))
            return (output.float() + scale * torch.bmm(low, b[:, layer])).to(output.dtype)
        return hook

    handles = [layer.mlp.down_proj.register_forward_hook(adapter(i)) for i, layer in enumerate(text_model.layers)]
    report = {"doc_id": doc_id, "tokens": lengths, "scale": SCALE, "chunks": chunks, "cases": cases, "scores": {}}
    try:
        if args.grid:
            def activate(pair):
                nonlocal active
                active = pair

            assert bias_b.count_nonzero().item() == 0
            torch.cuda.empty_cache()
            report["mean_logp"] = score_grid(model, tokenizer, cases, factors, args.dev, activate)
            report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            (OUTPUT / "grid.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            return
        for mode in ("base", "text", "own", "wrong", "all", "omit", "all_mean", "own_scale1"):
            prompts, selections = [], []
            for case in cases:
                index = case["block"]
                record = chunks[index] + "\n\n" if mode == "text" else ""
                instruction = " Reply with only the short answer." if args.dev else " Reply with just the four digits."
                message = record + case["question"] + instruction
                prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": message}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False))
                if mode in ("base", "text"):
                    continue
                selected = [index]
                if mode == "wrong":
                    selected = [(index + 1) % 8]
                if mode in ("all", "all_mean", "omit"):
                    selected = [k for k in range(8) if mode != "omit" or k != index]
                selections.append(selected)
            scale = {"all_mean": SCALE / 8, "own_scale1": 1}.get(mode, SCALE)
            if selections:
                active = tuple(torch.stack([torch.cat([factors[k][axis] for k in selected] + [bias], dim=1)
                                for selected in selections]) for axis, bias in enumerate((bias_a, bias_b)))
            else:
                active = None
            batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            result = model.generate(**batch, do_sample=False, max_new_tokens=32 if args.dev else 10, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id)
            answers = tokenizer.batch_decode(result[:, batch.input_ids.size(1):], skip_special_tokens=True)
            hits = [0] * 8
            for case, answer in zip(cases, answers):
                case[mode] = answer.strip()
                hits[case["block"]] += int(answer.strip() in case.get("answers", [case["gold"]]))
            report["scores"][mode] = hits
            print(mode, hits, answers[:3])
            (OUTPUT / "chunks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
