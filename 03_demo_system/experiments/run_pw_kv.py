"""CLI entrypoint for PW KV v7 training & evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from parameterword_arch.audit.audit_log import AuditLog
from parameterword_arch.backbone.kv_backbone import KVBackbone, fresh_cache, generate_with_prefix, position_keys
from parameterword_arch.block_store.kv_store import KVBlockStore
from parameterword_arch.control_plane.cow_catalog import CoWCatalog
from parameterword_arch.control_plane.document_compiler import DocumentCompiler
from parameterword_arch.shared.config import PathConfig
from parameterword_arch.shared.text_utils import atomic_json, contains_ans, exact
from parameterword_arch.validation_plane.gating import GATE_MODES, PreCommitGate
from parameterword_arch.validation_plane.kv_writer import calibrate_null_prefix, train_event_kv
from parameterword_arch.validation_plane.span_context import (
    build_span_cut,
    edited_document,
    get_stop_token_ids,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run latest PW KV v7 experiment")
    p.add_argument("--plan", type=Path, required=True, help="Path to frozen plan.json (read-only)")
    p.add_argument("--split", default="test", choices=("dev", "test"))
    p.add_argument("--output-dir", type=Path, default=None, help="Defaults to code/outputs/pw_kv_v7")
    p.add_argument("--gate-mode", default="full_gate", choices=GATE_MODES)
    p.add_argument("--prefix-len", type=int, default=64)
    p.add_argument("--init-std", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--min-steps", type=int, default=16)
    p.add_argument("--check-every", type=int, default=8)
    p.add_argument("--eos-weight", type=float, default=3.0)
    p.add_argument("--kl-coef", type=float, default=1.0)
    p.add_argument("--l2-coef", type=float, default=0.01)
    p.add_argument("--early-l2-mult", type=float, default=4.0)
    p.add_argument("--v-l2-mult", type=float, default=2.0)
    p.add_argument("--ms-weight", type=float, default=0.25)
    p.add_argument("--stop-loss", type=float, default=0.05)
    p.add_argument("--kl-stop", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260901)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = PathConfig.from_env(output_root=args.output_dir)
    out_dir = cfg.ensure_output_dir("pw_kv_v7")
    store = KVBlockStore(out_dir)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    episodes = [e for e in plan["episodes"] if e.get("split") == args.split]
    eng = KVBackbone(plan["model"], plan["settings"])
    stop_ids = set(get_stop_token_ids(eng.tokenizer, eng.model))

    compiler = DocumentCompiler()
    audit_log = AuditLog(out_dir / "audit_log.jsonl")
    gate = PreCommitGate(audit_log, default_mode=args.gate_mode)
    catalog = CoWCatalog(
        out_dir / "catalog",
        workspace_id="pw_kv_v7",
        carrier="kv",
        model_namespace=plan["model"]["id"],
        model_fingerprint=plan["model"]["signature"],
        audit_log=audit_log,
    )

    raw_null, calib_meta = calibrate_null_prefix(eng, prefix_len=args.prefix_len, seed=args.seed)
    hp = {
        "prefix_len": args.prefix_len,
        "init_std": args.init_std,
        "lr": args.lr,
        "steps": args.steps,
        "min_steps": args.min_steps,
        "check_every": args.check_every,
        "eos_weight": args.eos_weight,
        "kl_coef": args.kl_coef,
        "l2_coef": args.l2_coef,
        "early_l2_mult": args.early_l2_mult,
        "v_l2_mult": args.v_l2_mult,
        "ms_weight": args.ms_weight,
        "stop_loss": args.stop_loss,
        "kl_stop": args.kl_stop,
    }

    rows = []
    for idx, ep in enumerate(episodes):
        src_path = ep["source"]["path"]
        src = json.loads(Path(src_path).read_text(encoding="utf-8"))["text"]
        doc_key = ep.get("doc_id") or Path(src_path).stem
        manifest = compiler.compile_text(src, external_key=doc_key, source_path=str(src_path))
        matched_unit = compiler.resolve_target_unit(manifest, ep.get("source_sentence", ""))
        doc_id = manifest["document"]["doc_id"]
        unit_id = (matched_unit or {}).get("unit_id") or ep.get("unit_id") or f"{doc_id}:event:{ep['event_id']}"

        revised, trace = edited_document(
            src, ep.get("source_sentence", ""), ep["old_answer"], ep["new_answer"], ep.get("edit_statement", "")
        )
        cut_eval = build_span_cut(revised, trace["revised_sentence"], ep["new_answer"])
        raw_final, meta = train_event_kv(eng, ep, cut_eval, hp, seed=args.seed + idx, stop_ids=stop_ids, raw_null=raw_null)
        bid, block_entry = store.prepare(
            doc_id=doc_id,
            unit_id=unit_id,
            content=ep["new_answer"],
            raw=raw_final,
            generator_fingerprint=plan["model"]["signature"],
        )
        with torch.no_grad():
            cache = fresh_cache(eng.model.config, position_keys(eng.model, raw_final, eng.geometry))
        pred = generate_with_prefix(eng.model, eng.tokenizer, eng.prompt(ep["target"]["question"], cut_eval), cache, args.prefix_len, stop_ids)
        target_exact = exact(pred, [ep["new_answer"]])
        target_contains = contains_ans(pred, ep["new_answer"])

        decision = gate.evaluate(
            operation="local_update" if unit_id in catalog.visible_bindings() else "write",
            unit_id=unit_id,
            block_id=bid,
            txn_id=f"txn:{ep['event_id']}",
            behavioral_gate=lambda: {
                "passed": target_exact or target_contains,
                "reason": "target_readout_ok" if (target_exact or target_contains) else "target_readout_failed",
                "exact": target_exact,
                "contains": target_contains,
            },
        )
        version_id = None
        if decision.passed:
            unit_meta = dict(matched_unit or {})
            unit_meta.update({"event_id": ep["event_id"], "question": ep["target"]["question"], "answer": ep["new_answer"]})
            if unit_id in catalog.visible_bindings():
                version_id = catalog.commit_update(
                    unit_id=unit_id,
                    content=trace["revised_sentence"],
                    block_id=bid,
                    block_meta=block_entry,
                    unit_meta=unit_meta,
                    txn_id=f"txn:{ep['event_id']}",
                )
            else:
                version_id = catalog.commit_add(
                    doc_id=doc_id,
                    unit_id=unit_id,
                    content=trace["revised_sentence"],
                    block_id=bid,
                    block_meta=block_entry,
                    unit_meta=unit_meta,
                    txn_id=f"txn:{ep['event_id']}",
                )

        rows.append(
            {
                "event_id": ep["event_id"],
                "doc_id": doc_id,
                "unit_id": unit_id,
                "block_id": bid,
                "version_id": version_id,
                "gate": decision.to_dict(),
                "prediction": pred,
                "exact": target_exact,
                "contains": target_contains,
                "train_meta": meta,
            }
        )

    atomic_json(
        out_dir / "summary.json",
        {
            "null_calib": calib_meta,
            "rows": rows,
            "catalog_head": catalog.head,
            "catalog_generation": catalog.generation,
        },
    )


if __name__ == "__main__":
    main()
