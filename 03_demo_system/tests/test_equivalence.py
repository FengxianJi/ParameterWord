"""Unit and architecture verification tests for ParameterWord."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

CODE_ROOT = Path(__file__).resolve().parents[1]
PARENT_ROOT = CODE_ROOT.parent
ORIG_REPO = PARENT_ROOT / "reference-implementation"


def _load_orig_module(name: str, file_path: Path):
    """Load a reference module in an isolated module name."""
    if not file_path.exists():
        pytest.skip(f"Reference module not present: {file_path}")
    orig_str = str(ORIG_REPO)
    added = orig_str not in sys.path
    if added:
        sys.path.append(orig_str)
    try:
        spec = importlib.util.spec_from_file_location(name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and orig_str in sys.path:
            sys.path.remove(orig_str)


# ------------------------------------------------------------------
# 1. Static & Self-Containment Check
# ------------------------------------------------------------------
def test_self_contained_imports():
    """All new modules import cleanly with no implicit parent parameterword dependency."""
    modules = [
        "parameterword_arch",
        "parameterword_arch.shared",
        "parameterword_arch.audit",
        "parameterword_arch.block_store",
        "parameterword_arch.backbone",
        "parameterword_arch.validation_plane",
        "parameterword_arch.control_plane",
        "parameterword_arch.parameter_plane",
        "parameterword_arch.lifecycle",
        "experiments.metrics",
        "experiments.run_pw_lora",
        "experiments.run_pw_kv",
        "experiments.run_lifecycle_eval",
        "experiments.run_gate_ablation",
        "experiments.run_baselines",
        "demo.backend.engine",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None
    # Ensure no production module leaked parent `parameterword` into sys.modules
    assert "parameterword" not in sys.modules


# ------------------------------------------------------------------
# 2. Text Utils, Span Context & Protocol Guard Equivalence
# ------------------------------------------------------------------
def test_text_and_span_context_equivalence():
    from parameterword_arch.shared.protocol_guard import (
        ProtocolError,
        assert_controls_not_trained,
        assert_no_target_leak,
    )
    from parameterword_arch.shared.text_utils import digest, exact, normalize_answer
    from parameterword_arch.validation_plane.span_context import build_multislot_cut, build_span_cut

    orig_cmp = _load_orig_module("_orig_comparison", ORIG_REPO / "parameterword" / "comparison.py")

    for text in ("The Eiffel Tower!", "  A quick, brown fox. ", "42", ""):
        assert normalize_answer(text) == orig_cmp.normalize_answer(text)

    assert exact("The Paris!", ["paris"]) == orig_cmp.exact("The Paris!", ["paris"])
    payload = {"b": 2, "a": [1, "x"]}
    assert digest(payload) == orig_cmp.digest(payload)

    revised = "Alice works at Orion Lab in Zurich. Bob lives in Geneva. Carol studies physics at ETH Zurich."
    sent = "Alice works at Orion Lab in Zurich."
    cut = build_span_cut(revised, sent, "Orion Lab")
    assert "[PARAM_SLOT]" in cut
    assert "Orion Lab" not in cut

    ms1 = build_multislot_cut(cut, seed=20260901, num_slots=2)
    ms2 = build_multislot_cut(cut, seed=20260901, num_slots=2)
    assert ms1 == ms2

    with pytest.raises(ProtocolError):
        assert_no_target_leak("The answer is Orion Lab.", "Orion Lab", channel="adapter", stage="post")
    with pytest.raises(ProtocolError):
        assert_controls_not_trained(
            [("Where does Bob live?", "Geneva")],
            [{"question": "Where does Bob live?", "answers": ["Geneva"]}],
        )


# ------------------------------------------------------------------
# 3. Backbone Numerical Equivalence & Request-Scoped Isolation
# ------------------------------------------------------------------
def test_lora_runtime_numerical_equivalence_and_isolation():
    from parameterword_arch.backbone.lora_runtime import BlockedLoRALinear
    from parameterword_arch.backbone.multiblock_runtime import MultiBlockRuntime
    from parameterword_arch.validation_plane.lora_writer import fit_low_rank_delta

    orig_rt = _load_orig_module("_orig_runtime", ORIG_REPO / "parameterword" / "loraword" / "runtime.py")
    orig_wr = _load_orig_module("_orig_writer", ORIG_REPO / "parameterword" / "loraword" / "writer.py")

    torch.manual_seed(123)
    x = torch.randn(6, 8)
    target_delta = torch.randn(6, 8) * 0.1

    new_res = fit_low_rank_delta(x, target_delta, rank=2, alpha=4.0, steps=25, learning_rate=0.05, seed=7)
    old_res = orig_wr.fit_low_rank_delta(x, target_delta, rank=2, alpha=4.0, steps=25, learning_rate=0.05, seed=7)
    assert torch.allclose(new_res.lora_a, old_res.lora_a, atol=1e-6)
    assert torch.allclose(new_res.lora_b, old_res.lora_b, atol=1e-6)
    assert abs(new_res.final_mse - old_res.final_mse) < 1e-7

    base1 = nn.Linear(8, 8, bias=False)
    base2 = nn.Linear(8, 8, bias=False)
    base2.weight.data.copy_(base1.weight.data)

    new_layer = BlockedLoRALinear(base1)
    old_layer = orig_rt.BlockedLoRALinear(base2)
    new_layer.install("blk1", new_res.lora_a, new_res.lora_b, alpha=4.0)
    old_layer.install("blk1", old_res.lora_a, old_res.lora_b, alpha=4.0)

    with new_layer.using_blocks(("blk1",)), old_layer.using_blocks(("blk1",)):
        y_new = new_layer(x)
        y_old = old_layer(x)
    assert torch.allclose(y_new, y_old, atol=1e-6)
    assert new_layer.active_blocks == ()

    # MultiBlockRuntime isolation & exception restore
    mbr = MultiBlockRuntime({"q_proj": new_layer})
    assert mbr.base_weight_zero_drift

    async def _run_concurrent():
        async def _req(bid, fail):
            ctx = mbr.context(bid)
            try:
                with mbr.activate(ctx):
                    await asyncio.sleep(0)
                    expected = () if bid is None else (bid,)
                    assert new_layer.active_blocks == expected
                    if fail:
                        raise RuntimeError("injected")
            except RuntimeError:
                pass
            assert new_layer.active_blocks == ()

        await asyncio.gather(_req("blk1", True), _req(None, False))

    # Install via MultiBlockRuntime on a fresh layer
    fresh_layer = BlockedLoRALinear(nn.Linear(8, 8, bias=False))
    mbr = MultiBlockRuntime({"q_proj": fresh_layer})
    mbr.install("blk1", {"q_proj.lora_A": new_res.lora_a, "q_proj.lora_B": new_res.lora_b}, alpha=4.0)
    new_layer = fresh_layer
    asyncio.run(_run_concurrent())
    assert mbr.active_state_empty
    assert mbr.base_weight_zero_drift


# ------------------------------------------------------------------
# 4. Head Storage, CoW Block Store, 7-Step Lifecycle & Audit Log
# ------------------------------------------------------------------
def test_7_step_lifecycle_cow_and_gating(tmp_path: Path):
    from parameterword_arch.control_plane.cow_catalog import CatalogConflictError
    from parameterword_arch.control_plane.head_storage import read_head, seal, write_head
    from parameterword_arch.lifecycle.engine import ParameterWordEngine
    from parameterword_arch.validation_plane.gating import TensorValidationError

    orig_fs = _load_orig_module("_orig_fs", ORIG_REPO / "parameterword" / "functional_storage.py")
    sample = {"head": "v1", "generation": 1}
    assert seal(sample) == orig_fs.seal(sample)
    hp = tmp_path / "head.json"
    write_head(hp, sample)
    assert read_head(hp) == sample

    engine = ParameterWordEngine(tmp_path / "ws", workspace_id="eq-test", carrier="lora")

    # 1. Write (Pass)
    v1, b1, dec1 = engine.write(
        doc_id="doc1",
        unit_id="u1",
        content="Alice's role is Engineer.",
        unit_meta={"entity": "Alice", "attribute": "role", "answer": "Engineer", "question": "What is Alice's role?"},
        txn_id="txn-1",
    )
    assert v1 == "v1" and dec1.passed
    # Idempotent replay
    v1_replay = engine.control_plane.commit_add(
        doc_id="doc1",
        unit_id="u1",
        content="Alice's role is Engineer.",
        block_id=b1,
        block_meta={},
        txn_id="txn-1",
    )
    assert v1_replay == v1
    # Stale expected_version rejected
    with pytest.raises(CatalogConflictError):
        engine.local_update(unit_id="u1", content="stale", expected_version="v0")

    # 2. Read (routed |A(q)| <= 1)
    r1 = engine.read("What is Alice's role?", unit_id="u1")
    assert r1["answer"] == "Engineer"
    assert len(r1["route"]["block_ids"]) == 1

    # 3. Local Update (Reject -> Audit Log, parent untouched)
    parent_sha_before = engine.block_store._checksum(engine.block_store.artifact_path(b1))
    with pytest.raises(TensorValidationError):
        engine.local_update(
            unit_id="u1",
            content="Alice's role is Bad.",
            behavioral_gate=lambda: {"passed": False, "reason": "control_regression"},
        )
    assert any(e.category == "reject" for e in engine.audit_log.entries)
    assert engine.control_plane.head == v1

    # 3b. Local Update (Pass -> CoW new block b2, parent b1 byte-identical)
    v2, b2, dec2 = engine.local_update(
        unit_id="u1",
        content="Alice's role is Director.",
        unit_meta={"entity": "Alice", "attribute": "role", "answer": "Director", "question": "What is Alice's role?"},
    )
    assert v2 == "v2" and b2 != b1 and dec2.passed
    assert engine.block_store._checksum(engine.block_store.artifact_path(b1)) == parent_sha_before

    # 5. Version Switch (read-only M_v, head unchanged)
    r_v1 = engine.version_switch(v1, query="What is Alice's role?", unit_id="u1")
    assert r_v1["is_pinned"] is True
    assert r_v1["route"]["block_ids"] == [b1]
    assert engine.control_plane.head == v2

    # 4. Deactivate
    v3 = engine.deactivate("u1")
    assert v3 == "v3"
    r_deact = engine.read("What is Alice's role?", unit_id="u1")
    assert r_deact["route"]["fallback"] is True
    assert r_deact["route"]["block_ids"] == []

    # 6. Rollback
    v4 = engine.rollback(v1)
    assert v4 == "v4"
    assert engine.control_plane.visible_bindings()["u1"] == b1

    # 7. Crash Recovery (quarantines uncommitted orphan block)
    orphan_tensors, orphan_alpha = engine.deterministic_lora_tensors({"orphan": True})
    engine.block_store.prepare(
        "orphan-block",
        orphan_tensors,
        model_namespace=engine.model_namespace,
        model_fingerprint=engine.model_fingerprint,
        alpha=orphan_alpha,
    )
    rec = engine.crash_recovery()
    assert "orphan-block" in rec["quarantined_orphans"]
    assert not engine.block_store.contains("orphan-block")


# ------------------------------------------------------------------
# 5. Demo Workbench End-to-End Smoke Test
# ------------------------------------------------------------------
def test_demo_workbench_end_to_end(tmp_path: Path):
    from demo.backend.engine import DemoWorkbenchEngine

    wb = DemoWorkbenchEngine(output_root=tmp_path)
    sess = wb.create_session()
    ing = wb.ingest_text(sess.session_id, title="asteria", text="Asteria's capital is Solis.")
    uid = ing["units"][0]["unit_id"]
    v_init = ing["units"][0]["version_id"]

    q1 = wb.query(sess.session_id, query="What is Asteria's capital?", unit_id=uid)
    assert q1["answer"] == "Solis"

    wb.edit_unit(sess.session_id, unit_id=uid, new_answer="Lunaris", new_content="Asteria's capital is Lunaris.")
    q2 = wb.query(sess.session_id, query="What is Asteria's capital?", unit_id=uid)
    assert q2["answer"] == "Lunaris"

    wb.rollback(sess.session_id, target_version_id=v_init)
    st = wb.state(sess.session_id)
    assert len(st["audit_entries"]) >= 3
