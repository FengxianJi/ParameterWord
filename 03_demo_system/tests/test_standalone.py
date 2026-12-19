"""Standalone verification tests for ParameterWord (no parent repository required)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]


def test_kv_carrier_full_lifecycle(tmp_path: Path):
    from parameterword_arch.control_plane.cow_catalog import CatalogConflictError
    from parameterword_arch.lifecycle.engine import ParameterWordEngine
    from parameterword_arch.validation_plane.gating import TensorValidationError

    engine = ParameterWordEngine(tmp_path / "kv_ws", workspace_id="kv-standalone", carrier="kv")
    raw1 = torch.randn(2, 2, 1, 4, 8, 16) * 0.01
    raw2 = torch.randn(2, 2, 1, 4, 8, 16) * 0.01

    v1, b1, dec1 = engine.write(
        doc_id="doc1",
        unit_id="u1",
        content="Paris is the capital of France.",
        tensors=raw1,
        unit_meta={"entity": "France", "attribute": "capital", "answer": "Paris"},
        txn_id="kv-txn-1",
    )
    assert v1 == "v1" and dec1.passed

    with pytest.raises(CatalogConflictError):
        engine.local_update(unit_id="u1", content="Lyon", tensors=raw2, expected_version="v0")

    with pytest.raises(TensorValidationError):
        engine.local_update(
            unit_id="u1",
            content="Bad",
            tensors=raw2,
            behavioral_gate=lambda: {"passed": False, "reason": "kv_gate_fail"},
        )

    v2, b2, dec2 = engine.local_update(
        unit_id="u1",
        content="Lyon is the capital of France.",
        tensors=raw2,
        unit_meta={"entity": "France", "attribute": "capital", "answer": "Lyon"},
    )
    assert v2 == "v2" and b2 != b1 and dec2.passed

    r_v1 = engine.version_switch(v1, unit_id="u1")
    assert r_v1["answer"] == "Paris"
    assert r_v1["is_pinned"] is True

    v3 = engine.deactivate("u1")
    assert v3 == "v3"
    assert engine.read(unit_id="u1")["route"]["fallback"] is True

    v4 = engine.rollback(v1)
    assert v4 == "v4"
    assert engine.read(unit_id="u1")["answer"] == "Paris"

    # Orphan KV block quarantine on crash recovery
    orphan_raw = torch.randn(2, 2, 1, 4, 8, 16) * 0.01
    orphan_bid, _ = engine.block_store.prepare(
        doc_id="doc1",
        unit_id="u_orphan",
        content="orphan",
        raw=orphan_raw,
        generator_fingerprint=engine.model_fingerprint,
    )
    rec = engine.crash_recovery()
    assert orphan_bid in rec["quarantined_orphans"]


def test_experiment_clis_help():
    for mod in ("experiments.run_pw_lora", "experiments.run_pw_kv"):
        res = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            cwd=str(CODE_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr


def test_fastapi_demo_routes(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PW_OUTPUT_ROOT", str(tmp_path))
    from demo.backend.main import app

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    s = client.post("/api/sessions", json={"adapter_id": "pw-lora"}).json()
    sid = s["session_id"]

    ing = client.post(
        f"/api/sessions/{sid}/documents",
        json={"title": "asteria", "text": "Asteria's capital is Solis."},
    )
    assert ing.status_code == 200
    uid = ing.json()["units"][0]["unit_id"]

    q = client.post(f"/api/sessions/{sid}/query", json={"query": "What is Asteria's capital?", "unit_id": uid})
    assert q.status_code == 200
    assert q.json()["answer"] == "Solis"
