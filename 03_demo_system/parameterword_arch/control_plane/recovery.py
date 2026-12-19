"""Crash recovery and orphan block quarantine for Control Plane.

Verifies authoritative ``head.json`` SHA-256, validates every referenced block in
the Modular Block Store, and moves unreferenced/uncommitted blocks to ``quarantine/``.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..block_store.kv_store import KVBlockStore
from ..block_store.lora_store import LoRABlockStore
from .cow_catalog import CoWCatalog
from .head_storage import exclusive_file_lock


def recover_workspace(
    catalog: CoWCatalog,
    block_store: LoRABlockStore | KVBlockStore,
) -> dict[str, Any]:
    """Cold-start recovery: verify head + referenced blocks, quarantine orphans."""
    quarantined: list[str] = []
    with exclusive_file_lock(catalog.staging_lock_path), exclusive_file_lock(catalog.lock_path):
        catalog.reload()
        referenced = catalog.referenced_block_ids()
        snap = catalog.snapshot()

        if isinstance(block_store, LoRABlockStore):
            for block_id in referenced:
                block_store.verify(block_id)
            quarantine_dir = catalog.root / "quarantine"
            for manifest_path in list(block_store.root.glob("*/manifest.json")):
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                bid = meta.get("block_id")
                if bid not in referenced:
                    block_store.set_state(bid, "quarantined")
                    quarantine_dir.mkdir(exist_ok=True)
                    dst = quarantine_dir / f"{manifest_path.parent.name}-{time.time_ns()}"
                    shutil.move(str(manifest_path.parent), str(dst))
                    quarantined.append(str(bid))
        else:
            blocks_meta = catalog._state.get("blocks", {})
            for block_id in referenced:
                block_store.verify_entry(block_id, blocks_meta[block_id])
            quarantine_dir = catalog.root / "quarantine"
            for sf_path in list(block_store.blocks_dir.glob("*.safetensors")):
                bid = sf_path.stem
                if bid not in referenced:
                    quarantine_dir.mkdir(exist_ok=True)
                    dst = quarantine_dir / f"{sf_path.name}-{time.time_ns()}"
                    shutil.move(str(sf_path), str(dst))
                    quarantined.append(bid)

        report = {
            "head_version_id": snap.head_version_id,
            "generation": snap.generation,
            "referenced_blocks": len(referenced),
            "quarantined_orphans": quarantined,
        }
        catalog.audit_log.record_governance(
            operation="crash_recovery",
            status="recovered",
            version_id=snap.head_version_id,
            detail=report,
        )
        return report
