"""Check the byte counts and digests in the original corpus receipts."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
for name in ("full130_train_dev_test", "test5x_expanded"):
    folder = base / name
    receipt = json.loads((folder / "receipt.json").read_text())
    for filename, expected in receipt["files"].items():
        path = folder / ("dataset" if filename.endswith(".jsonl") else "") / filename
        raw = path.read_bytes()
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Checksum mismatch for {filename}")
    print(name, len(receipt["files"]), "files verified")
