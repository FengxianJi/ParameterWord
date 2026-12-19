"""Configurable read-only resource paths and code-local output paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = CODE_ROOT / "outputs"


@dataclass(frozen=True)
class PathConfig:
    """Centralized path resolution.

    Read-only datasets/models may live outside ``code/``, while all newly
    generated artifacts, logs, and demo sessions default inside ``code/outputs``.
    """

    code_root: Path = CODE_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    data_root: Path | None = None
    model_root: Path | None = None
    plan_paths: dict[str, Path] | None = None

    @classmethod
    def from_env(
        cls,
        *,
        output_root: str | Path | None = None,
        data_root: str | Path | None = None,
        model_root: str | Path | None = None,
    ) -> PathConfig:
        out = Path(output_root or os.environ.get("PW_OUTPUT_ROOT") or DEFAULT_OUTPUT_ROOT)
        data = data_root or os.environ.get("PW_DATA_ROOT")
        model = model_root or os.environ.get("PW_MODEL_ROOT")
        return cls(
            code_root=CODE_ROOT,
            output_root=out.resolve(),
            data_root=Path(data).resolve() if data else None,
            model_root=Path(model).resolve() if model else None,
        )

    def ensure_output_dir(self, *parts: str) -> Path:
        target = self.output_root.joinpath(*parts)
        target.mkdir(parents=True, exist_ok=True)
        return target
