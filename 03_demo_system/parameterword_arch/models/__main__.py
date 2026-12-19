"""Compile a ParameterWord block or query an existing one."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..shared.text_utils import exact, file_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("link/models"))
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("compile", help="fit a block and verify target recall")
    write.add_argument("--backbone", choices=["qwen", "llama"], required=True)
    write.add_argument("--compiler", choices=["lora", "d2l", "kv"], required=True)
    write.add_argument("--document", type=Path, required=True)
    write.add_argument("--question", required=True)
    write.add_argument("--answer", required=True)
    write.add_argument("--output", type=Path, required=True)
    read = commands.add_parser("read", help="read a saved block")
    read.add_argument("--block", type=Path, required=True)
    read.add_argument("--question", required=True)
    read.add_argument(
        "--off", action="store_true", help="disable the block on the same masked text"
    )
    args = parser.parse_args()
    from .writer import BlockWriter

    if not args.question.strip():
        parser.error("Supply a question.")
    if args.command == "compile":
        if args.output.exists():
            parser.error("Choose a new output directory.")
        text = args.document.read_text(encoding="utf-8").strip()
        if not text or not args.answer.strip():
            parser.error("A document and a nonempty answer are required.")
        writer = BlockWriter(args.backbone, args.model_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            path = Path(tmp) / "block.safetensors"
            meta = writer.compile_unit(
                args.compiler, text, args.question, args.answer, path
            )
            prediction = writer.answer(args.compiler, path, meta, args.question)
            if not exact(prediction, [args.answer]):
                parser.error("Target recall failed. No block was saved.")
            meta.update(
                backbone=args.backbone, compiler=args.compiler, sha256=file_sha(path)
            )
            (path.parent / "block.json").write_text(json.dumps(meta, indent=2) + "\n")
            path.parent.rename(args.output)
        print(f"Saved {args.compiler} after {meta['steps']} steps in {args.output}")
    else:
        path = args.block / "block.safetensors"
        meta = json.loads((args.block / "block.json").read_text())
        if file_sha(path) != meta["sha256"]:
            parser.error("Block integrity check failed.")
        writer = BlockWriter(meta["backbone"], args.model_root)
        if args.off:
            print(writer.without_block(meta, args.question))
        else:
            print(writer.answer(meta["compiler"], path, meta, args.question))


if __name__ == "__main__":
    main()
