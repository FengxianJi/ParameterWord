"""CPU checks for ParameterWord model math and the standalone entry point."""

import sys

import pytest
import torch
from safetensors.torch import save_file

from parameterword_arch.models import __main__, writer
from parameterword_arch.models.config import hp
from parameterword_arch.models.hypernetwork import SCALE
from parameterword_arch.models.spans import answer_pattern


def test_projection_and_isolation():
    a = object.__new__(writer.BlockWriter)
    b = object.__new__(writer.BlockWriter)
    a.activate(None)
    b.activate(None)
    x = torch.randn(2, 4, 6)
    y = torch.randn(2, 4, 8)
    left = torch.randn(2, 3, 6)
    right = torch.randn(2, 8, 3)
    a.activate(dict(qa=left, qb=right))
    apply = a.projection_hook("q")
    expected = y + x @ (right @ left).transpose(1, 2) * (hp["alpha"] / hp["rank"])
    torch.testing.assert_close(apply(None, (x,), y), expected, atol=1e-5, rtol=1e-5)
    # An inactive PyTorch forward hook returns None and leaves the module output intact.
    other = torch.nn.Identity()
    other.register_forward_hook(b.projection_hook("q"))
    assert other(x) is x
    a.activate(None)
    original = torch.nn.Identity()
    original.register_forward_hook(apply)
    assert original(x) is x


def test_generated_projection():
    w = object.__new__(writer.BlockWriter)
    x, y = torch.randn(1, 2, 7), torch.randn(1, 2, 5)
    a, b = torch.randn(1, 2, 8, 7), torch.randn(1, 2, 8, 5)
    w.active = a, b
    result = w.hook(1)(None, (x,), y)
    torch.testing.assert_close(
        result, y + SCALE * ((x @ a[:, 1].transpose(1, 2)) @ b[:, 1])
    )
    w.active = None
    original = torch.nn.Identity()
    original.register_forward_hook(w.hook(1))
    assert original(x) is x


def test_numeric_boundary():
    assert answer_pattern("2").sub("X", "2, 12, 20") == "X, 12, 20"


@pytest.mark.parametrize("kind", ["lora", "kv", "d2l"])
def test_cli_roundtrip(tmp_path, monkeypatch, capsys, kind):
    class Stub:
        def __init__(self, *args):
            pass

        def compile_unit(self, k, text, question, answer, path):
            assert k == kind
            save_file({"test": torch.ones(1)}, str(path))
            return dict(cut="[PARAM_SLOT] days", steps=1, prompt_length=2)

        def answer(self, k, path, info, query):
            return "3"

        def without_block(self, info, query):
            return "unknown"

    monkeypatch.setattr(writer, "BlockWriter", Stub)
    doc, out = tmp_path / "doc", tmp_path / "result"
    doc.write_text("3 days")

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["models", *map(str, args)])
        __main__.main()

    run(
        "compile",
        "--backbone",
        "qwen",
        "--compiler",
        kind,
        "--document",
        doc,
        "--question",
        "Days?",
        "--answer",
        "3",
        "--output",
        out,
    )
    assert (out / "block.json").exists()
    read = ("read", "--block", out, "--question", "Days?")
    run(*read)
    assert capsys.readouterr().out.endswith("3\n")
    run(*read, "--off")
    assert capsys.readouterr().out == "unknown\n"
    (out / "block.safetensors").write_bytes(b"corrupt")
    with pytest.raises(SystemExit, match="2"):
        run(*read)
