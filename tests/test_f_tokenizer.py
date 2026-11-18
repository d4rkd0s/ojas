# SPDX-License-Identifier: CC0-1.0
"""Workstream F: the llama.cpp backend's serving tokenizer (no llama-cpp-python needed).

llama.cpp's built-in tokenizer and the training/MLX tokenizer disagree on SmolLM2 when a blank
line precedes a digit, so the export writes `<name>-tokenizer.json` and the backend uses it."""

from __future__ import annotations

import glob
import importlib.util
from pathlib import Path

import pytest

from ojas.backends.llamacpp_backend import find_tokenizer, gguf_stem

ROOT = Path(__file__).resolve().parents[1]
TRICKY = [
    "Q?\n\n2026-11-18 ERROR x",
    "Is this log line an error?\n\n2026-11-18 03:12:44 WARN disk 91%",
    "a\n\n\n7 b\n 3",
    "diff\n\n-def f(a):\n+def f(a, b=None):\n\n 42",
    "<|im_start|>system\nYou are Ojas.<|im_end|>\n<|im_start|>user\nx\n\n1<|im_end|>\n",
    "tabs\t\t9 and  spaces  8\r\n\r\n7",
]


def test_gguf_stem():
    assert gguf_stem("/m/smollm2-135m-instruct-Q8_0.gguf") == "smollm2-135m-instruct"
    assert gguf_stem("ojas-gate-nano-q4_0.gguf") == "ojas-gate-nano"
    assert gguf_stem("x-F16.gguf") == "x"
    assert gguf_stem("plain.gguf") == "plain"


def test_find_tokenizer(tmp_path, monkeypatch):
    monkeypatch.delenv("OJAS_TOKENIZER", raising=False)
    g = tmp_path / "ojas-gate-nano-Q4_0.gguf"
    g.write_bytes(b"")
    assert find_tokenizer(g) is None
    t = tmp_path / "ojas-gate-nano-tokenizer.json"
    t.write_text("{}")
    assert find_tokenizer(g) == t
    other = tmp_path / "custom.json"
    other.write_text("{}")
    monkeypatch.setenv("OJAS_TOKENIZER", str(other))
    assert find_tokenizer(g) == other
    monkeypatch.setenv("OJAS_TOKENIZER", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        find_tokenizer(g)


def _smollm_dir():
    hits = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--"
                                         "SmolLM2-135M-Instruct/snapshots/*/tokenizer.json"))
    return Path(hits[0]).parent if hits else None


def test_export_tokenizer_matches_training_tokenizer(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    d = _smollm_dir()
    if d is None:
        pytest.skip("SmolLM2-135M-Instruct not in the HF cache")
    spec = importlib.util.spec_from_file_location("export_gguf",
                                                  ROOT / "scripts/export/export_gguf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    info = mod.write_tokenizer(d, tmp_path, "smollm2-135m-instruct")
    path = tmp_path / info["file"]
    assert find_tokenizer(tmp_path / "smollm2-135m-instruct-Q8_0.gguf") == path
    served = tokenizers.Tokenizer.from_file(str(path))
    train = transformers.AutoTokenizer.from_pretrained(str(d))
    for s in TRICKY:
        assert served.encode(s, add_special_tokens=True).ids == list(train.encode(s)), s
    # the case llama.cpp gets wrong: "\n\n" before a digit is two newline tokens in training
    assert served.encode("Q?\n\n2026", add_special_tokens=True).ids[:4] == [65, 47, 198, 198]
