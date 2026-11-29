# SPDX-License-Identifier: CC0-1.0
"""Workstream F: CLI parsing, exit codes, JSON/human output, API caching, lazy import, tiers."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ojas import api, cli
from ojas.core import decide

SRC = str(Path(__file__).resolve().parents[1] / "src")


class FakeEngine:
    """Scores options by keywords so tests can force a decision or an abstention."""

    calls: list = []

    def __init__(self, model=None, backend="auto"):
        self.model, self.backend = model, backend

    def _scores(self, text, options):
        if "unsure" in text:
            return [0.0] * len(options)
        return [0.0 if o.lower() in text.lower() else -4.0 for o in options]

    def gate(self, text, threshold=None):
        FakeEngine.calls.append(("gate", text, threshold, self.model, self.backend))
        thr = 0.7 if threshold is None else threshold
        return decide(["yes", "no"], self._scores(text, ["yes", "no"]), thr)

    def label(self, text, labels=None, pack=None, threshold=None):
        FakeEngine.calls.append(("label", text, labels, pack, threshold))
        opts = labels or {"change-type": ["feature", "bugfix", "refactor"],
                          "risk-level": ["low", "medium", "high"]}[pack]
        thr = 0.5 if threshold is None else threshold
        return decide(opts, self._scores(text, opts), thr)


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    api.clear_cache()
    FakeEngine.calls = []
    monkeypatch.setattr(api, "get_engine", lambda model=None, backend="auto": FakeEngine(model, backend))
    yield
    api.clear_cache()


def run(argv, stdin=None, capsys=None, monkeypatch=None):
    if stdin is not None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_gate_human_output_and_exit_0(capsys, monkeypatch):
    code, out, _ = run(["gate", "yes this changes the API"], capsys=capsys)
    assert code == 0
    assert out.strip().startswith("yes ") and float(out.split()[1]) > 0.9


def test_gate_ambiguous_exit_3_and_format(capsys):
    code, out, _ = run(["gate", "unsure about this"], capsys=capsys)
    assert code == 3
    assert out.strip() == "Ambiguous Input (yes 0.50, no 0.50)"


def test_gate_json(capsys):
    code, out, _ = run(["gate", "--json", "no, nothing public"], capsys=capsys)
    d = json.loads(out)
    assert code == 0 and d["answer"] == "no" and set(d) >= {"confidence", "probs", "abstained"}
    assert abs(sum(d["probs"].values()) - 1) < 1e-3 and d["abstained"] is False


def test_json_ambiguous_still_exit_3(capsys):
    code, out, _ = run(["gate", "--json", "unsure"], capsys=capsys)
    assert code == 3 and json.loads(out)["answer"] == "Ambiguous Input"


def test_stdin_dash(capsys, monkeypatch):
    code, out, _ = run(["gate", "-"], stdin="diff: yes\n", capsys=capsys, monkeypatch=monkeypatch)
    assert code == 0 and out.startswith("yes")
    assert FakeEngine.calls[-1][1] == "diff: yes\n"


def test_threshold_model_backend_passed_through(capsys):
    run(["gate", "--threshold", "0.99", "--model", "/m", "--backend", "llamacpp", "yes"], capsys=capsys)
    _, _, thr, model, backend = FakeEngine.calls[-1]
    assert (thr, model, backend) == (0.99, "/m", "llamacpp")


def test_label_pack_and_labels(capsys):
    code, out, _ = run(["label", "--pack", "change-type", "a refactor of the parser"], capsys=capsys)
    assert code == 0 and out.startswith("refactor ")
    code, out, _ = run(["label", "--labels", "bug, needs review ,docs", "this needs review"],
                       capsys=capsys)
    assert code == 0 and out.startswith("needs review ")
    assert FakeEngine.calls[-1][2] == ["bug", "needs review", "docs"]


def test_label_ambiguous_shows_top_three(capsys):
    code, out, _ = run(["label", "--labels", "a,b,c,d", "unsure"], capsys=capsys)
    assert code == 3 and out.strip() == "Ambiguous Input (a 0.25, b 0.25, c 0.25)"


@pytest.mark.parametrize("argv", [
    [],
    ["gate"],
    ["gate", ""],
    ["gate", "   "],
    ["gate", "--threshold", "1.5", "x"],
    ["gate", "--threshold", "abc", "x"],
    ["gate", "--backend", "torch", "x"],
    ["label", "x"],                                   # neither pack nor labels
    ["label", "--pack", "change-type", "--labels", "a,b", "x"],
    ["label", "--pack", "nope", "x"],
    ["label", "--labels", "onlyone", "x"],
    ["label", "--labels", "a,,b", "x"],
    ["label", "--labels", "a,a", "x"],
    ["label", "--labels", "Bug,bug", "x"],
    ["frobnicate"],
])
def test_usage_errors_exit_2(argv, capsys):
    code, out, _ = run(argv, capsys=capsys)
    assert code == 2 and out == ""
    assert not FakeEngine.calls


def test_empty_stdin_is_usage_error(capsys, monkeypatch):
    code, _, _ = run(["gate", "-"], stdin="  \n", capsys=capsys, monkeypatch=monkeypatch)
    assert code == 2


def test_runtime_error_exit_1(capsys, monkeypatch):
    def boom(model=None, backend="auto"):
        raise FileNotFoundError("no model ojas-gate-nano")

    monkeypatch.setattr(api, "get_engine", boom)
    code, out, err = run(["gate", "x"], capsys=capsys)
    assert code == 1 and out == "" and "no model" in err


def test_version_and_tier(capsys):
    code, out, _ = run(["--version"], capsys=capsys)
    assert code == 0 and out.startswith("ojas ")
    code, out, _ = run(["--tier"], capsys=capsys)
    assert code == 0 and "this machine runs ojas-gate-" in out


def test_api_validates_and_caches(monkeypatch):
    with pytest.raises(ValueError):
        api.label("x")
    with pytest.raises(ValueError):
        api.label("x", labels=["a", "b"], pack="risk-level")
    with pytest.raises(ValueError):
        api.label("x", labels=["a"])
    with pytest.raises(ValueError):
        api.gate("  ")
    d = api.gate("yes")
    assert d.answer == "yes" and d.ms is not None


def test_get_engine_caches_one_per_model_and_backend(monkeypatch):
    monkeypatch.undo()  # real get_engine, fake Engine class
    import types

    made = []

    class E(FakeEngine):
        def __init__(self, model=None, backend="auto"):
            made.append((model, backend))

    monkeypatch.setitem(sys.modules, "ojas.engine", types.SimpleNamespace(Engine=E))
    api.clear_cache()
    a = api.get_engine(None, "auto")
    assert api.get_engine(None, "auto") is a
    b = api.get_engine("/m", "llamacpp")
    assert b is not a and api.get_engine("/m", "llamacpp") is b
    assert made == [(None, "auto"), ("/m", "llamacpp")]
    api.clear_cache()


def test_import_ojas_is_light():
    code = ("import sys, ojas; heavy = [m for m in ('mlx', 'mlx_lm', 'llama_cpp', 'numpy', "
            "'torch', 'transformers', 'ojas.api', 'ojas.engine') if m in sys.modules]; "
            "print(heavy); assert ojas.__getattr__('gate').__name__ == 'gate'")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"}, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"


def test_tiers():
    from ojas.backends.llamacpp_backend import pick_tier

    assert pick_tier("arm64", set(), 8, "darwin") == ("ojas-gate-mini", "mlx", "-")
    assert pick_tier("x86_64", {"sse4_2", "avx", "avx2"}, 16, "linux") == (
        "ojas-gate-mini", "llamacpp", "Q8_0")
    assert pick_tier("x86_64", {"avx2"}, 2, "linux") == ("ojas-gate-mini", "llamacpp", "Q8_0")
    assert pick_tier("x86_64", {"sse4_2", "ssse3"}, 8, "linux") == ("ojas-gate-mini", "llamacpp", "Q4_0")
    assert pick_tier("aarch64", set(), 4, "linux")[2] == "Q8_0"
    # undetectable flags on x86 (e.g. Windows without numpy) -> AVX2 tier, never Q4_0 by default
    assert pick_tier("AMD64", set(), 16, "win32") == ("ojas-gate-mini", "llamacpp", "Q8_0")


def test_cpu_flags_sources(monkeypatch):
    from ojas.backends import llamacpp_backend as lb

    monkeypatch.setattr(lb.sys, "platform", "win32")
    monkeypatch.setattr(lb, "_flags_windows", lambda: {"sse4_2", "avx", "avx2"})
    assert "avx2" in lb.cpu_flags()
    monkeypatch.setattr(lb, "_flags_windows", lambda: set())
    monkeypatch.setattr(lb, "_flags_numpy", lambda: {"sse4_2"})
    assert lb.cpu_flags() == {"sse4_2"}  # numpy fallback
    monkeypatch.setattr(lb.sys, "platform", "darwin")
    monkeypatch.setattr(lb, "_flags_macos", lambda: {"avx2", "sse4_2"})
    assert "avx2" in lb.cpu_flags()


def test_cpu_flags_real_machine():
    from ojas.backends.llamacpp_backend import cpu_flags

    flags = cpu_flags()  # must not raise on any platform
    assert isinstance(flags, set)


def test_tier_line_default_hint(monkeypatch):
    from ojas import cli
    from ojas.backends import llamacpp_backend as lb

    monkeypatch.delenv("OJAS_MODEL", raising=False)
    monkeypatch.setattr(lb, "pick_tier", lambda: ("ojas-gate-mini", "llamacpp", "Q8_0"))
    monkeypatch.setattr(lb, "cpu_flags", lambda: set())
    out = cli.tier_line()
    assert "unknown, assumed AVX2" in out and "ojas-gate-mini on llama.cpp Q8_0" in out
    assert "\n" not in out  # the default model is the tier's model: no hint line
    monkeypatch.setenv("OJAS_MODEL", "ojas-gate-nano")
    monkeypatch.setattr(lb, "cpu_flags", lambda: {"sse4_2"})
    assert "--model ojas-gate-mini" in cli.tier_line()


def test_find_gguf_layout(tmp_path, monkeypatch):
    from ojas.backends.llamacpp_backend import find_gguf

    model = tmp_path / "ojas-gate-nano"
    model.mkdir()
    (model / "ojas.json").write_text(json.dumps({"name": "ojas-gate-nano"}))
    (tmp_path / "ojas-gate-nano-Q8_0.gguf").write_bytes(b"x")
    (tmp_path / "ojas-gate-nano-Q4_0.gguf").write_bytes(b"x")
    assert find_gguf(model, "Q8_0").name == "ojas-gate-nano-Q8_0.gguf"
    assert find_gguf(model, "Q4_0").name == "ojas-gate-nano-Q4_0.gguf"
    (tmp_path / "ojas-gate-nano-Q4_0.gguf").unlink()
    assert find_gguf(model, "Q4_0").name == "ojas-gate-nano-Q8_0.gguf"  # falls back
    direct = tmp_path / "ojas-gate-nano-Q8_0.gguf"
    assert find_gguf(direct) == direct
    with pytest.raises(FileNotFoundError):
        find_gguf(tmp_path / "missing", "Q8_0")
    # HF repo id (base-model development fallback) -> $OJAS_HOME/models/<repo lower>-<Q>.gguf
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "smollm2-135m-instruct-Q4_0.gguf").write_bytes(b"x")
    monkeypatch.setenv("OJAS_HOME", str(tmp_path))
    assert find_gguf("HuggingFaceTB/SmolLM2-135M-Instruct", "Q8_0").name.lower() == (
        "smollm2-135m-instruct-q4_0.gguf")
