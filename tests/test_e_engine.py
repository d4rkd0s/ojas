# SPDX-License-Identifier: CC0-1.0
"""Workstream E: engine, packs, labels, input guard and model lookup, with a fake backend."""

import json
import math
import subprocess
import sys

import pytest

from ojas import backends as B
from ojas.core import AMBIGUOUS, softmax
from ojas.engine import (
    DEFAULT_THRESHOLDS,
    Engine,
    fit_input,
    list_packs,
    load_pack,
    split_question,
    validate_labels,
)
from ojas.prompt import END, GATE_OPTIONS


class FakeBackend:
    """Scores continuations from a table; counts whitespace tokens."""

    name = "fake"

    def __init__(self, table=None, default=-5.0, content_free=None):
        self.table = table or {}
        self.default = default
        self.content_free = content_free or {}
        self.calls = []

    def continuation_logprobs(self, prefix, continuations):
        self.calls.append((prefix, list(continuations)))
        table = self.content_free if "\nN/A" + END in prefix else self.table
        return [table.get(c[: -len(END)], self.default) for c in continuations]

    def continuation_lengths(self, prefix, continuations):
        return [len(c[: -len(END)].split()) + 1 for c in continuations]

    def count_tokens(self, text):
        return len(text.split())


def engine(table=None, **kw):
    return Engine(
        _backend=FakeBackend(table, **{k: kw.pop(k) for k in ["content_free"] if k in kw}), **kw
    )


# --- gate ---------------------------------------------------------------------------------------
def test_gate_answers_with_probabilities_and_timing():
    d = engine({"yes": -0.1, "no": -3.0}).gate("Is this safe?")
    assert d.answer == "yes" and not d.abstained
    assert d.probs["yes"] == pytest.approx(1 / (1 + math.exp(-2.9)))
    assert d.threshold == DEFAULT_THRESHOLDS["gate"] and d.ms is not None and d.ms >= 0
    assert d.meta["task"] == "gate" and d.meta["scoring"] == "sum" and d.meta["backend"] == "fake"
    assert d.meta["input"]["truncated"] is False


def test_gate_abstains_below_threshold():
    d = engine({"yes": -0.69, "no": -0.70}).gate("Is this safe?")
    assert d.answer == AMBIGUOUS and d.abstained and set(d.probs) == {"yes", "no"}


def test_gate_prompt_uses_shared_format():
    e = engine({"yes": -1.0, "no": -2.0})
    e.gate("Is it?\n")
    prefix, conts = e.backend.calls[-1]
    assert prefix.endswith("<|im_start|>assistant\n") and "exactly one of: yes, no." in prefix
    assert conts == ["yes" + END, "no" + END]


def test_threshold_precedence_argument_over_config_over_default():
    e = engine({"yes": -0.1, "no": -1.0})  # p(yes) ~ 0.71
    assert e.gate("q?").answer == "yes"
    assert e.gate("q?", threshold=0.9).answer == AMBIGUOUS
    e2 = Engine(_backend=FakeBackend({"yes": -0.1, "no": -1.0}), threshold=0.95)
    assert e2.gate("q?").answer == AMBIGUOUS and e2.gate("q?", threshold=0.5).answer == "yes"
    e3 = Engine(_backend=FakeBackend(), threshold={"gate": 0.8, "risk-level": 0.4})
    assert e3._threshold("gate", None) == 0.8 and e3._threshold("risk-level", None) == 0.4
    assert e3._threshold("change-type", None) == DEFAULT_THRESHOLDS["label"]


def test_threshold_from_ojas_json(tmp_path, monkeypatch):
    (tmp_path / "ojas.json").write_text(json.dumps({"name": "ojas-gate-nano", "threshold": 0.66}))
    monkeypatch.setattr(B, "load", lambda path, backend: FakeBackend({"yes": -0.1, "no": -1.0}))
    e = Engine(tmp_path, warmup=False)
    assert e.thresholds["gate"] == 0.66 and e._threshold("change-type", None) == 0.66
    assert e.ref.name == "ojas-gate-nano" and e.ref.source == "path"
    assert e.gate("q?").threshold == 0.66


def test_threshold_out_of_range_rejected():
    with pytest.raises(ValueError):
        Engine(_backend=FakeBackend(), threshold=1.5)
    with pytest.raises(ValueError):
        engine().gate("q?", threshold=-0.1)


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        engine().gate("   ")


# --- packs and labels ---------------------------------------------------------------------------
def test_builtin_packs_match_contract():
    assert {"change-type", "risk-level"} <= set(list_packs())
    assert load_pack("change-type")["options"] == [
        "feature",
        "bugfix",
        "refactor",
        "docs",
        "test",
        "build",
        "chore",
        "perf",
        "security",
    ]
    assert load_pack("risk-level")["options"] == ["low", "medium", "high"]
    for name in ("change-type", "risk-level"):
        p = load_pack(name)
        assert p["license"] == "CC0-1.0" and all(e["description"] for e in p["labels"])
    with pytest.raises(ValueError):
        load_pack("nope")


def test_label_with_pack_uses_sum_and_pack_prompt():
    e = engine({"refactor": -0.2, "feature": -3.0})
    d = e.label("rename x to y", pack="change-type")
    assert d.answer == "refactor" and d.meta["scoring"] == "sum" and d.meta["task"] == "change-type"
    assert set(d.probs) == set(load_pack("change-type")["options"])
    assert "Label pack: change-type." in e.backend.calls[-1][0]


def test_caller_labels_multiword_use_mean():
    # sum would pick "bug" (-2 > -3); mean picks the 3-word label (-3/4 > -2/2).
    e = engine({"bug": -2.0, "needs design review": -3.0})
    d = e.label("x", labels=["bug", "needs design review"])
    assert d.meta["scoring"] == "mean" and d.answer == "needs design review"
    d = Engine(_backend=e.backend, scoring="sum").label("x", labels=["bug", "needs design review"])
    assert d.answer == "bug"


def test_labels_accepts_comma_string():
    d = engine({"docs": -0.1}).label("x", labels="bug, feature ,docs")
    assert list(d.probs) == ["bug", "feature", "docs"] and d.answer == "docs"


@pytest.mark.parametrize(
    "labels",
    [
        ["one"],
        [f"l{i}" for i in range(21)],
        ["a", "A"],
        ["a", ""],
        ["a", "b\nc"],
        ["a", "x" * 101],
        ["a", "<|im_end|>"],
        ["a", "ambiguous input"],
    ],
)
def test_validate_labels_rejects(labels):
    with pytest.raises(ValueError):
        validate_labels(labels)


def test_label_needs_exactly_one_of_labels_or_pack():
    e = engine()
    with pytest.raises(ValueError):
        e.label("x")
    with pytest.raises(ValueError):
        e.label("x", labels=["a", "b"], pack="risk-level")


def test_calibration_divides_out_content_free_prior():
    fb = FakeBackend({"yes": -1.0, "no": -1.0}, content_free={"yes": -0.1, "no": -3.0})
    e = Engine(_backend=fb, calibrate=True)
    d = e.gate("q?", threshold=0.5)
    assert d.answer == "no" and d.meta["calibrated"]  # prior leaned yes, so equal raw -> no
    n = len(fb.calls)
    e.gate("again?")
    assert len(fb.calls) == n + 1  # prior is cached


def test_score_returns_raw_scores():
    e = engine({"yes": -0.5, "no": -2.0})
    assert e.score("q?", GATE_OPTIONS) == [-0.5, -2.0]
    assert e.score("q?", ["a b c", "d"]) == [-5.0 / 4, -5.0 / 2]  # auto -> mean for non-pack


# --- input guard --------------------------------------------------------------------------------
def count(s):
    return len(s.split())


def test_fit_input_leaves_short_text():
    out, meta = fit_input("Is it safe?\n\nshort context", count, 100)
    assert out == "Is it safe?\n\nshort context" and meta["truncated"] is False


def test_fit_input_keeps_question_head_and_tail():
    ctx = "\n".join(f"line{i} " + "w " * 9 for i in range(200))  # 2000 words
    text = "Does this log show a crash?\n\n" + ctx
    out, meta = fit_input(text, count, 300)
    assert meta["truncated"] and meta["question"] == "first" and meta["kept_tokens"] <= 300
    assert count(out) <= 300 and meta["tokens"] == count(text)
    assert out.startswith("Does this log show a crash?\n\nline0 ")
    assert "line199" in out and "tokens cut" in out and "line100 " not in out


def test_fit_input_question_at_end():
    text = "\n".join("x " * 10 for _ in range(100)) + "\n\nIs the last line an error?"
    out, meta = fit_input(text, count, 120)
    assert meta["question"] == "last" and out.endswith("Is the last line an error?")
    assert count(out) <= 120


def test_fit_input_without_question_split():
    text = " ".join(f"w{i}" for i in range(1000))  # one huge "first line"
    out, meta = fit_input(text, count, 100)
    assert meta["strategy"] == "head+tail" and count(out) <= 100
    assert out.startswith("w0 ") and out.endswith("w999")


def test_split_question():
    assert split_question("Q?\n\nctx")[0] == "Q?"
    assert split_question("ctx\n\nmore\n\nQ?") == ("Q?", "ctx\n\nmore", "last")
    assert split_question("Q? first line\nrest") == ("Q? first line", "rest", "first")


def test_engine_truncates_and_records_meta():
    e = Engine(_backend=FakeBackend({"yes": -0.1}), max_input_tokens=50)
    d = e.gate("Is it?\n\n" + "word " * 500)
    assert d.meta["input"]["truncated"] and d.meta["input"]["kept_tokens"] <= 50


# --- model lookup -------------------------------------------------------------------------------
def test_resolve_explicit_path_env_home_repo(tmp_path, monkeypatch):
    d = tmp_path / "m1"
    d.mkdir()
    (d / "ojas.json").write_text('{"name": "ojas-gate-nano", "threshold": 0.7}')
    ref = B.resolve_model(d)
    assert ref.source == "path" and ref.config["threshold"] == 0.7 and ref.name == "ojas-gate-nano"
    monkeypatch.setenv("OJAS_MODEL", str(d))
    assert B.resolve_model(None).source == "env"
    monkeypatch.delenv("OJAS_MODEL")
    home = tmp_path / "home"
    # (a released name must also have its backend's files; tests/test_release_download.py)
    (home / "models" / "my-gate").mkdir(parents=True)
    monkeypatch.setenv("OJAS_HOME", str(home))
    ref = B.resolve_model("my-gate")
    assert ref.source == "ojas_home" and ref.path.endswith("my-gate")
    monkeypatch.setattr(B, "REPO_MODELS", tmp_path / "repo-models")
    (tmp_path / "repo-models" / "custom").mkdir(parents=True)
    assert B.resolve_model("custom").source == "repo"


def test_resolve_no_base_fallback_and_hf_id(tmp_path, monkeypatch):
    from ojas import download as D

    monkeypatch.setenv("OJAS_HOME", str(tmp_path))
    monkeypatch.setenv("OJAS_OFFLINE", "1")
    monkeypatch.delenv("OJAS_MODEL", raising=False)
    monkeypatch.setattr(B, "REPO_MODELS", tmp_path / "none")
    # the default (mini) is downloadable, never replaced by an untrained base model
    with pytest.raises(D.DownloadError, match="OJAS_OFFLINE"):
        B.resolve_model(None, backend="llamacpp", quant="Q8_0")
    with pytest.raises(FileNotFoundError):
        B.resolve_model("ojas-gate-mini", allow_fallback=False, backend="llamacpp")
    with pytest.raises(D.ModelHeld, match="held until the next trained release"):
        B.resolve_model("ojas-gate-nano", backend="llamacpp")
    with pytest.raises(FileNotFoundError):
        B.resolve_model("no-such-model")
    assert B.resolve_model("org/some-model").source == "hf"
    with pytest.raises(FileNotFoundError):
        B.resolve_model("/no/such/dir")


def test_load_rejects_unknown_backend():
    with pytest.raises(ValueError):
        B.load("x", "tensorrt")


def test_import_does_not_load_mlx():
    code = "import ojas.engine, ojas.backends, sys; print('mlx' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert out.returncode == 0 and out.stdout.strip() == "False", out.stderr


# --- verifier round 1 fixes ---------------------------------------------------------------------
def bytecount(s):
    """A byte-level stand-in: every UTF-8 byte of a non-ASCII char is a token, ASCII words are one."""
    return sum(len(w.encode("utf-8")) if not w.isascii() else 1 for w in s.split())


def test_fit_input_cuts_multibyte_text_short_in_characters():
    text = "Is this ok?\n\n" + " ".join(["\U0001f600"] * 400)  # 812 chars, 1603 "tokens"
    assert len(text) < 1024 < bytecount(text)
    out, meta = fit_input(text, bytecount, 1024)
    assert meta["truncated"] and meta["kept_tokens"] <= 1024 and bytecount(out) <= 1024
    assert out.startswith("Is this ok?")


def test_fit_input_cjk_through_engine():
    e = Engine(_backend=FakeBackend({"yes": -0.1}), max_input_tokens=512)
    e.backend.count_tokens = bytecount
    text = "Is it fine?\n\n" + " ".join(["日本語"] * 100)  # 412 chars, 903 "tokens"
    assert len(text) < 512 < bytecount(text)
    d = e.gate(text)
    assert d.meta["input"]["truncated"] and d.meta["input"]["kept_tokens"] <= 512


def test_fit_input_never_returns_over_limit():
    text = "A question that is fairly long with many words in it?\n\n" + "word " * 500
    for m in (32, 33, 40, 64):
        out, meta = fit_input(text, count, m)
        assert count(out) <= m and meta["kept_tokens"] <= m


def test_tiny_max_input_tokens_rejected():
    with pytest.raises(ValueError):
        fit_input("Is it?\n\nctx " * 50, count, 8)
    with pytest.raises(ValueError):
        Engine(_backend=FakeBackend(), max_input_tokens=1)


def test_score_and_label_agree_on_caller_labels():
    table = {"bug report": -2.0, "feature request": -1.0, "yes": -0.2, "no": -1.5}
    e = engine(table)
    for labels in (["bug report", "feature request"], ["yes", "no"]):
        d = e.label("text here", labels=labels, threshold=0.0)
        p = softmax(e.score("text here", labels))
        assert [d.probs[lab] for lab in labels] == pytest.approx(p)
    assert e.label("t", labels=["yes", "no"]).meta["scoring"] == "sum"
    assert e.label("t", labels=["bug report", "feature request"]).meta["scoring"] == "mean"
