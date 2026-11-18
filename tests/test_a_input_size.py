# SPDX-License-Identifier: CC0-1.0
"""Workstream A: the input-size probe and study runner (no model needed)."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "input_size"))

import probe
import run_study

from ojas.prompt import build_prompt


def wc(text: str) -> int:  # stand-in tokenizer: whitespace words
    return len(text.split())


def oracle(item: dict) -> str:
    """Re-derive the label from the text alone, independently of the generator."""
    text = item["text"]
    q = text.split("\n", 1)[0]
    if item["kind"] == "config":
        key = re.search(r"`([^`]+)`", q).group(1)
        vals = re.findall(rf"^{re.escape(key)}: (\S+)$", text, re.MULTILINE)
        assert len(vals) == 1, "decisive key must appear exactly once"
        val = int(vals[0])
        if m := re.search(r"set to (-?\d+)\?", q):
            return "yes" if val == int(m.group(1)) else "no"
        t = int(re.search(r"greater than (-?\d+)\?", q).group(1))
        return "yes" if val > t else "no"
    if item["kind"] == "log":
        svc = re.search(r"`([^`]+)`", q).group(1)
        return "yes" if re.search(rf"ERROR \[{re.escape(svc)}\]", text) else "no"
    if item["kind"] == "diff":
        fn = re.search(r"`([^`]+)`", q).group(1)
        return "yes" if re.search(rf"^-def {re.escape(fn)}\(", text, re.MULTILINE) else "no"
    raise AssertionError(item["kind"])


@pytest.mark.parametrize("target", [128, 512, 2048])
def test_labels_match_oracle_and_lengths(target):
    items = probe.probe_items(36, target, wc, seed=7)
    for it in items:
        assert oracle(it) == it["answer"], it["id"]
        assert it["prompt_tokens"] <= target
        assert it["prompt_tokens"] == wc(build_prompt(it["text"]))
    # padded to within one distractor unit (a diff hunk is the biggest, < 40 words)
    assert all(target - it["prompt_tokens"] < 40 for it in items)


def test_balanced_grid():
    items = probe.probe_items(36, 256, wc)
    assert sum(it["answer"] == "yes" for it in items) == 18
    assert {(it["kind"], it["depth"]) for it in items} == {
        (k, d) for k in probe.KINDS for d in probe.DEPTHS}


def test_same_question_at_every_length():
    a = probe.probe_items(12, 128, wc, seed=3)
    b = probe.probe_items(12, 4096, wc, seed=3)
    for x, y in zip(a, b):
        assert x["text"].split("\n", 1)[0] == y["text"].split("\n", 1)[0]
        assert x["answer"] == y["answer"]
        assert len(y["text"]) > 10 * len(x["text"]) or x["prompt_tokens"] > 100


def test_fact_sits_at_requested_depth():
    for it in probe.probe_items(18, 3000, wc, seed=1, kinds=("config",)):
        key = re.search(r"`([^`]+)`", it["text"]).group(1)
        lines = it["text"].split("\n")[3:]  # skip question, blank, header
        pos = next(i for i, ln in enumerate(lines) if ln.startswith(key + ":"))
        assert abs(pos / len(lines) - it["depth"]) < 0.05


def test_pad_gate_items_keeps_item_and_question_first():
    rows = [{"id": "g1", "task": "gate", "text": "Is the port 8080?\n\nport: 8080\nhost: a",
             "options": ["yes", "no"], "answer": "yes"},
            {"id": "g2", "task": "gate", "text": "Does it fail?\nERROR boom", "answer": "no"}]
    out = probe.pad_gate_items(rows, 400, wc)
    assert out[0]["text"].startswith("Is the port 8080?\n\nContext:")
    assert "port: 8080\nhost: a" in out[0]["text"]
    assert out[1]["text"].startswith("Does it fail?") and "ERROR boom" in out[1]["text"]
    assert all(380 < r["prompt_tokens"] <= 400 for r in out)
    assert out[0]["answer"] == "yes" and rows[0]["text"].startswith("Is the port")  # not mutated


class OracleScorer:
    """Fake backend: puts 0.9 on the oracle answer. Lets the runner be tested without a model."""

    name = "fake"

    def __init__(self):
        self.last = {}
        self._item = None

    def count_tokens(self, text):
        return wc(text)

    def continuation_logprobs(self, prefix, conts):
        user = prefix.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        kind = ("config" if "service.yaml" in user else "log" if "journalctl" in user else "diff")
        ans = oracle({"text": user, "kind": kind})
        self.last = {"prompt_tokens": wc(prefix), "tokenize_ms": 0, "prefill_ms": 1,
                     "options_ms": 1, "total_ms": 2}
        import math
        return [math.log(0.9) if c.startswith(ans) else math.log(0.1) for c in conts]


def test_runner_accuracy_and_latency_with_fake_scorer(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "load_scorer", lambda *a, **k: OracleScorer())
    monkeypatch.setattr(run_study, "backend_info", lambda s, a: {"scorer": "fake"})
    out = tmp_path / "acc.json"
    run_study.main(["accuracy", "--backend", "mlx", "--model", "x", "--lengths", "128,512",
                    "--n", "18", "--threshold", "0.95", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["complete"] is True
    for r in doc["results"]:
        assert r["overall"]["accuracy"] == 1.0
        assert r["overall"]["auc_yes"] == 1.0
        assert r["overall"]["abstain_rate"] == 1.0  # 0.9 < 0.95 threshold
    out2 = tmp_path / "lat.json"
    run_study.main(["latency", "--backend", "mlx", "--model", "x", "--lengths", "128,256",
                    "--reps", "2", "--out", str(out2)])
    lat = json.loads(out2.read_text())["results"]
    assert [r["length"] for r in lat] == [128, 256] and lat[0]["reps"] == 2


def test_summarize_math():
    rows = [{"answer": "yes", "pred": "yes", "dec_answer": "yes", "probs": {"yes": .8, "no": .2}},
            {"answer": "no", "pred": "yes", "dec_answer": "Ambiguous Input",
             "probs": {"yes": .55, "no": .45}}]
    s = run_study.summarize(rows, 0.6)
    assert s["accuracy"] == 0.5 and s["yes_rate"] == 1.0
    assert s["abstain_rate"] == 0.5 and s["accuracy_when_answering"] == 1.0
    assert s["auc_yes"] == 1.0
    assert abs(s["brier"] - ((0.2 ** 2 + 0.55 ** 2) / 2)) < 1e-9


@pytest.mark.parametrize("target", [256, 2048])
def test_lookup_probe(target):
    items = probe.lookup_items(12, target, wc, seed=2)
    for it in items:
        key = re.search(r"`([^`]+)`", it["text"]).group(1)
        assert re.findall(rf"^{re.escape(key)}: (\d+)$", it["text"], re.MULTILINE) == [it["answer"]]
        assert sorted(it["options"]) == sorted(set(it["options"])) and it["answer"] in it["options"]
        nums = re.findall(r"^\S+: (\d+)$", it["text"], re.MULTILINE)
        assert sorted(nums) == sorted(it["options"])  # every option sits in the context once
        assert target - 80 < it["prompt_tokens"] <= target + 20


@pytest.mark.parametrize("target", [512, 1024, 2048, 8184])
def test_lookup_keys_unique(target):
    """Verifier finding 2026-11-18: padding reused the asked key with a text value, so under YAML
    last-wins the true answer was not among the options. Every key holding an option (the asked key
    and its three decoys) must occur exactly once in the context."""
    for it in probe.lookup_items(30, target, wc, seed=0):
        keys = [ln.split(":", 1)[0] for ln in it["text"].split("\n")[3:] if ": " in ln]
        key = re.search(r"`([^`]+)`", it["text"]).group(1)
        assert keys.count(key) == 1, (it["id"], key)
        numeric = re.findall(r"^(\S+): \d+$", it["text"], re.MULTILINE)
        assert len(numeric) == 4
        for k in numeric:
            assert keys.count(k) == 1, (it["id"], k)


def test_report_merges_fill_runs(tmp_path):
    import report
    base = {"mode": "accuracy", "label": "T", "args": {"n": 3}, "host": {}, "results": [
        {"length": 128, "overall": {"n": 3}}, {"length": 8184, "error": "out of memory"}]}
    fill = {"mode": "accuracy", "label": "T", "args": {"n": 3}, "host": {}, "results": [
        {"length": 8184, "overall": {"n": 3}}]}
    partial = {"mode": "accuracy", "label": "T", "args": {"n": 3}, "host": {}, "results": [
        {"length": 128, "overall": {"n": 1}}]}
    for name, d in (("a.json", base), ("b.json", fill), ("c.json", partial)):
        (tmp_path / name).write_text(json.dumps(d))
    docs = report.load(tmp_path)
    assert len(docs) == 1
    assert [("error" in r, r.get("overall", {}).get("n")) for r in docs[0]["results"]] == [
        (False, 3), (False, 3)]
