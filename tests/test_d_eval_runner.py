# SPDX-License-Identifier: CC0-1.0
"""Workstream D: runner, report and baseline gating, with a fake contract Backend (no model)."""

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ojas.eval import engines, haiku
from ojas.eval import report as R
from ojas.eval import runner as E
from ojas.prompt import END

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "eval_gold_fixture.jsonl"


class FakeBackend:
    """Implements ojas.core.Backend. An option scores 0 if it appears in the user's text, else -3;
    "ambiguous" in the text makes every option score the same."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def count_tokens(self, text):
        return len(text.split())

    def continuation_logprobs(self, prefix, continuations):
        self.calls += 1
        user = prefix.split("<|im_start|>user\n", 1)[1].split(END, 1)[0].lower()
        if "ambiguous" in user:
            return [-1.0] * len(continuations)
        return [0.0 if c[: -len(END)].lower() in user else -3.0 for c in continuations]


ROWS = [
    {"id": "1", "task": "gate", "text": "answer yes please", "options": ["yes", "no"],
     "answer": "yes"},
    {"id": "2", "task": "gate", "text": "answer no please", "options": ["yes", "no"],
     "answer": "yes"},
    {"id": "3", "task": "gate", "text": "this is ambiguous", "options": ["yes", "no"],
     "answer": "Ambiguous Input", "ambiguous": True},
    {"id": "4", "task": "risk-level", "text": "risk is high", "options": ["low", "medium", "high"],
     "answer": "high"},
    {"id": "5", "task": "issue-kind", "text": "a feature request here",
     "options": ["bug", "feature request", "docs"], "answer": "feature request"},
]


def write_gold(tmp_path, rows=ROWS):
    p = tmp_path / "gold.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_load_gold_validates(tmp_path):
    rows = E.load_gold(write_gold(tmp_path))
    assert len(rows) == 5 and rows[2]["ambiguous"] and not rows[0]["ambiguous"]
    bad = dict(ROWS[0], answer="maybe")
    with pytest.raises(ValueError, match="not in options"):
        E.load_gold(write_gold(tmp_path, [bad]))
    with pytest.raises(ValueError, match="duplicate"):
        E.load_gold(write_gold(tmp_path, [ROWS[0], ROWS[0]]))
    with pytest.raises(ValueError, match="missing"):
        E.load_gold(write_gold(tmp_path, [{"id": "x", "task": "gate"}]))


def test_fixture_is_valid_gold():
    rows = E.load_gold(FIXTURE)
    assert {r["task"] for r in rows} == {"gate", "change-type", "risk-level", "issue-kind"}
    assert any(r["ambiguous"] for r in rows)
    assert all("not data" in r["source"] for r in rows)


def test_sample_is_deterministic_per_task():
    rows = [dict(ROWS[0], id=str(i)) for i in range(20)] + [dict(ROWS[3], id=f"r{i}")
                                                            for i in range(5)]
    a, b = E.sample(rows, 3), E.sample(list(reversed(rows)), 3)
    assert [r["id"] for r in a] == [r["id"] for r in b] and len(a) == 6
    assert E.sample(rows, None) == rows


def test_parse_run():
    s = E.parse_run("label=n,model=/m/x.gguf,backend=llamacpp,role=trained,size=nano,quant=Q4_0")
    assert (s.label, s.backend, s.quant) == ("n", "llamacpp", "Q4_0")
    assert E.parse_run("model=HuggingFaceTB/SmolLM2-135M-Instruct").label == \
        "SmolLM2-135M-Instruct"
    with pytest.raises(ValueError):
        E.parse_run("label=x")
    with pytest.raises(ValueError):
        E.parse_run("model=x,colour=red")


def test_run_and_evaluate_with_fake_backend(tmp_path):
    rows = E.load_gold(write_gold(tmp_path))
    fake = FakeBackend()
    eng = engines.BackendEngine(fake)
    spec = E.RunSpec("fake", "fake", "mlx", "base")
    run = E.run_one(spec, rows, engine=eng, kind="given")
    assert fake.calls == 1 + len(rows)  # warm-up + one scoring per item
    p = {x["id"]: x for x in run["preds"]}
    assert p["1"]["probs"][0] > 0.9 and p["2"]["probs"][1] > 0.9
    assert p["3"]["probs"] == pytest.approx([0.5, 0.5])
    assert p["4"]["options"][max(range(3), key=p["4"]["probs"].__getitem__)] == "high"
    assert p["1"]["threshold"] == 0.7 and p["4"]["threshold"] == 0.5
    assert p["1"]["tokens"] == 3 and p["1"]["ms"] >= 0
    res = E.evaluate([run], E.host_info())[0]
    g = res["tasks"]["gate"]
    assert g["n_clear"] == 2 and g["accuracy_answered"] == 0.5 and g["coverage"] == 1.0
    assert g["ambiguous_abstain_recall"] == 1.0 and g["abstain_precision"] == 1.0
    assert list(res["tasks"]) == ["gate", "risk-level", "issue-kind"]
    assert res["tasks"]["issue-kind"]["raw_accuracy"] == 1.0  # multi-word label wins


def test_engine_contract_if_available(tmp_path):
    """When workstream E's engine is importable, the runner drives it through its public API."""
    eng_mod = pytest.importorskip("ojas.engine")
    eng = eng_mod.Engine(_backend=FakeBackend())
    rows = E.load_gold(write_gold(tmp_path))
    run = E.run_one(E.RunSpec("e", "e", "mlx", "base"), rows, engine=eng, kind="ojas.engine")
    assert len(run["preds"]) == len(rows)


def test_render_report_sections(tmp_path):
    rows = E.load_gold(write_gold(tmp_path))
    runs = [E.run_one(E.RunSpec("fake base", "f", "mlx", "base", "nano"), rows,
                      engine=engines.BackendEngine(FakeBackend()))]
    host = E.host_info()
    res = {"meta": {"date": "d", "command": "c", "hosts": [host], "notes": ["n1"],
                    "fixture": True, "limit": None, "haiku_note": "not measured: no API key",
                    "input_size_note": "x"},
           "gold": E.gold_summary(rows, write_gold(tmp_path)),
           "tasks": E.task_order({r["task"] for r in rows}),
           "results": E.evaluate(runs, host), "agreement": []}
    md = R.render(json.loads(json.dumps(res, default=lambda o: o.__dict__)))
    for s in ("FIXTURE RUN, NOT RESULTS", "## Release bar", "not measured: no API key",
              "90-95 %", "## Side by side", "## Risk-coverage", "## Reliability",
              "## Input length buckets", "## Latency per tier", "base models"):
        assert s in md, s
    assert "pass/fail" not in md.lower()


def test_verdicts():
    assert R.acc_verdict(0.85).startswith("below") and R.acc_verdict(0.92) == "in band"
    assert R.acc_verdict(0.97).startswith("above") and R.acc_verdict(None) == "not measured"
    assert R.speed_verdict(999).startswith("meets") and R.speed_verdict(1000).startswith("misses")
    assert R.calib_verdict(0.04, {"n": 0}).startswith("ECE within")
    assert "off by more than" in R.calib_verdict(0.2, {"n": 5, "accuracy": 0.6, "mean_conf": 0.9})


def test_haiku_only_with_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not haiku.available()
    with pytest.raises(RuntimeError, match="not measured: no API key"):
        haiku.HaikuEngine()
    assert haiku.parse_answer("Yes.", ["yes", "no"]) == "yes"
    assert haiku.parse_answer("feature request", ["bug", "feature request"]) == "feature request"
    assert haiku.parse_answer("ambiguous input", ["yes", "no"]) == "Ambiguous Input"
    assert haiku.parse_answer("yes or no", ["yes", "no"]) == "Ambiguous Input"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "scripts/eval/run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_end_to_end_with_fake(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(engines, "load_engine",
                        lambda model, backend="auto": (engines.BackendEngine(FakeBackend()), "shim"))
    mod = _load_script()
    md, js = tmp_path / "EVAL.md", tmp_path / "r.json"
    rc = mod.main(["--gold", str(FIXTURE), "--fixture", "--out-md", str(md), "--out-json", str(js),
                   "--preds-dir", str(tmp_path / "preds"),
                   "--run", "label=fake nano,model=x,backend=mlx,role=base,size=nano"])
    assert rc == 0 and "FIXTURE RUN" in md.read_text()
    res = json.loads(js.read_text())
    assert res["results"][0]["tasks"]["gate"]["n"] == 7
    assert len((tmp_path / "preds" / "fake_nano.jsonl").read_text().splitlines()) == 17
    # merge two result files into one report
    rc = mod.main(["--merge", str(js), str(js), "--out-md", str(tmp_path / "m.md"),
                   "--out-json", str(tmp_path / "m.json")])
    merged = json.loads((tmp_path / "m.json").read_text())["results"]
    assert rc == 0 and len(merged) == 2 and all(" on " in r["label"] for r in merged)


def test_cli_missing_gold(tmp_path):
    assert _load_script().main(["--gold", str(tmp_path / "nope.jsonl")]) == 2


def test_importing_eval_does_not_import_mlx():
    # Fresh interpreter: deleting mlx from this process's sys.modules and re-importing it later
    # re-initialises MLX's native Metal layer and aborts the whole test run.
    import subprocess

    code = ("import sys, ojas.eval.metrics, ojas.eval.report, ojas.eval.runner; "
            "sys.exit(any(m.startswith('mlx') for m in sys.modules))")
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0
