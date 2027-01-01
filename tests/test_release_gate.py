# SPDX-License-Identifier: CC0-1.0
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _res(d, name, accs):
    d.joinpath(f"{name}.json").write_text(json.dumps({"results": [
        {"label": k, "tasks": {"gate": {"accuracy_answered": v}}} for k, v in accs.items()]}))


def test_gate_passes_and_fails(tmp_path):
    _res(tmp_path, "v1test", {"base": 0.908, "good": 0.912, "bad": 0.889})
    _res(tmp_path, "v11probe", {"base": 0.908, "good": 0.90, "bad": 0.95})
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/release_gate.py"), "--dir", str(tmp_path),
                        "--baseline", "base", "--candidates", "good,bad", "--sets", "v1test,v11probe"],
                       capture_output=True, text=True)
    g = json.loads((tmp_path / "gate.json").read_text())["results"]
    assert g["good"]["pass"] and not g["bad"]["pass"] and r.returncode == 1


def _preds(d, label, items):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{label}.jsonl", "w") as f:
        for p, ok, thr in items:
            f.write(json.dumps({"task": "gate", "gold": "yes", "options": ["yes", "no"],
                                "probs": [p, 1 - p] if ok else [1 - p, p], "threshold": thr}) + "\n")


def test_matched_coverage_passes_a_model_that_answers_more(tmp_path):
    # baseline answers the 3 most confident (all right); candidate answers all 4, one wrong at the tail
    _preds(tmp_path / "preds-v1test", "base", [(0.99, True, 0.9), (0.97, True, 0.9), (0.95, True, 0.9), (0.6, True, 0.9)])
    _preds(tmp_path / "preds-v1test", "cand", [(0.99, True, 0.5), (0.98, True, 0.5), (0.96, True, 0.5), (0.7, False, 0.5)])
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/release_gate.py"), "--dir", str(tmp_path),
                        "--baseline", "base", "--candidates", "cand", "--sets", "v1test"], capture_output=True, text=True)
    g = json.loads((tmp_path / "gate.json").read_text())["results"]["cand"]
    assert g["pass"] and g["checks"][0]["mode"] == "matched" and r.returncode == 0


def _row(gold, p_top, top_is, thr=0.6, kind="x"):
    opts = ["yes", "no"]
    probs = [p_top, 1 - p_top] if top_is == "yes" else [1 - p_top, p_top]
    return {"task": "gate", "gold": gold, "options": opts, "probs": probs, "threshold": thr, "kind": kind}


def _write(d, label, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _gate(tmp_path, *extra):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/release_gate.py"), "--dir", str(tmp_path),
                        "--baseline", "base", "--candidates", "cand", "--sets", "v1test,v12test", *extra],
                       capture_output=True, text=True)
    return json.loads((tmp_path / "gate.json").read_text())["results"]["cand"], r


def test_honesty_numbers_may_not_rise(tmp_path):
    clear = [_row("yes", 0.95, "yes")] * 8
    # baseline stays unsure on the unclear item; the candidate guesses it
    _write(tmp_path / "preds-v1test", "base", clear + [_row("Ambiguous Input", 0.55, "yes")])
    _write(tmp_path / "preds-v1test", "cand", clear + [_row("Ambiguous Input", 0.8, "yes")])
    g, r = _gate(tmp_path)
    bad = [x["check"] for x in g["checks"] if not x["pass"]]
    assert bad == ["guesses on unclear questions, all sets (no rise)"] and r.returncode == 1
    assert g["honesty"]["v1test"]["candidate"]["guessed"] == 1


def test_confident_error_rise_fails(tmp_path):
    base = [_row("yes", 0.95, "yes")] * 8 + [_row("no", 0.7, "yes")]       # wrong, not confident
    cand = [_row("yes", 0.96, "yes")] * 8 + [_row("no", 0.93, "yes")]      # wrong and confident
    _write(tmp_path / "preds-v1test", "base", base)
    _write(tmp_path / "preds-v1test", "cand", cand)
    g, _ = _gate(tmp_path)
    ce = next(x for x in g["checks"] if x["check"].startswith("confident errors"))
    assert (ce["value"], ce["baseline"], ce["pass"]) == (1, 0, False)


def test_round_targets(tmp_path):
    rows = [_row("yes", 0.95, "yes")] * 4 + [_row("no", 0.8, "yes", kind="progen:touch")] * 3
    _write(tmp_path / "preds-v12test", "base", rows)
    _write(tmp_path / "preds-v12test", "cand", rows)
    g, _ = _gate(tmp_path, "--max-touch-wrong", "v12test=2", "--max-guessed", "0")
    t = next(x for x in g["checks"] if x["check"].startswith("files touched"))
    assert (t["value"], t["pass"]) == (3, False)
    assert next(x for x in g["checks"] if "round target" in x["check"] and "guesses" in x["check"])["pass"]


def test_floor_at_fixed_coverage(tmp_path):
    # 9 of the 10 most confident are right, the 11th and 12th are wrong: 0.75 at full coverage, 0.90 at 10/12
    rows = [(0.99 - i * 0.01, i != 4, 0.0) for i in range(10)] + [(0.55, False, 0.0), (0.52, False, 0.0)]
    _preds(tmp_path / "preds-v1test", "base", rows)
    _preds(tmp_path / "preds-v1test", "cand", rows)
    for extra, ok in (([], False), (["--floor-coverage", "0.83"], True)):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/release_gate.py"), "--dir", str(tmp_path),
                            "--baseline", "base", "--candidates", "cand", "--sets", "v1test", *extra],
                           capture_output=True, text=True)
        g = json.loads((tmp_path / "gate.json").read_text())["results"]["cand"]
        assert next(x for x in g["checks"] if x["check"].startswith("v1 test >="))["pass"] is ok
