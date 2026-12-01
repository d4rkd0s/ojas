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
