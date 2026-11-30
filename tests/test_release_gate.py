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
