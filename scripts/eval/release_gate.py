# SPDX-License-Identifier: CC0-1.0
"""Release gate: progress may only go forward.

    python scripts/eval/release_gate.py --dir data/eval --baseline "mini v1.1" \
        --candidates "mini v1.2.1,nano v1.2.1" --sets v1test,v11test,v11probe,v12test,v12probe

Reads <dir>/<set>.json from scripts/eval/run_eval.py and checks, for the gate task of each candidate:
  1. the v1 test answered-accuracy is at least --floor (default 0.90, the MISSION.md band);
  2. on every set, answered-accuracy is no more than --slack (default 0.01) below the baseline.
Writes <dir>/gate.json and <dir>/gate.md and exits 0 when every candidate passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def gate_acc(path: Path, label: str) -> float | None:
    data = json.loads(path.read_text())
    for r in data["results"] if isinstance(data, dict) else data:
        if r["label"] == label:
            return (r["tasks"].get("gate") or {}).get("accuracy_answered")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--sets", default="v1test,v11test,v11probe,v12test,v12probe")
    ap.add_argument("--floor", type=float, default=0.90)
    ap.add_argument("--slack", type=float, default=0.01)
    a = ap.parse_args(argv)
    sets = [s for s in a.sets.split(",") if (a.dir / f"{s}.json").exists()]
    out, ok_all = {}, True
    for cand in [c.strip() for c in a.candidates.split(",") if c.strip()]:
        checks = []
        v1 = gate_acc(a.dir / "v1test.json", cand) if "v1test" in sets else None
        checks.append({"check": f"v1 test >= {a.floor:.2f}", "value": v1,
                       "pass": v1 is not None and v1 >= a.floor})
        for s in sets:
            c, b = gate_acc(a.dir / f"{s}.json", cand), gate_acc(a.dir / f"{s}.json", a.baseline)
            ok = c is not None and (b is None or c >= b - a.slack)
            checks.append({"check": f"{s} >= baseline - {a.slack:.2f}", "value": c, "baseline": b, "pass": ok})
        passed = all(x["pass"] for x in checks)
        ok_all &= passed
        out[cand] = {"pass": passed, "checks": checks}
    (a.dir / "gate.json").write_text(json.dumps({"baseline": a.baseline, "results": out}, indent=1))
    lines = [f"# Release gate (baseline: {a.baseline})", ""]
    for cand, r in out.items():
        lines.append(f"## {cand}: {'PASS' if r['pass'] else 'FAIL'}")
        lines.append("")
        lines.append("| check | candidate | baseline | result |")
        lines.append("|---|---|---|---|")
        for x in r["checks"]:
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            lines.append(f"| {x['check']} | {fmt(x['value'])} | {fmt(x.get('baseline'))} | {'pass' if x['pass'] else 'FAIL'} |")
        lines.append("")
    (a.dir / "gate.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
