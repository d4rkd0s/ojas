# SPDX-License-Identifier: CC0-1.0
"""Release gate: progress may only go forward, compared at matched coverage.

    python scripts/eval/release_gate.py --dir data/eval --baseline "mini v1.1" \
        --candidates "mini v1.2.1,nano v1.2.1" --sets v1test,v11test,v11probe,v12test,v12probe

Rule (Logan, 2026-12-01): compare old and new on the same share of questions answered. For each gold
set, the baseline answers some share of the clear gate items at its own tuned threshold; the candidate
is scored on the same number of its own most confident answers. A candidate passes when:
  1. on the v1 test, its accuracy is at least --floor (default 0.90), at the baseline's coverage or, with
     --floor-coverage, on that fixed share of its most confident answers. (v1.2.1 answers 99 % of the v1
     test at 0.898, and was certified at 96 % coverage with 0.909, so rounds from v1.3 pass 0.96.);
  2. on every set, its accuracy at the baseline's coverage is no more than --slack (default 0.01) below
     the baseline's.
From v1.3 (docs/ROUNDS.md), two honesty numbers are release rules as well, counted over every task:
  3. guesses on unclear questions (gold Ambiguous Input, answered at the model's own threshold), summed
     over the sets, may not rise above the baseline's;
  4. confident errors on the v1 test (clear items answered wrong with top probability >= 0.9) may not rise.
A round can add its own targets: --max-guessed (total) and --max-touch-wrong (per set, "files touched"
questions answered wrong).
Needs per-item predictions (<dir>/preds-<set>/<label>.jsonl from run_eval.py --preds-dir). Without them
for a set, that set falls back to comparing answered-accuracy at each model's own threshold.
Writes <dir>/gate.json and <dir>/gate.md; exits 0 when every candidate passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

AMBIGUOUS = "Ambiguous Input"
YARDSTICKS = ("v1test", "v11test", "v11probe", "v12test", "v12probe")  # the fixed sets round targets count on


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def load_preds(d: Path, label: str) -> list[tuple[float, bool, bool]] | None:
    """[(top prob, correct, answered at own threshold)] for clear gate items, most confident first."""
    f = d / f"{slug(label)}.jsonl"
    if not f.exists():
        return None
    out = []
    for line in f.open():
        r = json.loads(line)
        if r.get("task") != "gate" or r.get("gold") == AMBIGUOUS:
            continue
        p = r["probs"]
        i = max(range(len(p)), key=p.__getitem__)
        out.append((p[i], r["options"][i] == r["gold"], p[i] >= (r.get("threshold") or 0.0)))
    return sorted(out, key=lambda x: -x[0])


def honesty(d: Path, label: str) -> dict | None:
    """Counts over every task in one set's predictions, or None without them."""
    f = d / f"{slug(label)}.jsonl"
    if not f.exists():
        return None
    n = {"unclear": 0, "guessed": 0, "clear": 0, "answered": 0, "confident_errors": 0, "touch_wrong": 0}
    for line in f.open():
        r = json.loads(line)
        p = r["probs"]
        i = max(range(len(p)), key=p.__getitem__)
        answered = p[i] >= (r.get("threshold") or 0.0)
        if r.get("gold") == AMBIGUOUS:
            n["unclear"] += 1
            n["guessed"] += answered
            continue
        n["clear"] += 1
        wrong = answered and r["options"][i] != r["gold"]
        n["answered"] += answered
        n["confident_errors"] += wrong and p[i] >= 0.9
        n["touch_wrong"] += wrong and "touch" in (r.get("kind") or "")
    return n


def json_acc(path: Path, label: str) -> float | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    for r in data["results"] if isinstance(data, dict) else data:
        if r["label"] == label:
            return (r["tasks"].get("gate") or {}).get("accuracy_answered")
    return None


def compare(d: Path, s: str, cand: str, base: str) -> dict:
    pdir = d / f"preds-{s}"
    pb, pc = load_preds(pdir, base), load_preds(pdir, cand)
    if pb and pc and len(pb) == len(pc):
        k = sum(1 for x in pb if x[2])
        if k == 0:
            return {"mode": "matched", "coverage": 0.0, "value": None, "baseline": None}
        b = sum(1 for x in pb if x[2] and x[1]) / k
        c = sum(1 for x in pc[:k] if x[1]) / k
        return {"mode": "matched", "coverage": round(k / len(pb), 4), "value": c, "baseline": b}
    return {"mode": "own-threshold", "coverage": None, "value": json_acc(d / f"{s}.json", cand),
            "baseline": json_acc(d / f"{s}.json", base)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--sets", default="v1test,v11test,v11probe,v12test,v12probe")
    ap.add_argument("--floor", type=float, default=0.90)
    ap.add_argument("--slack", type=float, default=0.01)
    ap.add_argument("--floor-coverage", type=float, help="check the floor at this share answered")
    ap.add_argument("--max-guessed", type=int, help="round target: total guesses on unclear questions")
    ap.add_argument("--max-touch-wrong", default="", help='round target, e.g. "v12test=28,v12probe=14"')
    a = ap.parse_args(argv)
    touch_max = {k: int(v) for k, v in (x.split("=") for x in a.max_touch_wrong.split(",") if x)}
    sets = [s for s in a.sets.split(",") if (a.dir / f"{s}.json").exists() or (a.dir / f"preds-{s}").exists()]
    out, ok_all = {}, True
    for cand in [c.strip() for c in a.candidates.split(",") if c.strip()]:
        checks = []
        for s in sets:
            r = compare(a.dir, s, cand, a.baseline)
            v, b = r["value"], r["baseline"]
            ok = v is not None and (b is None or v >= b - a.slack)
            checks.append({"check": f"{s} vs baseline (slack {a.slack:.2f})", **r, "pass": ok})
            if s == "v1test":
                fr = dict(r)
                pc = load_preds(a.dir / "preds-v1test", cand)
                if a.floor_coverage and pc:
                    k = max(1, round(a.floor_coverage * len(pc)))
                    fr = {"mode": "fixed coverage", "coverage": round(k / len(pc), 4),
                          "value": sum(1 for x in pc[:k] if x[1]) / k, "baseline": None}
                fv = fr["value"]
                checks.append({"check": f"v1 test >= {a.floor:.2f}", **fr, "pass": fv is not None and fv >= a.floor})
        hon = {}
        for s in sets:
            hb, hc = honesty(a.dir / f"preds-{s}", a.baseline), honesty(a.dir / f"preds-{s}", cand)
            if hb and hc:
                hon[s] = {"candidate": hc, "baseline": hb}
        if hon:
            gc = sum(h["candidate"]["guessed"] for h in hon.values())
            gb = sum(h["baseline"]["guessed"] for h in hon.values())
            checks.append({"check": "guesses on unclear questions, all sets (no rise)", "mode": "count",
                           "coverage": None, "value": gc, "baseline": gb, "pass": gc <= gb})
            if a.max_guessed is not None:
                yc = sum(h["candidate"]["guessed"] for s, h in hon.items() if s in YARDSTICKS)
                yb = sum(h["baseline"]["guessed"] for s, h in hon.items() if s in YARDSTICKS)
                checks.append({"check": f"guesses on unclear questions, fixed sets <= {a.max_guessed} (round target)",
                               "mode": "count", "coverage": None, "value": yc, "baseline": yb,
                               "pass": yc <= a.max_guessed})
            if "v1test" in hon:
                cc, cb = (hon["v1test"][k]["confident_errors"] for k in ("candidate", "baseline"))
                checks.append({"check": "confident errors, v1 test (no rise)", "mode": "count",
                               "coverage": None, "value": cc, "baseline": cb, "pass": cc <= cb})
            for s, m in touch_max.items():
                if s in hon:
                    tc, tb = (hon[s][k]["touch_wrong"] for k in ("candidate", "baseline"))
                    checks.append({"check": f"files touched wrong, {s} <= {m} (round target)", "mode": "count",
                                   "coverage": None, "value": tc, "baseline": tb, "pass": tc <= m})
        passed = bool(checks) and all(x["pass"] for x in checks)
        ok_all &= passed
        out[cand] = {"pass": passed, "checks": checks, "honesty": hon}
    (a.dir / "gate.json").write_text(json.dumps({"baseline": a.baseline, "rule": "matched coverage",
                                                  "results": out}, indent=1))
    fmt = lambda v: "n/a" if v is None else (str(v) if isinstance(v, int) else f"{v:.3f}")
    lines = [f"# Release gate (baseline: {a.baseline}; compared at the baseline's coverage)", ""]
    for cand, r in out.items():
        lines += [f"## {cand}: {'PASS' if r['pass'] else 'FAIL'}", "",
                  "| check | mode | coverage | candidate | baseline | result |", "|---|---|---|---|---|---|"]
        for x in r["checks"]:
            cov = "" if x["coverage"] is None else f"{x['coverage']:.0%}"
            lines.append(f"| {x['check']} | {x['mode']} | {cov} | {fmt(x['value'])} | {fmt(x['baseline'])} | "
                         f"{'pass' if x['pass'] else 'FAIL'} |")
        lines.append("")
        if r["honesty"]:
            lines += ["Honesty numbers (candidate / baseline), every task:", "",
                      "| set | guessed on unclear | confident errors | answered (clear) | files touched wrong |",
                      "|---|---|---|---|---|"]
            for s, h in r["honesty"].items():
                c, b = h["candidate"], h["baseline"]
                lines.append(f"| {s} | {c['guessed']} / {b['guessed']} of {c['unclear']} | "
                             f"{c['confident_errors']} / {b['confident_errors']} | {c['answered']} / {b['answered']} "
                             f"of {c['clear']} | {c['touch_wrong']} / {b['touch_wrong']} |")
            lines.append("")
    (a.dir / "gate.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
