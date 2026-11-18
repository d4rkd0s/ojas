#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Run the Ojas eval and write docs/EVAL.md (workstream D). `make eval` calls this.

    PYTHONPATH=src python scripts/eval/run_eval.py --gold data/v1/test.jsonl --out-md docs/EVAL.md
    ... --run "label=nano trained,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano"
    ... --limit 50                      # quick: at most 50 items per task
    ... --merge a.json b.json           # one EVAL.md from runs made on several hosts

With no --run, models are discovered: trained ojas-gate-nano/mini (MLX dir, and llama.cpp
Q8_0/Q4_0 GGUFs beside it when the llama.cpp backend exists) and the base SmolLM2 models.
The Haiku-class baseline runs only when ANTHROPIC_API_KEY is set; it is measured against gold,
never used to label anything, and its per-item answers are not saved.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
import sys
from pathlib import Path

from ojas.eval import haiku
from ojas.eval import report as R
from ojas.eval import runner as E

ROOT = Path(__file__).resolve().parents[2]


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=False).stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def input_size_note() -> str:
    p = ROOT / "docs" / "INPUT_SIZE.md"
    return ("safe maximum in docs/INPUT_SIZE.md (workstream A)" if p.exists()
            else "not yet measured (docs/INPUT_SIZE.md missing)")


def jsonable(results: list[dict]) -> list[dict]:
    return json.loads(json.dumps(results, default=lambda o: o.__dict__))


def merge(paths: list[str]) -> dict:
    parts = [json.loads(Path(p).read_text()) for p in paths]
    shas = {p["gold"]["sha256"] for p in parts}
    if len(shas) != 1:
        raise SystemExit(f"--merge: results come from different gold files ({len(shas)})")
    out = parts[0]
    for p in parts[1:]:
        out["results"] += p["results"]
        out["agreement"] += p.get("agreement", [])
        out["meta"]["hosts"] += p["meta"]["hosts"]
        out["meta"]["notes"] += [n for n in p["meta"]["notes"] if n not in out["meta"]["notes"]]
        out["tasks"] += [t for t in p["tasks"] if t not in out["tasks"]]
        out["meta"]["fixture"] = out["meta"]["fixture"] or p["meta"]["fixture"]
    seen: dict[str, int] = {}
    for r in out["results"]:
        seen[r["label"]] = seen.get(r["label"], 0) + 1
    for r in out["results"]:  # same model on two hosts: name the tier so sections stay distinct
        if seen[r["label"]] > 1:
            r["label"] = f"{r['label']} on {r['tier']}"
    out["meta"]["command"] = "scripts/eval/run_eval.py --merge " + " ".join(paths)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", default="data/v1/test.jsonl")
    ap.add_argument("--run", action="append", default=[], help="label=..,model=..,backend=..")
    ap.add_argument("--sizes", default="nano,mini", help="sizes to discover when no --run")
    ap.add_argument("--limit", type=int, default=None, help="max items per task (quick run)")
    ap.add_argument("--out-json", default=None,
                    help="metrics JSON (default data/eval/results.json, not committed)")
    ap.add_argument("--out-md", default=None, help="markdown report, e.g. docs/EVAL.md")
    ap.add_argument("--preds-dir", default=None, help="write per-item predictions (not Haiku)")
    ap.add_argument("--fixture", action="store_true", help="mark the report as a fixture run")
    ap.add_argument("--no-haiku", action="store_true", help="skip the baseline even with a key")
    ap.add_argument("--merge", nargs="+", default=None, help="render from saved results JSONs")
    a = ap.parse_args(argv)

    if a.merge:
        res = merge(a.merge)
    else:
        gold_path = Path(a.gold)
        if not gold_path.exists():
            log(f"gold file {gold_path} not found. The v1 gold set is data/v1/test.jsonl "
                "(workstream B); `make eval-fixture` runs the pipeline on the code fixture.")
            return 2
        rows = E.sample(E.load_gold(gold_path), a.limit)
        tasks = E.task_order({r["task"] for r in rows})
        notes: list[str] = []
        if a.run:
            specs = [E.parse_run(s) for s in a.run]
        else:
            specs, notes = E.discover_runs([s for s in a.sizes.split(",") if s])
        if haiku.available() and not a.no_haiku:
            specs.append(E.RunSpec("Haiku-class baseline", haiku.MODEL, "haiku", "baseline"))
            haiku_note = f"measured: {haiku.MODEL}, same gold labels, measurement only"
        else:
            haiku_note = "not measured: no API key"
        if not specs:
            log("no runnable models found; see notes: " + "; ".join(notes))
            return 2
        host = E.host_info()
        runs = []
        for spec in specs:
            log(f"running {spec.label} ({spec.model}, {spec.backend}) on {len(rows)} items")
            try:
                runs.append(E.run_one(spec, rows, progress=log))
            except Exception as e:  # noqa: BLE001 - one broken tier must not hide the others
                notes.append(f"{spec.label}: failed ({type(e).__name__}: {e})")
                log(f"  FAILED: {e}")
                continue
            if a.preds_dir and spec.backend != "haiku":
                d = Path(a.preds_dir)
                d.mkdir(parents=True, exist_ok=True)
                safe = "".join(c if c.isalnum() else "_" for c in spec.label)
                with open(d / f"{safe}.jsonl", "w") as f:
                    f.writelines(json.dumps(p) + "\n" for p in runs[-1]["preds"])
        res = {
            "meta": {
                "date": dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
                "command": "scripts/eval/run_eval.py " + " ".join(
                    shlex.quote(x) for x in (argv if argv is not None else sys.argv[1:])),
                "commit": commit(),
                "hosts": [host],
                "notes": [f"[{host.get('system')} {host.get('machine')}] {n}" for n in notes],
                "fixture": a.fixture,
                "limit": a.limit,
                "haiku_note": haiku_note,
                "input_size_note": input_size_note(),
            },
            "gold": E.gold_summary(rows, gold_path) | {"path": str(a.gold)},
            "tasks": tasks,
            "results": jsonable(E.evaluate(runs, host)),
            "agreement": E.baseline_agreement(runs),
        }

    out_json = a.out_json or "data/eval/results.json"
    if not a.merge or a.out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
        log(f"wrote {out_json}")
    md = R.render(res)
    if a.out_md:
        Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_md).write_text(md)
        log(f"wrote {a.out_md}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
