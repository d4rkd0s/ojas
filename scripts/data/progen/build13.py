# SPDX-License-Identifier: CC0-1.0
"""Build data/v1.3 (round 1, docs/rounds/v1.3.md) from data/v1.2.1.

    python -m progen.build13 --base data/v1.2.1 --out data/v1.3        (run from scripts/data, PYTHONPATH=../../src)

train = v1.2.1 train, minus the rows whose context is held out for the unclear13 test and probe,
        plus unclear13 twins (1,600) and touch13 minimal pairs (1,200 pairs = 2,400 rows);
val   = v1.2.1 val plus a small share of each new family (checkpoint choice and calibration see them);
test  = the new families' held-out test rows (touch13 pairs, and unclear13 clear+twin pairs);
probe = the same for the probe (shifted renderings, questions, names and templates).
The five earlier gold sets (v1 test, v1.1 test/probe, v1.2 test/probe) are never read for training and
stay the release yardsticks; test/probe here are two more sets for the round's own pass marks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import touch13, unclear13

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from ojas.engine import split_question  # noqa: E402

N = {"unclear": {"train": 1600, "val": 120, "test": 200, "probe": 150},
     "touch_pairs": {"train": 1200, "val": 60, "test": 200, "probe": 150}}


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open()]


def write(p: Path, rows: list[dict]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    p.write_text(data)
    return hashlib.sha256(data.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/v1.2.1")
    ap.add_argument("--gold", nargs="*", default=["data/v1/test.jsonl", "data/v1.1/test.jsonl", "data/v1.1/probe.jsonl",
                                                 "data/v1.2/test.jsonl", "data/v1.2/probe.jsonl"])
    ap.add_argument("--out", default="data/v1.3")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every new count (quick checks only)")
    a = ap.parse_args(argv)
    sc = lambda k: max(2, int(k * a.scale))  # noqa: E731
    base, out = Path(a.base), Path(a.out)
    train0, val0 = read(base / "train.jsonl"), read(base / "val.jsonl")
    gold = [r for g in a.gold if Path(g).exists() for r in read(Path(g))]
    print(f"base train {len(train0)} val {len(val0)}; gold rows {len(gold)}", file=sys.stderr)

    u = unclear13.build(train0, split_question, *(sc(N["unclear"][s]) for s in ("train", "test", "probe", "val")),
                        seed=a.seed)
    drop = set(u["held_out_ids"])
    avoid = {r["text"] for r in train0 + val0 + gold}
    t = {s: touch13.generate(s, sc(N["touch_pairs"][s]), a.seed, avoid) for s in ("train", "val", "test", "probe")}

    train = [r for r in train0 if r["id"] not in drop] + u["train"] + t["train"]
    val = val0 + u["val"] + t["val"]
    test = t["test"] + u["test"]
    probe = t["probe"] + u["probe"]
    rng = random.Random(f"{a.seed}|shuffle13")
    for rows in (train, val):
        rng.shuffle(rows)

    # Leak checks: no held-out context in train, no test/probe text in train, no earlier gold row, unique ids.
    held_groups = {r["group"] for r in test + probe if r.get("family") == "unclear13" or r.get("pair_role") == "answerable"}
    assert not any(r.get("group") in held_groups for r in train if unclear13.is_v1_format(r)), "held-out context in train"
    train_texts = {r["text"] for r in train}
    assert not any(r["text"] in train_texts for r in test + probe), "a test/probe text is in train"
    gold_ids = {r["id"] for r in gold}
    ids = [r["id"] for r in train + val + test + probe]
    assert not gold_ids & set(r["id"] for r in train), "an earlier gold row is in train"
    assert len(ids) == len(set(ids)), "duplicate ids"
    trained_templates = set(unclear13.GENERIC) | {q for qs in unclear13.BY_KIND.values() for q in qs}
    assert not trained_templates & set(unclear13.PROBE), "a probe template is also a training template"

    sha = {name: write(out / f"{name}.jsonl", rows)
           for name, rows in (("train", train), ("val", val), ("test", test), ("probe", probe))}
    count = lambda rows: dict(Counter(f'{r.get("family") or "v1.2.1"} {r["answer"]}' for r in rows if  # noqa: E731
                                      r.get("family") in ("unclear13", "touch13") or str(r.get("pair", "")).startswith("u13-")))
    stats = {
        "version": "v1.3", "seed": a.seed, "base": str(base), "sha256": sha,
        "rows": {"train": len(train), "val": len(val), "test": len(test), "probe": len(probe)},
        "removed_from_train": {"held_out_context_rows": len(drop)},
        "new": {"train": count(train), "val": count(val), "test": count(test), "probe": count(probe)},
        "ambiguous_share_train": round(sum(r["answer"] == unclear13.AMB for r in train) / len(train), 4),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
