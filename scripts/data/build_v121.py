# SPDX-License-Identifier: CC0-1.0
"""Dataset v1.2.1 = v1.2 train + more v1 replay (keeps the v1 skills), same val; seed-deterministic.

    python scripts/data/build_v121.py --v1 data/v1 --v12 data/v1.2 --out data/v1.2.1 --extra 6000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--v12", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1211)
    a = ap.parse_args()
    v12 = [json.loads(l) for l in open(a.v12 / "train.jsonl")]
    have = {r["id"] for r in v12}
    pool = [json.loads(l) for l in open(a.v1 / "train.jsonl")]
    pool = [r for r in pool if r["id"] not in have and r["task"] == "gate"]
    rng = random.Random(a.seed)
    by = {k: [r for r in pool if r["answer"] == k] for k in ("yes", "no", "Ambiguous Input")}
    for v in by.values():
        rng.shuffle(v)
    n_amb = min(len(by["Ambiguous Input"]), round(a.extra * 0.08))
    half = (a.extra - n_amb) // 2
    extra = by["yes"][:half] + by["no"][:half] + by["Ambiguous Input"][:n_amb]
    rows = v12 + extra
    rng.shuffle(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "val.jsonl").write_text((a.v12 / "val.jsonl").read_text())
    print(f"train {len(rows)} (v1.2 {len(v12)} + v1 extra {len(extra)}: yes {half}, no {half}, ambiguous {n_amb})")


if __name__ == "__main__":
    main()
