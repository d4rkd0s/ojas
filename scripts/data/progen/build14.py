# SPDX-License-Identifier: CC0-1.0
"""Build data/v1.4 (round 2, docs/rounds/v1.4.md) from data/v1.3.

    python -m progen.build14 --base data/v1.3 --out data/v1.4      (run from scripts/data)

train = v1.3 train + para14 (api break_import and sql fail_rows, many phrasings, 1,200 rows each);
val   = v1.3 val + 100 each; test = v1.3 test + 200 each on held-out phrasings; probe = v1.3 probe.
Mini and large both train on this, so size and data effects can be told apart (docs/rounds/v1.4.md).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from . import para14
from .build13 import read, write

N = {"train": 1200, "val": 100, "test": 200}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/v1.3")
    ap.add_argument("--gold", nargs="*", default=["data/v1.1/probe.jsonl", "data/v1.1/test.jsonl"])
    ap.add_argument("--out", default="data/v1.4")
    ap.add_argument("--seed", type=int, default=14)
    a = ap.parse_args(argv)
    base, out = Path(a.base), Path(a.out)
    files = {s: read(base / f"{s}.jsonl") for s in ("train", "val", "test", "probe")}
    gold = [r for g in a.gold if Path(g).exists() for r in read(Path(g))]
    avoid = {r["text"] for rows in files.values() for r in rows} | {r["text"] for r in gold}
    new = {}
    for s, n in N.items():
        new[s] = para14.generate(s, n, a.seed + {"train": 0, "val": 1, "test": 2}[s], avoid)
        avoid |= {r["text"] for r in new[s]}
    train = files["train"] + new["train"]
    val = files["val"] + new["val"]
    test = files["test"] + new["test"]
    probe = files["probe"]
    random.Random(f"{a.seed}|shuffle14").shuffle(train)
    ids = [r["id"] for r in train + val + test + probe]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert not {r["text"] for r in test} & {r["text"] for r in train}, "a test text is in train"
    sha = {k: write(out / f"{k}.jsonl", v) for k, v in (("train", train), ("val", val), ("test", test), ("probe", probe))}
    stats = {"version": "v1.4", "seed": a.seed, "base": str(base), "sha256": sha,
             "rows": {"train": len(train), "val": len(val), "test": len(test), "probe": len(probe)},
             "new": {s: {f"{f} {ans}": sum(1 for r in v if r["family"] == f and r["answer"] == ans)
                         for f in ("api14", "sql14") for ans in ("yes", "no")} for s, v in new.items()},
             "inverted_train": sum(r["inverted"] for r in new["train"])}
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
