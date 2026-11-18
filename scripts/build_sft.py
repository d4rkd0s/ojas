# SPDX-License-Identifier: CC0-1.0
"""Turn generated answers into mlx_lm chat-format splits, holding out test prompts.

The model is trained WITHOUT a system prompt so terseness lives in the weights.
Test prompts are held out entirely (never trained on), whether or not they passed.

Usage: python scripts/build_sft.py --src data/sft.oasst2.jsonl --out data/sft --test 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--valid", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    with open(args.src, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    random.Random(args.seed).shuffle(rows)
    test, rest = rows[: args.test], rows[args.test :]
    good = [r for r in rest if r["passed"]]
    valid, train = good[: args.valid], good[args.valid :]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def chat(r: dict) -> dict:
        return {"messages": [{"role": "user", "content": r["prompt"]},
                             {"role": "assistant", "content": r["answer"]}]}

    for name, split in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(chat(r)) + "\n" for r in split)
    with open(out / "test_prompts.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n" for r in test)
    print(f"train {len(train)}  valid {len(valid)}  held-out test prompts {len(test)}")


if __name__ == "__main__":
    main()
