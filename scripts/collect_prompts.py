# SPDX-License-Identifier: CC0-1.0
"""Collect clean single-turn English prompts from OASST2 (Apache-2.0, human-written).

Usage: python scripts/collect_prompts.py --out data/prompts.oasst2.jsonl [--limit N]
"""

from __future__ import annotations

import argparse
import json
import re

from datasets import load_dataset

CODE_HINT = re.compile(r"```|\bdef |\bfunction\b|#include|\bSELECT\b", re.IGNORECASE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=400)
    args = ap.parse_args()

    ds = load_dataset("OpenAssistant/oasst2", split="train")
    seen: set[str] = set()
    kept = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in ds:
            if row["parent_id"] is not None or row["role"] != "prompter":
                continue
            if row["lang"] != "en" or row.get("deleted"):
                continue
            text = " ".join(row["text"].split())
            if not 8 <= len(text) <= args.max_chars or CODE_HINT.search(text):
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            fh.write(json.dumps({
                "id": f"oasst2-{row['message_id']}",
                "source": "OpenAssistant/oasst2",
                "source_license": "Apache-2.0",
                "prompt": text,
            }) + "\n")
            kept += 1
            if args.limit and kept >= args.limit:
                break
    print(f"kept {kept} prompts -> {args.out}")


if __name__ == "__main__":
    main()
