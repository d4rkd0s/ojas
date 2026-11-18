# SPDX-License-Identifier: CC0-1.0
"""Print the numeric sections of docs/DATASET.md from stats.json and the split files.

    python card.py ~/ojas-data/v1 > /tmp/card_tables.md
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from common import read_jsonl


def main() -> None:
    d = Path(sys.argv[1]).expanduser()
    st = json.loads((d / "stats.json").read_text())
    p = print
    p("## Split sizes and class balance\n")
    p("| Split | Task | Items | Groups | Answers | Ambiguous |")
    p("|---|---|---|---|---|---|")
    for s in ("train", "val", "test"):
        for t, v in st["splits"][s].items():
            ans = ", ".join(f"{k} {n}" for k, n in v["answers"].items())
            p(f"| {s} | {t} | {v['n']:,} | {v['groups']:,} | {ans} | {v['ambiguous_frac'] * 100:.1f} % |")
    p(f"\nTotal kept: **{st['kept']:,}** of {st['candidates']:,} candidates.\n")
    p("## Length (SmolLM2 tokens of `text`)\n")
    p("| Tokens | Items |\n|---|---|")
    for k, v in st["length_tokens_smollm2"].items():
        p(f"| {k} | {v:,} |")
    p(f"\nMean {st['mean_tokens']} tokens.\n")
    p("## Filter and agreement statistics\n")
    p("| Dropped because | Items |\n|---|---|")
    for k, v in st["drop_reasons"].items():
        p(f"| {k} | {v:,} |")
    p("\n| Teacher | Agrees with the writer's intended answer (clear items) |\n|---|---|")
    for k, v in st["teacher_vs_writer_on_clear_items"].items():
        p(f"| {k} | {v * 100:.1f} % |")
    p("\n| Teacher pair | Same top option (all candidates) |\n|---|---|")
    for k, v in st["pairwise_teacher_agreement"].items():
        p(f"| {k.replace('~', ' / ')} | {v * 100:.1f} % |")
    if "retention" in st:
        p("\n| Task / intended answer | Candidates | Kept by the unanimity filter |\n|---|---|---|")
        for k, v in st["retention"].items():
            p(f"| {k} | {v['n']:,} | {v.get('kept', 0) / max(1, v['n']) * 100:.1f} % |")
    p("\n## Sample rows\n")
    rows = read_jsonl(d / "train.jsonl")
    r = random.Random(7)
    picks = []
    for task, amb, n in (("gate", False, 4), ("gate", True, 2), ("change-type", False, 2),
                         ("risk-level", False, 1), ("risk-level", True, 1)):
        pool = [x for x in rows if x["task"] == task and x["ambiguous"] == amb and x["tokens"] < 260]
        picks += r.sample(pool, min(n, len(pool)))
    for x in picks:
        y = {k: x[k] for k in ("id", "task", "options", "answer", "ambiguous", "teachers", "agree", "kind")}
        if x.get("reason"):
            y["reason"] = x["reason"]
        p(f"**{x['id']}** ({x['task']}, {x['kind']}) → `{x['answer']}`\n")
        p("```text\n" + x["text"].strip() + "\n```")
        p("```json\n" + json.dumps(y, ensure_ascii=False) + "\n```\n")


if __name__ == "__main__":
    main()
