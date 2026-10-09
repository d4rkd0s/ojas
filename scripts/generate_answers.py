# SPDX-License-Identifier: CC0-1.0
"""Generate terse teacher answers with an open-weight model on MLX, then filter.

Each prompt gets k sampled candidates. The longest candidate that passes every
format filter becomes the SFT answer (most information inside the budget).
Failing candidates are kept as `rejected` material for preference training.

Usage:
  python scripts/generate_answers.py --prompts data/prompts.oasst2.jsonl \
      --out data/sft.pilot.jsonl --limit 200 --batch 4 --k 3

Teacher must be an open-weight model whose output terms allow CC0 release
(PLAN.md). Never point this at Claude or GPT outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from transformers import AutoTokenizer

from ojas.filters import check

TEACHER = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STUDENT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEACHER_SYSTEM = (
    "Answer in two or three short, plain sentences, at most 40 words in total. "
    "No lists, no markdown, no code formatting, no greetings, no preamble, no follow-up offers. "
    "Lead with the answer itself. Be accurate and specific. If a request needs more space, "
    "give the single most useful core of it. If you are unsure of a fact, say so briefly."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4, help="prompts per batch")
    ap.add_argument("--k", type=int, default=3, help="sampled candidates per prompt")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=90)
    ap.add_argument("--resume", action="store_true", help="append, skipping ids already in --out")
    args = ap.parse_args()

    with open(args.prompts, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh][args.offset : args.offset + args.limit]
    mode = "w"
    if args.resume and Path(args.out).exists():
        with open(args.out, encoding="utf-8") as fh:
            done_ids = {json.loads(line)["id"] for line in fh if line.strip()}
        rows = [r for r in rows if r["id"] not in done_ids]
        mode = "a"
        print(f"resume: {len(done_ids)} already done, {len(rows)} to go", flush=True)
    if not rows:
        print("nothing to do", flush=True)
        return
    model, tok = load(args.teacher)
    student = AutoTokenizer.from_pretrained(STUDENT_TOKENIZER)
    sampler = make_sampler(temp=args.temp, top_p=0.9)

    def count(s: str) -> int:
        return len(student.encode(s, add_special_tokens=False))

    reasons: Counter[str] = Counter()
    passed = n_cand = 0
    t0 = time.time()
    with open(args.out, mode, encoding="utf-8") as fh:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            enc = []
            for r in chunk:
                ids = tok.apply_chat_template(
                    [{"role": "system", "content": TEACHER_SYSTEM},
                     {"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                )
                enc.extend([ids] * args.k)
            resp = batch_generate(model, tok, enc, max_tokens=args.max_tokens,
                                  sampler=sampler)
            for j, r in enumerate(chunk):
                cands = []
                for text in resp.texts[j * args.k : (j + 1) * args.k]:
                    answer = text.strip()
                    fails = check(answer, count)
                    reasons.update(fails or ["pass"])
                    cands.append({"text": answer, "tokens": count(answer), "reasons": fails})
                n_cand += len(cands)
                good = [c for c in cands if not c["reasons"]]
                best = max(good, key=lambda c: c["tokens"]) if good else None
                passed += best is not None
                fh.write(json.dumps({
                    **r,
                    "answer": best["text"] if best else None,
                    "passed": best is not None,
                    "rejected": [c for c in cands if c["reasons"]],
                    "teacher": args.teacher,
                }) + "\n")
            fh.flush()  # every batch lands on disk, so --resume loses at most one batch
            done = min(i + args.batch, len(rows))
            print(f"{done}/{len(rows)} pass={passed} {time.time() - t0:.0f}s", flush=True)

    dt = time.time() - t0
    print(json.dumps({
        "prompts": len(rows), "candidates": n_cand, "prompts_passed": passed,
        "prompt_pass_rate": round(passed / max(len(rows), 1), 3),
        "candidate_pass_rate": round(reasons["pass"] / max(n_cand, 1), 3),
        "reasons": dict(reasons), "seconds": round(dt, 1),
        "prompts_per_min": round(60 * len(rows) / dt, 1),
        "peak_mem_gb": round(mx.get_peak_memory() / 2**30, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
