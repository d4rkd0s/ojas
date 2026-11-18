# SPDX-License-Identifier: CC0-1.0
"""Format-compliance eval on held-out prompts, guard OFF (PLAN.md phase 3).

Usage:
  python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-135M-Instruct --system \
      --prompts data/sft/test_prompts.jsonl --out data/eval/base135.jsonl
  python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
      --adapter models/ojas-nano --prompts data/sft/test_prompts.jsonl --out data/eval/nano.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlx_lm import batch_generate, load
from transformers import AutoTokenizer

from ojas import SYSTEM_PROMPT
from ojas.filters import check

STUDENT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--system", action="store_true", help="prepend the Ojas system prompt")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=120)
    args = ap.parse_args()

    with open(args.prompts, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    model, tok = load(args.model, adapter_path=args.adapter)
    counter = AutoTokenizer.from_pretrained(STUDENT_TOKENIZER)

    def count(s: str) -> int:
        return len(counter.encode(s, add_special_tokens=False))

    reasons: Counter[str] = Counter()
    ok = toks = 0
    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            enc = []
            for r in chunk:
                msgs = [{"role": "user", "content": r["prompt"]}]
                if args.system:
                    msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
                enc.append(tok.apply_chat_template(msgs, add_generation_prompt=True))
            resp = batch_generate(model, tok, enc, max_tokens=args.max_tokens)
            for r, text in zip(chunk, resp.texts):
                ans = text.strip()
                fails = check(ans, count)
                reasons.update(fails or ["pass"])
                ok += not fails
                toks += count(ans)
                fh.write(json.dumps({**r, "answer": ans, "reasons": fails}) + "\n")
    dt = time.time() - t0
    print(json.dumps({
        "model": args.model, "adapter": args.adapter, "system_prompt": args.system,
        "n": len(rows), "compliant": ok, "compliance": round(ok / len(rows), 3),
        "mean_answer_tokens": round(toks / len(rows), 1),
        "reasons": dict(reasons), "seconds": round(dt, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
