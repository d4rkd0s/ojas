# SPDX-License-Identifier: CC0-1.0
"""JEV-inspired choice mode vs. normal generation, on fixed-label tasks.

Choice mode: one forward pass over the prompt, then read the next-token logits
for the first token of each allowed option and softmax over just those. No
generation loop, no parsing, and it can never answer outside the allowed set.

Generate mode: the usual way, greedy generation then string matching; anything
that doesn't match an option counts as invalid.

Eval sets are downloaded for local measurement only and never redistributed.

Usage: python scripts/choice_bench.py --model HuggingFaceTB/SmolLM2-360M-Instruct --n 300
"""

from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx
from datasets import load_dataset
from mlx_lm import batch_generate, load

TASKS = {
    "sst2": {
        "dataset": ("stanfordnlp/sst2", "validation"),
        "text": "sentence",
        "labels": ["negative", "positive"],
        "question": "Is the sentiment of this review positive or negative?",
    },
    "agnews": {
        "dataset": ("fancyzhx/ag_news", "test"),
        "text": "text",
        "labels": ["World", "Sports", "Business", "Science"],
        "question": "Which topic is this news article about: World, Sports, Business, or Science?",
    },
}


def prompt_ids(tok, question: str, text: str, labels: list[str]) -> list[int]:
    msgs = [{"role": "user", "content": (
        f"{question}\n\n{text}\n\nAnswer with exactly one word from: {', '.join(labels)}.")}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True)


def first_token_ids(tok, labels: list[str]) -> list[int]:
    ids = [tok.encode(lab, add_special_tokens=False)[0] for lab in labels]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"labels share a first token: {labels}")
    return ids


def choice_mode(model, tok, prompts, labels, batch):
    opt = mx.array(first_token_ids(tok, labels))
    preds, probs = [], []
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for i in range(0, len(prompts), batch):
        chunk = prompts[i : i + batch]
        width = max(len(p) for p in chunk)
        # Left-pad so every row's last position is its real last prompt token.
        arr = mx.array([[pad] * (width - len(p)) + p for p in chunk])
        mask = mx.array([[0] * (width - len(p)) + [1] * len(p) for p in chunk])
        logits = model(arr) if not _accepts_mask(model) else model(arr, mask=mask)
        last = logits[:, -1, :]
        sel = mx.softmax(last[:, opt].astype(mx.float32), axis=-1)
        mx.eval(sel)
        for row in sel.tolist():
            k = max(range(len(row)), key=row.__getitem__)
            preds.append(labels[k])
            probs.append(row[k])
    return preds, probs


def _accepts_mask(model) -> bool:
    return False  # left-padding with causal attention; padded positions precede real ones


def generate_mode(model, tok, prompts, labels, batch):
    preds = []
    for i in range(0, len(prompts), batch):
        resp = batch_generate(model, tok, prompts[i : i + batch], max_tokens=6)
        for text in resp.texts:
            word = text.strip().split()[0].strip(".,!:;\"'").lower() if text.strip() else ""
            match = [lab for lab in labels if lab.lower() == word]
            preds.append(match[0] if match else None)
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--tasks", default="sst2,agnews")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    model, tok = load(args.model)
    report = {"model": args.model}
    for name in args.tasks.split(","):
        t = TASKS[name]
        repo, split = t["dataset"]
        ds = load_dataset(repo, split=split).shuffle(seed=7).select(range(args.n))
        gold = [t["labels"][y] for y in ds["label"]]
        prompts = [prompt_ids(tok, t["question"], x, t["labels"]) for x in ds[t["text"]]]

        t0 = time.time()
        cp, conf = choice_mode(model, tok, prompts, t["labels"], args.batch)
        tc = time.time() - t0
        t0 = time.time()
        gp = generate_mode(model, tok, prompts, t["labels"], args.batch)
        tg = time.time() - t0

        def acc(p):
            return round(sum(a == b for a, b in zip(p, gold)) / len(gold), 3)

        report[name] = {
            "n": args.n, "labels": t["labels"],
            "choice": {"accuracy": acc(cp), "invalid": 0,
                       "ms_per_item": round(1000 * tc / args.n, 1),
                       "mean_confidence": round(sum(conf) / len(conf), 3)},
            "generate": {"accuracy": acc(gp), "invalid": sum(p is None for p in gp),
                         "ms_per_item": round(1000 * tg / args.n, 1)},
            "speedup": round(tg / tc, 1),
        }
        print(json.dumps({name: report[name]}), flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
