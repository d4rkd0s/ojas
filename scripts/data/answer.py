# SPDX-License-Identifier: CC0-1.0
"""Answering pass: an open teacher answers every candidate independently (workstream B).

    python answer.py --model ~/ojas-data/models/qwen3-8b-awq --name Qwen/Qwen3-8B-AWQ --tag qwen3

The teacher never sees the writer's intended answer. It is constrained to the options: we read the
log-probabilities of its first answer token and renormalise over the allowed option tokens
(yes/no for the gate, letters A.. for the label packs). Output: answers/<tag>.jsonl with the full
option distribution per item. Resumable by item id.
"""

from __future__ import annotations

import argparse
import math
import time

from common import DATA, gpu_budget, append_jsonl, done_ids, log, read_jsonl
from grid import descriptions_for

LETTERS = "ABCDEFGHIJ"

SYSTEM = "You are a meticulous senior software engineer. Answer exactly as instructed, with no explanation."


def teacher_prompt(it: dict) -> tuple[str, list[str]]:
    """Return the user message and the answer token for each option, in option order."""
    if it["task"] == "gate":
        msg = (f"{it['context']}\n\nQuestion about the material above: {it['question']}\n"
               "Answer with one word: yes or no.")
        return msg, ["yes", "no"]
    desc = descriptions_for(it["task"])
    opts = it["options"]
    lines = "\n".join(f"{LETTERS[i]}) {o}: {desc[o]}" for i, o in enumerate(opts))
    if it["task"] == "change-type":
        head = "Classify the primary type of this commit."
    else:
        head = "Classify the deployment risk of this proposed change."
    msg = f"{it['context']}\n\n{head}\n{lines}\nAnswer with the letter only."
    return msg, [LETTERS[i] for i in range(len(opts))]


def option_probs(logprobs: dict, keys: list[str]) -> list[float]:
    """Sum probability mass of tokens that spell each key (case-insensitive, stripped)."""
    mass = [0.0] * len(keys)
    low = [k.lower() for k in keys]
    for lp in logprobs.values():
        tok = (lp.decoded_token or "").strip().lower()
        if tok in low:
            mass[low.index(tok)] += math.exp(lp.logprob)
    total = sum(mass)
    if total <= 0:
        return [1.0 / len(keys)] * len(keys)
    return [m / total for m in mass]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="Hugging Face id recorded in the dataset")
    ap.add_argument("--tag", required=True, help="short file name for answers/<tag>.jsonl")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--gpu-util", type=float, default=0.0, help="0 = fit to free memory")
    ap.add_argument("--kv-gb", type=float, default=0.0, help="fixed KV cache size; the GPU is shared")
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=False (Qwen3)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out = DATA / "answers" / f"{args.tag}.jsonl"
    done = done_ids(out, "id")
    items = [it for it in read_jsonl(DATA / "candidates.jsonl") if it["id"] not in done]
    # Group by context so prefix caching reuses the artifact across its questions.
    items.sort(key=lambda it: it["group"])
    log(f"{args.tag}: {len(items)} items to answer ({len(done)} done)")
    if not items:
        return
    util, kv_gb = gpu_budget(args.model, args.gpu_util, args.kv_gb)
    kw = dict(model=args.model, dtype="half", gpu_memory_utilization=util, kv_cache_memory_bytes=int(kv_gb * 2**30),
              max_num_batched_tokens=8192, max_num_seqs=args.max_seqs, max_model_len=4096,
              enable_prefix_caching=True, seed=0, enforce_eager=True)  # prefill-only: no CUDA graphs needed
    if args.quantization:
        kw["quantization"] = args.quantization
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    chat_kw = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    for c in range(0, len(items), args.chunk):
        chunk = items[c:c + args.chunk]
        t0 = time.time()
        convs, keys, keep = [], [], []
        for it in chunk:
            msg, k = teacher_prompt(it)
            conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]
            if len(tok.encode(msg)) > 3800:
                continue
            convs.append(conv)
            keys.append(k)
            keep.append(it)
        outs = llm.chat(convs, params, use_tqdm=False, **chat_kw)
        rows = []
        for it, k, o in zip(keep, keys, outs):
            lps = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            p = option_probs(lps, k)
            covered = sum(math.exp(lp.logprob) for lp in lps.values()
                          if (lp.decoded_token or "").strip().lower() in [x.lower() for x in k])
            top = max(range(len(p)), key=p.__getitem__)
            rows.append({"id": it["id"], "teacher": args.name, "probs": dict(zip(it["options"], p)),
                         "answer": it["options"][top], "mass": round(covered, 4)})
        append_jsonl(out, rows)
        log(f"{args.tag} chunk {c // args.chunk}: {len(rows)} answered in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
