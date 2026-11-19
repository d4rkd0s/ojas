# SPDX-License-Identifier: CC0-1.0
"""Decode throughput probe for a writer model on the shared T4 (workstream B tuning aid).

    python bench.py --model ~/ojas-data/models/qwen3-4b-2507 --n 64 --tokens 384
"""

from __future__ import annotations

import argparse
import time

from common import gpu_budget, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=384)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    util, kv = gpu_budget(args.model, 0, 0)
    llm = LLM(model=args.model, dtype="half", gpu_memory_utilization=util, kv_cache_memory_bytes=int(kv * 2**30),
              max_model_len=4096, max_num_seqs=args.max_seqs, max_num_batched_tokens=4096,
              enforce_eager=args.eager, seed=0)
    prompts = [[{"role": "user", "content": f"Write a long, detailed Python module number {i} for parsing logs."}]
               for i in range(args.n)]
    for name, sp in [("greedy", SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)),
                     ("temp0.8", SamplingParams(temperature=0.8, max_tokens=args.tokens, ignore_eos=True)),
                     ("temp0.8+top_p", SamplingParams(temperature=0.8, top_p=0.95, max_tokens=args.tokens,
                                                      ignore_eos=True))]:
        t0 = time.time()
        outs = llm.chat(prompts, sp, use_tqdm=False)
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        dt = time.time() - t0
        log(f"{name}: {n} tok in {dt:.1f}s = {n / dt:.0f} tok/s (batch {args.n})")


if __name__ == "__main__":
    main()
