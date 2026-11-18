# SPDX-License-Identifier: CC0-1.0
"""Check a scorer's cached option scores against a full, uncached forward of prefix+option.

  python scripts/input_size/selfcheck.py --backend mlx --model <dir> [--dtype float16]
Prints the max absolute difference in log-prob; a few 1e-2 is expected in fp16.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import probe
from scorers import load_scorer

from ojas.prompt import GATE_OPTIONS, build_prompt, continuation


def full_mlx(sc, prefix, cont):
    import mlx.core as mx
    a, b = sc._encode(prefix), sc._encode(cont)
    assert sc._encode(prefix + cont) == a + b, "tokenization is not prefix-stable"
    out = sc.model(mx.array(a + b)[None])[0].astype(mx.float32)
    lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
    return sum(lp[len(a) - 1 + i, t].item() for i, t in enumerate(b))


def full_llama(sc, prefix, cont):
    from scorers import _log_softmax_np
    a, b = sc._encode(prefix), sc._encode(cont)
    assert sc._encode(prefix + cont) == a + b, "tokenization is not prefix-stable"
    llm, s = sc.llm, 0.0
    llm.reset()
    llm.eval(a)
    for i, t in enumerate(b):
        s += float(_log_softmax_np(sc._last_logits())[t])
        llm.eval([t])
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n", type=int, default=4, help="probe items")
    p.add_argument("--target", type=int, default=300, help="prompt tokens per item")
    p.add_argument("--n-ctx", type=int, default=8320)
    a = p.parse_args()
    sc = load_scorer(a.backend, a.model, dtype=a.dtype, threads=a.threads, n_ctx=a.n_ctx)
    full = full_mlx if a.backend == "mlx" else full_llama
    worst = 0.0
    for it in probe.probe_items(a.n, a.target, sc.count_tokens):
        prefix = build_prompt(it["text"])
        conts = [continuation(o) for o in GATE_OPTIONS]
        cached = sc.continuation_logprobs(prefix, conts)
        ref = [full(sc, prefix, c) for c in conts]
        worst = max(worst, *(abs(x - y) for x, y in zip(cached, ref)))
        print(it["id"], [round(x, 4) for x in cached], [round(y, 4) for y in ref])
    print(f"max_abs_diff {worst:.5f}")
    return 0 if worst < (1e-3 if a.dtype == "float32" else 0.25) else 1


if __name__ == "__main__":
    raise SystemExit(main())
