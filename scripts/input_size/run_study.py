# SPDX-License-Identifier: CC0-1.0
"""Input-size study runner (workstream A): latency and accuracy versus input length.

Examples
  # GPU / Mac (MLX): accuracy on the CC0 probe at every length
  python scripts/input_size/run_study.py accuracy --backend mlx --model <hf-dir> \
      --dtype float16 --n 150 --out scripts/input_size/results/acc-gpu-nano.json
  # CPU (llama.cpp GGUF): latency with 2 threads
  python scripts/input_size/run_study.py latency --backend llamacpp \
      --model gguf/smollm2-135M-instruct-Q8_0.gguf --threads 2 --out results/lat-cpu.json
  # Pass 2: rerun accuracy with the trained gate on real gate items padded with distractors
  python scripts/input_size/run_study.py accuracy --backend mlx --model models/ojas-gate-nano \
      --items data/v1/test.jsonl --n 300 --threshold 0.7 --out ...

Lengths are whole served-prompt token counts (system + question + context + assistant header,
`ojas.prompt.build_prompt`). "8k" means 8184 so the prompt plus the option tokens stays inside
SmolLM2's 8192-position window.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import probe
from scorers import load_scorer

from ojas.core import AMBIGUOUS, decide
from ojas.prompt import GATE_OPTIONS, build_prompt, continuation

DEFAULT_LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8184]


def host_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "cpus": os.cpu_count(),
            "loadavg_at_start": [round(x, 2) for x in os.getloadavg()]}
    try:
        flags = set()
        with open("/proc/cpuinfo") as f:
            lines = f.readlines()
        for ln in lines:
            if ln.startswith("model name") and "cpu" not in info:
                info["cpu"] = ln.split(":", 1)[1].strip()
            if ln.startswith("flags"):
                flags = set(ln.split(":", 1)[1].split())
        info["cpu_flags"] = sorted(flags & {"sse4_2", "avx", "avx2", "fma", "f16c", "avx512f"})
    except OSError:
        try:
            import subprocess
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                         capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            info["cpu"] = "unknown"
    return info


def backend_info(scorer, args) -> dict:
    d = {"scorer": scorer.name, "backend": args.backend, "model": str(args.model)}
    if args.backend == "llamacpp":
        import llama_cpp
        d["llama_cpp_python"] = llama_cpp.__version__
        d["system_info"] = llama_cpp.llama_print_system_info().decode()
        d["threads"] = args.threads
    else:
        import mlx.core as mx
        import mlx_lm
        d["mlx"] = mx.__version__
        d["mlx_lm"] = mlx_lm.__version__
        d["device"] = str(mx.default_device())
        d["dtype"] = args.dtype or "native"
        try:
            d["gpu"] = mx.device_info().get("device_name")
        except (AttributeError, RuntimeError):
            d["gpu"] = None
    return d


def peak_mem_mb(args) -> float:
    if args.backend == "mlx":
        import mlx.core as mx
        try:
            return mx.get_peak_memory() / 2**20
        except AttributeError:
            return mx.metal.get_peak_memory() / 2**20
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def score_item(scorer, text: str, options, threshold=None):
    prefix = build_prompt(text, options)
    scores = scorer.continuation_logprobs(prefix, [continuation(o) for o in options])
    return decide(list(options), scores, threshold), dict(scorer.last)


def score_item_retry(scorer, it: dict, threshold):
    """Score once; on a RuntimeError (GPU OOM while another job holds memory) free the
    allocator cache, wait, and retry once."""
    opts = it.get("options") or GATE_OPTIONS
    try:
        return score_item(scorer, it["text"], opts, threshold)
    except RuntimeError:
        mx = getattr(scorer, "mx", None)
        if mx is not None:
            mx.clear_cache()
        time.sleep(5)
        return score_item(scorer, it["text"], opts, threshold)


def make_items(scorer, args, length: int) -> list[dict]:
    if args.items:
        rows = probe.read_jsonl(args.items)
        rows = [r for r in rows if r.get("task", "gate") == "gate"][: args.n]
        return probe.pad_gate_items(rows, length, scorer.count_tokens, seed=args.seed)
    if args.probe == "lookup":
        return probe.lookup_items(args.n, length, scorer.count_tokens, seed=args.seed)
    return probe.probe_items(args.n, length, scorer.count_tokens, seed=args.seed)


def run_latency(scorer, args) -> list[dict]:
    out = []
    for length in args.lengths:
        item = probe.probe_items(1, length, scorer.count_tokens, seed=args.seed)[0]
        runs = []
        try:
            score_item(scorer, item["text"], GATE_OPTIONS)  # warm-up (allocations, kernels)
            for _ in range(args.reps):
                _, t = score_item(scorer, item["text"], GATE_OPTIONS)
                runs.append(t)
                if t["total_ms"] > args.max_seconds * 1e3 * 3:
                    break  # far over budget: one sample is enough
        except RuntimeError as e:  # e.g. GPU out of memory: record it, stop climbing
            row = {"length": length, "error": str(e)[:200]}
            out.append(row)
            print(json.dumps(row), flush=True)
            break
        tot = [r["total_ms"] for r in runs]
        row = {"length": length, "prompt_tokens": runs[0]["prompt_tokens"], "reps": len(runs),
               "median_ms": statistics.median(tot), "min_ms": min(tot), "max_ms": max(tot),
               "prefill_ms": statistics.median(r["prefill_ms"] for r in runs),
               "options_ms": statistics.median(r["options_ms"] for r in runs),
               "tokenize_ms": statistics.median(r["tokenize_ms"] for r in runs),
               "peak_mem_mb": round(peak_mem_mb(args), 1)}
        row["tok_per_s"] = row["prompt_tokens"] / (row["prefill_ms"] / 1e3)
        out.append(row)
        print(json.dumps(row), flush=True)
        if row["median_ms"] > args.max_seconds * 1e3:
            print(f"stop: {length} tokens took {row['median_ms']:.0f} ms > {args.max_seconds}s",
                  flush=True)
            break
    return out


def summarize(rows: list[dict], threshold) -> dict:
    n = len(rows)
    gold = [r for r in rows if r["answer"] != AMBIGUOUS]
    s = {"n": n}
    if gold:
        s["accuracy"] = sum(r["pred"] == r["answer"] for r in gold) / len(gold)
        s["yes_rate"] = (sum(r["pred"] == "yes" for r in gold) / len(gold)
                         if "yes" in gold[0]["probs"] else None)
        s["mean_p_correct"] = sum(r["probs"][r["answer"]] for r in gold) / len(gold)
        s["brier"] = sum((1 - r["probs"][r["answer"]]) ** 2 for r in gold) / len(gold)
        # bias-free signal: does p(yes) rank yes-items above no-items? (AUC, 0.5 = chance)
        ys = [r["probs"].get("yes", 0) for r in gold if r["answer"] == "yes"]
        ns = [r["probs"].get("yes", 0) for r in gold if r["answer"] == "no"]
        if ys and ns and s["yes_rate"] is not None:
            s["auc_yes"] = sum((a > b) + 0.5 * (a == b) for a in ys for b in ns) / (len(ys) * len(ns))
    if threshold is not None:
        dec = [r for r in rows if r["dec_answer"] != AMBIGUOUS]
        s["abstain_rate"] = 1 - len(dec) / n if n else 0
        g = [r for r in dec if r["answer"] != AMBIGUOUS]
        s["accuracy_when_answering"] = (sum(r["dec_answer"] == r["answer"] for r in g) / len(g)
                                        if g else None)
    return s


def run_accuracy(scorer, args, save=lambda out: None) -> list[dict]:
    out = []
    for length in args.lengths:
        t0 = time.perf_counter()
        items = make_items(scorer, args, length)
        rows, errors = [], []
        for it in items:
            try:
                dec, t = score_item_retry(scorer, it, args.threshold)
            except RuntimeError as e:  # e.g. GPU out of memory twice (the T4 is shared)
                errors.append(str(e)[:200])
                if len(errors) >= 10:
                    break
                continue
            p = dec.probs
            pred = max(p, key=p.get)
            rows.append({"id": it["id"], "kind": it.get("kind"), "depth": it.get("depth"),
                         "answer": it["answer"], "pred": pred, "dec_answer": dec.answer,
                         "probs": {k: round(v, 5) for k, v in p.items()},
                         "prompt_tokens": t["prompt_tokens"], "ms": round(t["total_ms"], 1)})
        if not rows:
            out.append({"length": length, "error": errors[0] if errors else "no items"})
            print(json.dumps(out[-1]), flush=True)
            save(out)
            continue
        res = {"length": length, "overall": summarize(rows, args.threshold), "errors": errors,
               "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rows),
               "median_ms": statistics.median(r["ms"] for r in rows),
               "by_depth": {str(d): summarize([r for r in rows if r["depth"] == d], args.threshold)
                            for d in sorted({r["depth"] for r in rows})},
               "by_kind": {k: summarize([r for r in rows if r["kind"] == k], args.threshold)
                           for k in sorted({str(r["kind"]) for r in rows})},
               "seconds": round(time.perf_counter() - t0, 1)}
        if args.keep_items:
            res["items"] = rows
        out.append(res)
        print(json.dumps({k: res[k] for k in ("length", "overall", "median_ms", "seconds")}),
              flush=True)
        save(out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=["latency", "accuracy"])
    p.add_argument("--backend", choices=["mlx", "llamacpp"], required=True)
    p.add_argument("--model", required=True, help="HF/MLX model dir or repo id (mlx), .gguf (llamacpp)")
    p.add_argument("--dtype", default=None, help="mlx: cast weights, e.g. float16 on a T4")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--flash-attn", action="store_true", help="llamacpp: enable flash attention")
    p.add_argument("--prefill-step", type=int, default=None, help="mlx: prefill chunk (default 2048)")
    p.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")],
                   default=DEFAULT_LENGTHS)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-seconds", type=float, default=20.0,
                   help="latency: stop climbing once median latency passes this")
    p.add_argument("--n", type=int, default=150, help="accuracy: items per length")
    p.add_argument("--items", default=None, help="accuracy: contract-schema gate JSONL to pad")
    p.add_argument("--probe", choices=["yesno", "lookup"], default="yesno",
                   help="accuracy: yes/no gate probe, or 4-way key lookup (retrieval)")
    p.add_argument("--threshold", type=float, default=None, help="abstain threshold to report")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-items", action="store_true", help="store per-item rows in the JSON")
    p.add_argument("--label", default="", help="free-text tier label stored in the output")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    scorer = load_scorer(args.backend, args.model, dtype=args.dtype, threads=args.threads,
                         prefill_step=args.prefill_step, flash_attn=args.flash_attn)
    load_s = time.perf_counter() - t0
    host = host_info()
    doc = {"study": "ojas input-size v1", "mode": args.mode, "label": args.label,
           "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "host": host, "backend": backend_info(scorer, args),
           "load_seconds": round(load_s, 2), "args": {k: v for k, v in vars(args).items()},
           "complete": False, "results": []}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def save(results):
        doc["results"] = results
        Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")

    if args.mode == "latency":
        results = run_latency(scorer, args)
    else:
        results = run_accuracy(scorer, args, save)
    host["loadavg_at_end"] = [round(x, 2) for x in os.getloadavg()]
    doc["complete"] = True
    save(results)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
