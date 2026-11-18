# SPDX-License-Identifier: CC0-1.0
"""Dump option scores for a fixed probe set with one backend, to compare MLX and llama.cpp.

    python scripts/export/score_dump.py --backend mlx --model DIR > mlx.json
    python scripts/export/score_dump.py --backend llamacpp --model FILE.gguf > q8.json
    python scripts/export/score_dump.py --compare mlx.json q8.json

Each backend runs in its own venv, so scores go through JSON. The probe set covers the gate,
both packs and multi-word caller labels, at short and long (~1k token) inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

from ojas.core import softmax
from ojas.prompt import GATE_OPTIONS, build_prompt, continuation

DIFF = "\n".join(
    f"@@ -{i},3 +{i},4 @@\n-    value_{i} = compute(a, b)\n+    value_{i} = compute(a, b, strict=True)"
    f"\n+    log.debug('value_{i}=%s', value_{i})" for i in range(1, 16)
)
CT = ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"]
PROBES = [
    ("gate", "Is 7 a prime number?", list(GATE_OPTIONS), None),
    ("gate", "Does this diff change a public API?\n\n-def load(path):\n+def load(path, *, strict=False):",
     list(GATE_OPTIONS), None),
    ("gate", "Is this log line an error?\n\n2026-11-18 10:02:11 ERROR db: connection refused (retry 3/5)",
     list(GATE_OPTIONS), None),
    ("gate-long", "Does this diff only add logging?\n\n" + DIFF, list(GATE_OPTIONS), None),
    ("change-type", "fix: handle None in parse(); add regression test", CT, "change-type"),
    ("change-type-long", "refactor: thread strict flag through compute\n\n" + DIFF, CT, "change-type"),
    ("risk-level", "Bump lodash from 4.17.20 to 4.17.21", ["low", "medium", "high"], "risk-level"),
    ("labels", "The app crashes with a 500 when I click save on the settings page.",
     ["bug", "feature request", "question", "needs more info"], None),
    ("labels", "Could you add dark mode to the dashboard?",
     ["bug report", "feature request", "documentation fix"], None),
]


def dump(backend: str, model: str) -> dict:
    if backend == "mlx":
        from ojas.backends.mlx_backend import load
    else:
        from ojas.backends.llamacpp_backend import load
    t0 = time.perf_counter()
    be = load(model)
    load_s = time.perf_counter() - t0
    rows = []
    for kind, text, opts, pack in PROBES:
        prefix = build_prompt(text, opts, pack)
        conts = [continuation(o) for o in opts]
        be.continuation_logprobs(prefix, conts)  # warm
        t = time.perf_counter()
        s = be.continuation_logprobs(prefix, conts)
        ms = (time.perf_counter() - t) * 1000
        rows.append({"kind": kind, "options": opts, "scores": s, "probs": softmax(s), "ms": ms,
                     "prompt_tokens": be.count_tokens(prefix)})
    return {"backend": backend, "model": model, "load_s": load_s, "rows": rows}


def compare(a: dict, b: dict) -> int:
    worst_lp = worst_p = 0.0
    flips = 0
    print(f"A={a['backend']}:{a['model'].split('/')[-1]}  B={b['backend']}:{b['model'].split('/')[-1]}")
    print(f"{'probe':18} {'tok':>5} {'max|dlogp|':>10} {'max|dp|':>8} {'top A':>16} {'top B':>16} {'msA':>7} {'msB':>7}")
    for ra, rb in zip(a["rows"], b["rows"]):
        dl = max(abs(x - y) for x, y in zip(ra["scores"], rb["scores"]))
        dp = max(abs(x - y) for x, y in zip(ra["probs"], rb["probs"]))
        ta = ra["options"][max(range(len(ra["probs"])), key=ra["probs"].__getitem__)]
        tb = rb["options"][max(range(len(rb["probs"])), key=rb["probs"].__getitem__)]
        flips += ta != tb
        worst_lp, worst_p = max(worst_lp, dl), max(worst_p, dp)
        print(f"{ra['kind']:18} {ra['prompt_tokens']:>5} {dl:>10.4f} {dp:>8.4f} "
              f"{ta + ' %.3f' % max(ra['probs']):>16} {tb + ' %.3f' % max(rb['probs']):>16} "
              f"{ra['ms']:>7.1f} {rb['ms']:>7.1f}")
    print(f"worst |d logprob| {worst_lp:.4f}  worst |d prob| {worst_p:.4f}  top-option flips {flips}")
    return 0 if math.isfinite(worst_lp) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("mlx", "llamacpp"))
    ap.add_argument("--model")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*(json.load(open(p)) for p in a.compare))
    json.dump(dump(a.backend, a.model), sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
