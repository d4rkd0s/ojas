# SPDX-License-Identifier: CC0-1.0
"""Calibration and the abstain-threshold sweep (workstream C). Pure Python, no MLX.

Both are fitted on `val` only; `test` is never touched here.

- Temperature scaling: probabilities = softmax(scores / T). T is fitted per task by minimising
  the option NLL of the gold answer on the task's clear val items (ambiguous items have no gold
  option). A task with fewer than `min_n` clear val items falls back to one global T fitted on
  every clear val item, and to T = 1 when there is none.
- Threshold sweep: the engine answers when its top probability >= threshold (ojas.core.decide
  abstains when conf < threshold). For every candidate threshold we compute the metrics of
  ojas.eval.metrics.selective (workstream D's definitions, so eval and training agree), and pick
  the threshold whose accuracy on answered clear items reaches the target with the most
  coverage. The chosen value is moved to the midpoint of the gap below the last answered item, so
  val behaviour is unchanged and a small shift in scores does not flip it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ojas.eval.metrics import AMBIGUOUS, selective, top

T_MIN, T_MAX = 0.05, 20.0


# --- probabilities ------------------------------------------------------------------------------
def softmax_t(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    t = float(temperature)
    if t <= 0:
        raise ValueError(f"temperature must be > 0, got {t}")
    z = [s / t for s in scores]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    tot = sum(e)
    return [x / tot for x in e]


def nll(items: Sequence[dict], temperature: float) -> float:
    """Mean -log p(gold) over items {"scores", "options", "gold"} with a gold option."""
    total = 0.0
    for it in items:
        p = softmax_t(it["scores"], temperature)[it["options"].index(it["gold"])]
        total -= math.log(max(p, 1e-12))
    return total / len(items)


def fit_temperature(items: Sequence[dict], lo: float = T_MIN, hi: float = T_MAX) -> float:
    """T minimising mean NLL: log-spaced grid, then golden-section refinement. 1.0 if no items."""
    items = [it for it in items if it["gold"] in it["options"]]
    if not items:
        return 1.0
    grid = [math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / 200) for i in range(201)]
    vals = [nll(items, t) for t in grid]
    i = min(range(len(grid)), key=vals.__getitem__)
    a, b = math.log(grid[max(0, i - 1)]), math.log(grid[min(len(grid) - 1, i + 1)])
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        c, d = b - g * (b - a), a + g * (b - a)
        if nll(items, math.exp(c)) <= nll(items, math.exp(d)):
            b = d
        else:
            a = c
    best = math.exp((a + b) / 2)
    return best if nll(items, best) <= vals[i] else grid[i]


def fit_temperatures(items: Sequence[dict], min_n: int = 20) -> tuple[dict, dict]:
    """Per-task T. Returns ({task: T}, {task: {"T", "n", "source", "nll_before", "nll_after"}})."""
    clear = [it for it in items if it["gold"] in it["options"]]
    glob = fit_temperature(clear) if clear else 1.0
    temps, info = {}, {}
    for task in sorted({it["task"] for it in items}):
        tc = [it for it in clear if it["task"] == task]
        if task == "label":
            # Caller-supplied label sets vary per call; the engine applies no temperature to them,
            # so the "label" threshold must be tuned on untempered scores.
            t, src = 1.0, "fixed (caller labels)"
        elif len(tc) >= min_n:
            t, src = fit_temperature(tc), "task"
        elif clear:
            t, src = glob, "global"
        else:
            t, src = 1.0, "default"
        temps[task] = round(t, 4)
        info[task] = {
            "T": temps[task],
            "n_clear": len(tc),
            "source": src,
            "nll_before": round(nll(tc, 1.0), 4) if tc else None,
            "nll_after": round(nll(tc, temps[task]), 4) if tc else None,
        }
    return temps, info


# --- predictions --------------------------------------------------------------------------------
def to_preds(items: Sequence[dict], temperature: dict | float | None = None) -> list[dict]:
    """Scored items -> workstream D prediction dicts (probs after the task's temperature)."""
    out = []
    for it in items:
        t = temperature.get(it["task"], 1.0) if isinstance(temperature, dict) else temperature
        out.append(
            {
                "id": it.get("id"),
                "task": it["task"],
                "options": list(it["options"]),
                "gold": it["gold"],
                "ambiguous": it["gold"] == AMBIGUOUS,
                "probs": softmax_t(it["scores"], t or 1.0),
            }
        )
    return out


# --- threshold sweep ----------------------------------------------------------------------------
def strict_accuracy(preds: Sequence[dict], threshold: float) -> float | None:
    """Correct / everything answered, counting an answered ambiguous item as wrong."""
    ans = [p for p in preds if top(p)[1] >= threshold]
    if not ans:
        return None
    return sum(1 for p in ans if not p["ambiguous"] and top(p)[0] == p["gold"]) / len(ans)


def sweep(preds: Sequence[dict]) -> list[dict]:
    """Risk-coverage table: one row per distinct top probability (answer when conf >= t)."""
    if not preds:
        return []
    k = min(len(p["options"]) for p in preds)
    cands = sorted({top(p)[1] for p in preds} | {1.0 / k})  # exact: rounding could skip an item
    rows = []
    for t in cands:
        s = selective(preds, t)
        s["accuracy_answered_strict"] = strict_accuracy(preds, t)
        rows.append(s)
    return rows


MAX_THRESHOLD = 0.95  # a tuned threshold above this answers almost nothing on unseen inputs
MIN_COVERAGE = 0.5    # used for caller labels: answer at least half the clear val items


def pick_threshold(
    preds: Sequence[dict], target: float = 0.92, metric: str = "accuracy_answered",
    max_threshold: float = MAX_THRESHOLD, min_coverage: float = 0.0,
) -> dict:
    """Most-coverage threshold whose `metric` on val reaches `target`.

    Returns {"threshold", "met", "row", "table"}. When no threshold reaches the target, the one
    with the best metric (then most coverage) is returned with met=False.
    """
    table = sweep(preds)
    if not table:
        return {"threshold": None, "met": False, "row": None, "table": []}
    usable = [r for r in table if r["threshold"] <= max_threshold
              and (r["coverage"] or 0.0) >= min_coverage] or table
    ok = [r for r in usable if r[metric] is not None and r[metric] >= target and r["answered_clear"]]
    if ok:
        best = max(ok, key=lambda r: (r["coverage"] or 0.0, -r["threshold"]))
        met = True
    else:
        scored = [r for r in usable if r[metric] is not None]
        if not scored:
            best, met = table[-1], False
        else:
            best = max(scored, key=lambda r: (r[metric], r["coverage"] or 0.0, -r["threshold"]))
            met = False
    # Midpoint of the gap below the chosen threshold: same decisions on val, more margin.
    k = min(len(p["options"]) for p in preds)
    below = [r["threshold"] for r in table if r["threshold"] < best["threshold"]]
    lower = max(below) if below else 1.0 / k
    thr = (best["threshold"] + lower) / 2 if lower < best["threshold"] else best["threshold"]
    thr = min(thr, max_threshold)
    return {"threshold": thr, "met": met, "row": best, "table": table}
