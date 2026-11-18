# SPDX-License-Identifier: CC0-1.0
"""Eval metrics for Ojas decisions (workstream D). Pure Python, no numpy, no model imports.

A prediction is a dict (one per gold item and model):

    {"id", "task", "options": [...], "gold": "<option>" | "Ambiguous Input", "ambiguous": bool,
     "probs": [p per option, sums to 1], "ms": float | None, "tokens": int | None}

Definitions (all hand-checkable; tests/test_d_metrics.py):
- *clear* items have a gold option; *ambiguous* items were designed to have none (gold is
  "Ambiguous Input"), so the right behaviour there is to abstain.
- At threshold t the model answers when its top probability >= t, else abstains
  (same rule as `ojas.core.decide`, which abstains when conf < t).
- accuracy_answered: correct / answered, over clear items.
- coverage: answered / clear items. abstain_rate: abstained / all items (clear + ambiguous).
- ambiguous_abstain_recall: abstained ambiguous / ambiguous items.
- abstain_precision: abstained ambiguous / all abstentions (how often an abstention was "earned"
  by a designed-ambiguous item rather than spent on a clear one).
- ECE (10 equal-width bins on top-probability confidence), Brier (multiclass, summed over options)
  and the reliability table are threshold-free and use clear items only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

AMBIGUOUS = "Ambiguous Input"
DEFAULT_BINS = 10
RISK_GRID = (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)
LENGTH_EDGES = (128, 256, 512, 1024, 2048, 4096, 8192)


# --- per-item helpers ---------------------------------------------------------------------------
def top(pred: dict) -> tuple[str, float]:
    """(top option, its probability). Ties go to the first option, like max() in core.decide."""
    probs = pred["probs"]
    i = max(range(len(probs)), key=probs.__getitem__)
    return pred["options"][i], float(probs[i])


def is_clear(pred: dict) -> bool:
    return not pred.get("ambiguous") and pred["gold"] in pred["options"]


def answered(pred: dict, threshold: float) -> bool:
    return top(pred)[1] >= threshold


def correct(pred: dict) -> bool:
    return is_clear(pred) and top(pred)[0] == pred["gold"]


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


# --- selective prediction -----------------------------------------------------------------------
def selective(preds: Sequence[dict], threshold: float) -> dict:
    """Accuracy when answering, coverage, abstain rates at one threshold."""
    clear = [p for p in preds if is_clear(p)]
    amb = [p for p in preds if not is_clear(p)]
    ans_clear = [p for p in clear if answered(p, threshold)]
    n_correct = sum(1 for p in ans_clear if correct(p))
    abst_clear = len(clear) - len(ans_clear)
    abst_amb = sum(1 for p in amb if not answered(p, threshold))
    abst = abst_clear + abst_amb
    return {
        "threshold": threshold,
        "n": len(preds),
        "n_clear": len(clear),
        "n_ambiguous": len(amb),
        "answered_clear": len(ans_clear),
        "accuracy_answered": _div(n_correct, len(ans_clear)),
        "coverage": _div(len(ans_clear), len(clear)),
        "abstain_rate": _div(abst, len(preds)),
        "abstain_rate_clear": _div(abst_clear, len(clear)),
        "ambiguous_abstain_recall": _div(abst_amb, len(amb)),
        "abstain_precision": _div(abst_amb, abst),
        "ambiguous_answered": len(amb) - abst_amb,
    }


def raw_accuracy(preds: Sequence[dict]) -> float | None:
    """Accuracy with no abstention (threshold 0) on clear items."""
    clear = [p for p in preds if is_clear(p)]
    return _div(sum(1 for p in clear if correct(p)), len(clear))


def risk_coverage(preds: Sequence[dict], grid: Iterable[float] = RISK_GRID) -> list[dict]:
    """One row per threshold: coverage, accuracy when answering, ambiguous abstain recall."""
    rows = []
    for t in grid:
        s = selective(preds, t)
        rows.append(
            {
                "threshold": t,
                "coverage": s["coverage"],
                "accuracy_answered": s["accuracy_answered"],
                "ambiguous_abstain_recall": s["ambiguous_abstain_recall"],
                "abstain_rate": s["abstain_rate"],
            }
        )
    return rows


def aurc(preds: Sequence[dict]) -> float | None:
    """Area under the risk-coverage curve (clear items, lower is better).

    Sort by confidence descending; risk at k answered = errors in the top k / k; AURC is the
    mean of that risk over k = 1..n. A perfect ranker with e errors scores close to the minimum.
    """
    clear = sorted((p for p in preds if is_clear(p)), key=lambda p: -top(p)[1])
    if not clear:
        return None
    errors, total = 0, 0.0
    for k, p in enumerate(clear, 1):
        errors += 0 if correct(p) else 1
        total += errors / k
    return total / len(clear)


# --- calibration --------------------------------------------------------------------------------
def _bin_index(conf: float, n_bins: int) -> int:
    return min(int(conf * n_bins), n_bins - 1)  # conf == 1.0 goes in the last bin


def reliability(preds: Sequence[dict], n_bins: int = DEFAULT_BINS) -> list[dict]:
    """Equal-width bins over top-probability confidence (clear items)."""
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": 0, "conf": 0.0, "acc": 0.0}
            for i in range(n_bins)]
    for p in preds:
        if not is_clear(p):
            continue
        conf = top(p)[1]
        b = bins[_bin_index(conf, n_bins)]
        b["n"] += 1
        b["conf"] += conf
        b["acc"] += 1.0 if correct(p) else 0.0
    for b in bins:
        if b["n"]:
            b["conf"] /= b["n"]
            b["acc"] /= b["n"]
        else:
            b["conf"] = b["acc"] = None
    return bins


def ece(preds: Sequence[dict], n_bins: int = DEFAULT_BINS) -> float | None:
    """Expected calibration error: sum over bins of (n_bin / N) * |acc_bin - conf_bin|."""
    bins = reliability(preds, n_bins)
    n = sum(b["n"] for b in bins)
    if not n:
        return None
    return sum(b["n"] / n * abs(b["acc"] - b["conf"]) for b in bins if b["n"])


def brier(preds: Sequence[dict]) -> float | None:
    """Multiclass Brier score: mean over clear items of sum_k (p_k - 1[k == gold])^2. 0 is best."""
    clear = [p for p in preds if is_clear(p)]
    if not clear:
        return None
    total = 0.0
    for p in clear:
        total += sum((q - (1.0 if o == p["gold"] else 0.0)) ** 2
                     for o, q in zip(p["options"], p["probs"]))
    return total / len(clear)


def high_conf_check(preds: Sequence[dict], lo: float = 0.85, hi: float = 0.95) -> dict:
    """MISSION's plain reading of calibration: of items said with ~0.9 confidence, how many right."""
    sel = [p for p in preds if is_clear(p) and lo <= top(p)[1] < hi]
    return {
        "lo": lo,
        "hi": hi,
        "n": len(sel),
        "mean_conf": _div(sum(top(p)[1] for p in sel), len(sel)),
        "accuracy": _div(sum(1 for p in sel if correct(p)), len(sel)),
    }


# --- latency ------------------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default), q in [0, 100]."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency(preds: Sequence[dict]) -> dict:
    ms = [p["ms"] for p in preds if p.get("ms") is not None]
    return {
        "n": len(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "mean_ms": _div(sum(ms), len(ms)),
        "max_ms": max(ms) if ms else None,
    }


# --- input length -------------------------------------------------------------------------------
def length_bucket(tokens: int | None, edges: Sequence[int] = LENGTH_EDGES) -> str:
    if tokens is None:
        return "unknown"
    lo = 0
    for e in edges:
        if tokens <= e:
            return f"{lo + 1}-{e}"
        lo = e
    return f">{edges[-1]}"


def by_length(preds: Sequence[dict], threshold: float,
              edges: Sequence[int] = LENGTH_EDGES) -> list[dict]:
    order = [length_bucket(e, edges) for e in edges] + [f">{edges[-1]}", "unknown"]
    groups: dict[str, list[dict]] = {}
    for p in preds:
        groups.setdefault(length_bucket(p.get("tokens"), edges), []).append(p)
    rows = []
    for name in order:
        g = groups.get(name)
        if not g:
            continue
        s = selective(g, threshold)
        lat = latency(g)
        rows.append({
            "bucket": name,
            "n": len(g),
            "raw_accuracy": raw_accuracy(g),
            "accuracy_answered": s["accuracy_answered"],
            "coverage": s["coverage"],
            "p50_ms": lat["p50_ms"],
            "p95_ms": lat["p95_ms"],
        })
    return rows


# --- everything for one (model, task) -----------------------------------------------------------
def summarize(preds: Sequence[dict], threshold: float, n_bins: int = DEFAULT_BINS) -> dict:
    out = selective(preds, threshold)
    out.update({
        "raw_accuracy": raw_accuracy(preds),
        "ece": ece(preds, n_bins),
        "brier": brier(preds),
        "aurc": aurc(preds),
        "reliability": reliability(preds, n_bins),
        "high_conf": high_conf_check(preds),
        "risk_coverage": risk_coverage(preds),
        "latency": latency(preds),
        "by_length": by_length(preds, threshold),
    })
    return out


def agreement(a: Sequence[dict], b: Sequence[dict]) -> dict:
    """How often two models give the same top answer on the same items (matched by id).

    Used to compare Ojas with a Haiku-class baseline that was itself scored against gold labels;
    neither model's answers ever become labels.
    """
    bmap = {p["id"]: top(p)[0] for p in b}
    both = [(top(p)[0], bmap[p["id"]]) for p in a if p["id"] in bmap]
    return {"n": len(both), "agreement": _div(sum(1 for x, y in both if x == y), len(both))}
