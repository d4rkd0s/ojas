# SPDX-License-Identifier: CC0-1.0
"""Workstream D: every eval metric on hand-computable cases."""

import math

import pytest

from ojas.eval import metrics as M

YN = ["yes", "no"]


def P(i, gold, probs, amb=False, ms=None, tokens=None, options=YN):
    return {"id": i, "task": "gate", "options": options, "gold": gold, "ambiguous": amb,
            "probs": probs, "ms": ms, "tokens": tokens}


# A right at 0.9, B wrong at 0.8, C right at 0.6, D designed-ambiguous at 0.55.
PREDS = [P("a", "yes", [0.9, 0.1]), P("b", "no", [0.8, 0.2]), P("c", "no", [0.4, 0.6]),
         P("d", M.AMBIGUOUS, [0.55, 0.45], amb=True)]


def test_selective_at_threshold():
    s = M.selective(PREDS, 0.7)
    assert (s["n"], s["n_clear"], s["n_ambiguous"], s["answered_clear"]) == (4, 3, 1, 2)
    assert s["accuracy_answered"] == 0.5  # a right, b wrong
    assert s["coverage"] == pytest.approx(2 / 3)
    assert s["abstain_rate"] == 0.5  # c and d of 4
    assert s["abstain_rate_clear"] == pytest.approx(1 / 3)
    assert s["ambiguous_abstain_recall"] == 1.0
    assert s["abstain_precision"] == 0.5  # d earned, c spent on a clear item
    assert s["ambiguous_answered"] == 0


def test_threshold_boundary_matches_core_decide():
    from ojas.core import decide

    p = P("x", "yes", [0.7, 0.3])
    d = decide(YN, [math.log(0.7), math.log(0.3)], 0.7)
    assert M.answered(p, 0.7) == (not d.abstained) is True


def test_threshold_zero_answers_everything_and_ambiguous_answered_counts():
    s = M.selective(PREDS, 0.0)
    assert s["coverage"] == 1.0 and s["accuracy_answered"] == pytest.approx(2 / 3)
    assert s["ambiguous_answered"] == 1 and s["abstain_precision"] is None


def test_raw_accuracy_ignores_ambiguous():
    assert M.raw_accuracy(PREDS) == pytest.approx(2 / 3)


def test_empty_inputs_give_none():
    s = M.selective([], 0.5)
    assert s["accuracy_answered"] is None and s["coverage"] is None
    assert M.ece([]) is None and M.brier([]) is None and M.aurc([]) is None
    assert M.percentile([], 50) is None


def test_ece_hand_computed():
    # bins: a -> 0.9 (acc 1), b -> 0.8 (acc 0), c -> 0.6 (acc 1); each 1/3 weight
    assert M.ece(PREDS) == pytest.approx((0.1 + 0.8 + 0.4) / 3)


def test_ece_perfectly_calibrated_is_zero():
    preds = [P(f"r{i}", "yes", [0.75, 0.25]) for i in range(3)] + [P("w", "no", [0.75, 0.25])]
    assert M.ece(preds) == pytest.approx(0.0)


def test_confidence_one_goes_in_last_bin():
    rel = M.reliability([P("a", "yes", [1.0, 0.0])])
    assert rel[-1]["n"] == 1 and rel[-1]["acc"] == 1.0 and sum(b["n"] for b in rel) == 1


def test_reliability_table():
    rel = M.reliability(PREDS)
    assert [b["n"] for b in rel] == [0, 0, 0, 0, 0, 0, 1, 0, 1, 1]
    assert rel[8]["conf"] == pytest.approx(0.8) and rel[8]["acc"] == 0.0
    assert rel[0]["conf"] is None


def test_brier_multiclass_hand_computed():
    # a: 0.01+0.01; b: 0.64+0.64; c: 0.16+0.16
    assert M.brier(PREDS) == pytest.approx((0.02 + 1.28 + 0.32) / 3)
    three = [P("t", "b", [0.2, 0.5, 0.3], options=["a", "b", "c"])]
    assert M.brier(three) == pytest.approx(0.04 + 0.25 + 0.09)


def test_aurc_hand_computed():
    # order a(right) b(wrong) c(right): risks 0, 1/2, 1/3
    assert M.aurc(PREDS) == pytest.approx((0 + 0.5 + 1 / 3) / 3)


def test_risk_coverage_rows():
    rows = {r["threshold"]: r for r in M.risk_coverage(PREDS, grid=(0.5, 0.85, 0.95))}
    assert rows[0.5]["coverage"] == 1.0 and rows[0.5]["ambiguous_abstain_recall"] == 0.0
    assert rows[0.85]["coverage"] == pytest.approx(1 / 3) and rows[0.85]["accuracy_answered"] == 1
    assert rows[0.95]["coverage"] == 0.0 and rows[0.95]["accuracy_answered"] is None


def test_high_conf_check():
    h = M.high_conf_check(PREDS)  # only a (0.9) is in [0.85, 0.95)
    assert h["n"] == 1 and h["mean_conf"] == pytest.approx(0.9) and h["accuracy"] == 1.0


def test_percentile_linear_interpolation():
    xs = [4, 1, 3, 2]
    assert M.percentile(xs, 50) == 2.5
    assert M.percentile(xs, 95) == pytest.approx(3.85)
    assert M.percentile(xs, 0) == 1 and M.percentile(xs, 100) == 4
    assert M.percentile([7], 95) == 7


def test_latency_summary():
    preds = [P(str(i), "yes", [0.9, 0.1], ms=m) for i, m in enumerate([10, 20, 30, 40, None])]
    lat = M.latency(preds)
    assert lat["n"] == 4 and lat["p50_ms"] == 25 and lat["mean_ms"] == 25 and lat["max_ms"] == 40


def test_length_buckets():
    assert M.length_bucket(1) == "1-128" and M.length_bucket(128) == "1-128"
    assert M.length_bucket(129) == "129-256" and M.length_bucket(8192) == "4097-8192"
    assert M.length_bucket(9000) == ">8192" and M.length_bucket(None) == "unknown"
    preds = [P("a", "yes", [0.9, 0.1], tokens=100, ms=5), P("b", "no", [0.9, 0.1], tokens=300, ms=9),
             P("c", "no", [0.2, 0.8], tokens=310, ms=11)]
    rows = M.by_length(preds, 0.5)
    assert [r["bucket"] for r in rows] == ["1-128", "257-512"]
    assert rows[1]["n"] == 2 and rows[1]["raw_accuracy"] == 0.5 and rows[1]["p50_ms"] == 10


def test_ties_pick_first_option_like_core():
    assert M.top(P("t", "yes", [0.5, 0.5])) == ("yes", 0.5)


def test_agreement():
    a = [P("1", "yes", [0.9, 0.1]), P("2", "yes", [0.2, 0.8]), P("3", "yes", [0.6, 0.4])]
    b = [P("1", "yes", [1.0, 0.0]), P("2", "yes", [1.0, 0.0])]
    assert M.agreement(a, b) == {"n": 2, "agreement": 0.5}


def test_summarize_has_every_metric():
    s = M.summarize(PREDS, 0.7)
    for k in ("accuracy_answered", "coverage", "abstain_rate", "ambiguous_abstain_recall",
              "abstain_precision", "raw_accuracy", "ece", "brier", "aurc", "reliability",
              "high_conf", "risk_coverage", "latency", "by_length"):
        assert k in s
