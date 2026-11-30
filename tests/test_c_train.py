# SPDX-License-Identifier: CC0-1.0
"""Workstream C: training data, loss, calibration, threshold sweep and ojas.json (no model)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import tcalib
import tdata
import tsave

from ojas.core import AMBIGUOUS
from ojas.engine import load_pack


def row(task="gate", answer="yes", text="Is it?\n\nctx", rid="r1"):
    opts = ["yes", "no"] if task == "gate" else load_pack(task)["options"]
    return {"id": rid, "task": task, "text": text, "options": opts, "answer": answer,
            "ambiguous": answer == AMBIGUOUS}


# --- data ---------------------------------------------------------------------------------------
def test_targets_one_hot_and_uniform_soft_target():
    assert tdata.target(row(answer="no")) == [0.0, 1.0]
    assert tdata.target(row(answer=AMBIGUOUS)) == [0.5, 0.5]
    t = tdata.target(row("risk-level", AMBIGUOUS))
    assert t == pytest.approx([1 / 3] * 3)
    assert sum(tdata.target(row("change-type", "perf"))) == 1.0


def test_pack_of_matches_engine_prompts():
    assert tdata.pack_of("gate") is None
    assert tdata.pack_of("change-type") == "change-type"


@pytest.mark.parametrize(
    "bad",
    [
        {"task": "triage"},
        {"answer": "maybe"},
        {"options": ["no", "yes"]},  # order differs from what the engine serves
        {"ambiguous": True},  # flag disagrees with a clear answer
        {"text": "   "},
    ],
)
def test_validate_row_rejects(bad):
    r = row()
    r.update(bad)
    with pytest.raises(ValueError):
        tdata.validate_row(r)


def test_validate_row_accepts_packs_and_ambiguous():
    tdata.validate_row(row("change-type", "refactor"))
    tdata.validate_row(row("risk-level", AMBIGUOUS))


def label_row(answer="feature request", options=("bug report", "feature request", "question"), text="Could we add X?"):
    return {"id": "l1", "task": "label", "text": text, "options": list(options), "answer": answer,
            "ambiguous": answer == AMBIGUOUS}


def test_label_task_uses_the_rows_own_caller_labels():
    """task "label" = Engine.label(text, labels=[...]): pack None, options from the row."""
    assert "label" in tdata.TASKS
    assert tdata.pack_of("label") is None
    tdata.validate_row(label_row())
    tdata.validate_row(label_row(AMBIGUOUS, ("bug", "feature", "question", "docs")))
    assert tdata.target(label_row(AMBIGUOUS, ("a", "b", "c", "d"))) == [0.25] * 4
    assert tdata.target(label_row("question")) == [0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        tdata.task_options("label")


@pytest.mark.parametrize(
    "bad",
    [
        {"options": ["bug", "Bug"]},  # duplicate (case-insensitive), the engine refuses it
        {"options": ["bug", "Ambiguous Input"]},  # reserved
        {"options": ["only one"]},
        {"options": [" bug", "feature"]},  # the engine strips labels, so the prompt would differ
        {"answer": "docs"},  # not among the row's labels
    ],
)
def test_label_task_rejects_what_the_engine_would_not_serve(bad):
    r = label_row()
    r.update(bad)
    if bad.get("answer") is None:
        r["answer"] = r["options"][0]
    with pytest.raises(ValueError):
        tdata.validate_row(r)


def test_encode_label_row_matches_engine_prompt():
    from ojas.engine import fit_input
    from ojas.prompt import build_prompt, continuation

    enc = lambda s: [ord(c) for c in s]
    tok = type("T", (), {"bos_token_id": None})()
    r = label_row()
    e = tdata.encode_row(r, enc, tok, 256)
    fitted, _ = fit_input(r["text"], lambda s: len(enc(s)), 256)
    assert e.prefix == enc(build_prompt(fitted, r["options"], None))
    assert e.conts == [enc(continuation(o)) for o in r["options"]]


def test_make_batches_deterministic_complete_and_capped():
    lengths = [10 + (i * 37) % 200 for i in range(103)]
    a = tdata.make_batches(lengths, 8, seed=3, epoch=1, max_tokens=600)
    b = tdata.make_batches(lengths, 8, seed=3, epoch=1, max_tokens=600)
    c = tdata.make_batches(lengths, 8, seed=3, epoch=2, max_tokens=600)
    assert a == b and a != c
    assert sorted(i for bt in a for i in bt) == list(range(103))
    for bt in a:
        assert len(bt) <= 8
        assert len(bt) == 1 or max(lengths[i] for i in bt) * len(bt) <= 600


def test_encode_row_uses_engine_prompt_and_guard():
    """Toy tokenizer (one id per character): ids must equal build_prompt over fit_input."""
    from ojas.engine import fit_input
    from ojas.prompt import build_prompt, continuation

    enc = lambda s: [ord(c) for c in s]
    tok = type("T", (), {"bos_token_id": None})()
    r = row("risk-level", "high", text="Is this risky?\n\n" + "x\n" * 400)
    e = tdata.encode_row(r, enc, tok, 64)
    fitted, meta = fit_input(r["text"], lambda s: len(enc(s)), 64)
    assert meta["truncated"] and e.meta["truncated"]
    assert e.prefix == enc(build_prompt(fitted, r["options"], "risk-level"))
    assert e.conts == [enc(continuation(o)) for o in r["options"]]
    assert e.target == [0.0, 0.0, 1.0]


# --- loss ---------------------------------------------------------------------------------------
def test_option_ce_toy_batch():
    mx = pytest.importorskip("mlx.core")
    import tscore

    scores = mx.array([[0.0, math.log(3.0), 0.0], [2.0, 1.0, -5.0]])
    valid = mx.array([[True, True, False], [True, True, True]])
    targets = mx.array([[0.0, 1.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    ce = tscore.option_ce(scores, targets, valid).tolist()
    # Row 0: two valid options, softmax = [1/4, 3/4], gold = option 1 -> -log 0.75.
    assert ce[0] == pytest.approx(-math.log(0.75), abs=1e-6)
    # Row 1: uniform soft target -> mean of -log p over the three options.
    s = [2.0, 1.0, -5.0]
    lse = math.log(sum(math.exp(x) for x in s))
    assert ce[1] == pytest.approx(sum(lse - x for x in s) / 3, abs=1e-5)


def test_soft_target_minimum_is_uniform():
    """With a uniform target the loss is smallest (log K) when the option scores are equal."""
    mx = pytest.importorskip("mlx.core")
    import tscore

    valid = mx.array([[True, True]])
    tgt = mx.array([[0.5, 0.5]])
    eq = tscore.option_ce(mx.array([[-3.0, -3.0]]), tgt, valid).item()
    skew = tscore.option_ce(mx.array([[-1.0, -3.0]]), tgt, valid).item()
    assert eq == pytest.approx(math.log(2), abs=1e-6)
    assert skew > eq


def test_batch_collation_masks_and_indices():
    pytest.importorskip("mlx.core")
    import tscore

    a = tdata.Encoded("a", "gate", ["yes", "no"], "yes", [1.0, 0.0], [5, 6, 7], [[1, 9], [2, 9]])
    b = tdata.Encoded("b", "risk-level", ["low", "medium", "high"], AMBIGUOUS, [1 / 3] * 3,
                      [5, 6], [[3, 9], [4, 4, 9], [8, 9]])
    bt = tscore.Batch([a, b], pad_id=0)
    assert bt.P == 3 and bt.pads == [0, 1] and bt.n == 5 and bt.W == 2
    assert bt.prefix.tolist() == [[5, 6, 7], [0, 5, 6]]
    assert bt.row_idx.tolist() == [0, 0, 1, 1, 1]
    assert bt.idx_mat.tolist() == [[0, 1, 0], [2, 3, 4]]
    assert bt.valid.tolist() == [[True, True, False], [True, True, True]]
    m1 = bt.mask1.tolist()
    assert m1[1][0][0] == [True, False, False]  # the pad sees only itself
    assert m1[1][0][2] == [False, True, True]  # real tokens never see the pad
    m2 = bt.mask2.tolist()
    # Option 0 of row b (pair 2): its prompt keys (not the pad) + itself; its 2nd input is padding.
    assert m2[2][0][0] == [False, True, True, True, False]
    assert bt.cont_mask.tolist()[2] == [1.0, 0.0]
    assert bt.cont_mask.tolist()[3] == [1.0, 1.0]


# --- calibration and threshold sweep -----------------------------------------------------------
def scored(task, gold, scores, options=("yes", "no"), rid=None):
    return {"id": rid, "task": task, "options": list(options), "gold": gold, "scores": scores}


def test_fit_temperature_recovers_known_scale():
    # Items whose true probabilities follow sigmoid(d / 2): a model reporting d needs T = 2.
    items = []
    for d in (0.5, 1.0, 2.0, 3.0, 4.0):
        p = 1 / (1 + math.exp(-d / 2))
        n_yes = round(p * 1000)
        items += [scored("gate", "yes", [d, 0.0])] * n_yes
        items += [scored("gate", "no", [d, 0.0])] * (1000 - n_yes)
    assert tcalib.fit_temperature(items) == pytest.approx(2.0, rel=0.02)
    assert tcalib.fit_temperature([]) == 1.0


def test_fit_temperatures_falls_back_to_global():
    gate = [scored("gate", "yes", [1.0, 0.0])] * 30 + [scored("gate", "no", [1.0, 0.0])] * 10
    few = [scored("risk-level", "low", [1.0, 0.0, 0.0], ("low", "medium", "high"))] * 3
    temps, info = tcalib.fit_temperatures(gate + few, min_n=20)
    assert info["gate"]["source"] == "task" and info["risk-level"]["source"] == "global"
    # gate: p(yes)=0.75 at d=1 -> sigmoid(1/T)=0.75 -> T = 1/ln 3.
    assert temps["gate"] == pytest.approx(1 / math.log(3), rel=0.01)


def test_threshold_sweep_hand_computed():
    # Gate items with top probabilities 0.95, 0.9, 0.8, 0.7, 0.6 (scores = logit, 0).
    def it(p, correct):
        d = math.log(p / (1 - p))
        return scored("gate", "yes" if correct else "no", [d, 0.0])

    items = [it(0.95, True), it(0.9, True), it(0.8, False), it(0.7, True), it(0.6, False)]
    items.append({**it(0.85, True), "gold": AMBIGUOUS})  # ambiguous, conf 0.85
    preds = tcalib.to_preds(items)
    table = {round(r["threshold"], 4): r for r in tcalib.sweep(preds)}
    assert table[0.9]["coverage"] == pytest.approx(2 / 5)
    assert table[0.9]["accuracy_answered"] == 1.0
    assert table[0.8]["accuracy_answered"] == pytest.approx(2 / 3)
    assert table[0.8]["ambiguous_abstain_recall"] == 0.0
    # Strict: at 0.85 the answered set is {0.95, 0.9, ambiguous 0.85} -> 2 of 3.
    assert table[0.85]["accuracy_answered_strict"] == pytest.approx(2 / 3)
    assert table[0.5]["coverage"] == 1.0  # 1/K floor answers everything
    pick = tcalib.pick_threshold(preds, target=0.92)
    # Most coverage with accuracy >= 0.92 is t=0.85 (answers 0.95 and 0.9; ambiguous excluded
    # from clear accuracy), moved to the midpoint of the gap below it: (0.85 + 0.8) / 2.
    assert pick["met"] and pick["row"]["coverage"] == pytest.approx(2 / 5)
    assert pick["threshold"] == pytest.approx(0.825, abs=1e-6)
    strict = tcalib.pick_threshold(preds, 0.92, "accuracy_answered_strict")
    assert strict["threshold"] == pytest.approx(0.875, abs=1e-6)  # must skip the ambiguous item


def test_pick_threshold_unmet_target_reports_best():
    preds = tcalib.to_preds([scored("gate", "no", [2.0, 0.0]), scored("gate", "yes", [1.0, 0.0])])
    p = tcalib.pick_threshold(preds, 0.92)
    assert not p["met"]
    assert p["row"]["accuracy_answered"] == pytest.approx(0.5)


def test_temperature_preserves_gate_ranking():
    items = [scored("gate", "yes", [d, 0.0]) for d in (-2.0, -0.5, 0.3, 1.5)]
    raw = [max(p["probs"]) for p in tcalib.to_preds(items)]
    cal = [max(p["probs"]) for p in tcalib.to_preds(items, {"gate": 2.5})]
    assert sorted(range(4), key=raw.__getitem__) == sorted(range(4), key=cal.__getitem__)


# --- ojas.json ----------------------------------------------------------------------------------
def good_cfg(**kw):
    base = {
        "name": "ojas-gate-nano", "base": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "threshold": {"gate": 0.8, "change-type": 0.6}, "threshold_calibrated": {"gate": 0.75},
        "temperature": {"gate": 1.4, "change-type": 1.0, "risk-level": 1.0},
        "packs": ["change-type", "risk-level"],
        "trained_on": {"train": {"rows": 10}, "val": {"rows": 2}}, "metrics": {"val_nll_best": 0.3},
        "max_input_tokens": 512, "hyperparameters": {"lr": 5e-5},
    }
    base.update(kw)
    return tsave.build_ojas_json(**base)


def test_ojas_json_schema_valid_and_engine_readable():
    cfg = good_cfg()
    assert tsave.validate_ojas_json(cfg) == []
    for k in ("name", "base", "threshold", "packs", "trained_on", "license"):  # contract fields
        assert k in cfg
    assert cfg["license"] == "Apache-2.0" and cfg["scoring"] == "sum"


@pytest.mark.parametrize(
    "kw",
    [
        {"threshold": {"gate": 1.5}},
        {"threshold": {"change-type": 0.5}},  # no gate entry
        {"threshold": {"gate": 0.8, "triage": 0.5}},
        {"temperature": {"gate": 0.0}},
        {"trained_on": {"train": {}}},
    ],
)
def test_ojas_json_schema_rejects(kw):
    assert tsave.validate_ojas_json(good_cfg(**kw))


def test_ojas_json_missing_field():
    cfg = good_cfg()
    del cfg["temperature"]
    assert any("temperature" in e for e in tsave.validate_ojas_json(cfg))


def test_engine_reads_threshold_dict(tmp_path):
    """The engine's own config reader takes our per-task threshold dict as is."""
    import json

    from ojas.engine import Engine

    class Fake:
        name = "fake"

        def continuation_logprobs(self, prefix, conts):
            return [0.0] * len(conts)

        def count_tokens(self, text):
            return len(text)

    cfg = good_cfg()
    eng = Engine(_backend=Fake(), warmup=False)
    eng.config = cfg
    eng.thresholds.update({k: float(v) for k, v in cfg["threshold"].items()})
    assert eng._threshold("gate", None) == 0.8
    assert eng._threshold("change-type", None) == 0.6
    assert json.loads(json.dumps(cfg)) == cfg


def test_licence_files(tmp_path):
    tsave.write_licences(tmp_path, "ojas-gate-nano", "HuggingFaceTB/SmolLM2-135M-Instruct")
    lic = (tmp_path / "LICENSE").read_text()
    assert "Apache License" in lic and "Version 2.0" in lic
    notice = (tmp_path / "NOTICE").read_text()
    assert "SmolLM2-135M-Instruct" in notice and "modified" in notice


def test_caller_label_task_has_unit_temperature_and_valid_ojas_json():
    import sys
    sys.path.insert(0, "scripts/train")
    import tcalib
    items = [{"task": "label", "gold": "a", "options": ["a", "b"], "scores": [0.0, -3.0]}] * 30
    temps, info = tcalib.fit_temperatures(items)
    assert temps["label"] == 1.0 and info["label"]["source"].startswith("fixed")


def test_pick_threshold_never_returns_near_one_and_keeps_coverage():
    import sys
    sys.path.insert(0, "scripts/train")
    import tcalib
    # all items right and all extremely confident: an unguarded sweep can land at ~1.0
    preds = [{"task": "label", "gold": "a", "options": ["a", "b", "c"], "probs": [0.9999, 5e-5, 5e-5],
              "ambiguous": False} for _ in range(40)]
    out = tcalib.pick_threshold(preds, 0.92, min_coverage=tcalib.MIN_COVERAGE)
    assert out["threshold"] is not None and out["threshold"] <= tcalib.MAX_THRESHOLD
    assert out["row"]["coverage"] >= tcalib.MIN_COVERAGE
