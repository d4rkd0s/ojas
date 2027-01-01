# SPDX-License-Identifier: CC0-1.0
"""v1.3 generators (docs/rounds/v1.3.md): touch13 minimal pairs are labelled right by the independent
checker and differ in one answer; unclear13 twins keep the context, hold contexts out by group and
never train on probe templates."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import progen_checks as C  # noqa: E402
from progen import touch13, unclear13  # noqa: E402
from progen.base import Names  # noqa: E402

from ojas.engine import split_question  # noqa: E402


@pytest.mark.parametrize("qid", list(touch13.QIDS))
@pytest.mark.parametrize("probe", [False, True])
def test_touch13_pairs_match_the_independent_checker(qid, probe):
    rng = random.Random(f"t13|{qid}|{probe}")
    done = 0
    for _ in range(400):
        fmts = touch13.PROBE_FMTS[qid] if probe else list(touch13.FMTS[qid])
        fmt = rng.choice(fmts)
        r = touch13.make_pair(rng, Names("B" if probe else "A", rng), fmt, qid, probe)
        if r is None:
            continue
        slots, items = r
        assert sorted(a for _, a in items) == ["no", "yes"]
        for art, ans in items:
            assert C.check_touch(fmt, qid, {k: str(v) for k, v in slots.items()}, art) == ans, (fmt, qid, art)
        done += 1
        if done == 12:
            break
    assert done == 12


def test_touch13_generate_balanced_and_capped():
    rows = touch13.generate("train", 20)
    assert len(rows) == 40 and sum(r["answer"] == "yes" for r in rows) == 20
    assert all(r["tokens"] <= 469 and "touch" in r["kind"] for r in rows)
    byid = {r["id"]: r for r in rows}
    assert all(byid[r["pair"]]["answer"] != r["answer"] for r in rows)


def _rows():
    rows = []
    for g in range(400):
        ctx = f"line {g}\nvalue = {g}"
        rows.append({"id": f"g{g}-0", "task": "gate", "text": f"Is value {g}?\n\n{ctx}", "options": ["yes", "no"],
                     "answer": "yes", "kind": "configuration file", "group": f"g{g}", "source": "test"})
    return rows


def test_unclear13_twins_keep_context_and_hold_out_groups():
    rows = _rows()
    u = unclear13.build(rows, split_question, n_train=100, n_test=10, n_probe=10, n_val=5)
    held = {r["group"] for r in rows if unclear13.held_out(r["group"])}
    assert held and all(t["group"] not in held for t in u["train"] + u["val"])
    assert all(r["group"] in held for r in u["test"] + u["probe"])
    assert set(u["held_out_ids"]) == {r["id"] for r in rows if r["group"] in held}
    src = {r["id"]: r for r in rows}
    for t in u["train"]:
        assert t["answer"] == unclear13.AMB and t["ambiguous"] is True
        assert split_question(t["text"])[1] == split_question(src[t["pair"]]["text"])[1]
    probe_twins = [r for r in u["probe"] if r.get("family") == "unclear13"]
    assert probe_twins and all(split_question(r["text"])[0] in unclear13.PROBE for r in probe_twins)


def test_unclear13_probe_templates_never_trained():
    trained = set(unclear13.GENERIC) | {q for qs in unclear13.BY_KIND.values() for q in qs}
    assert not trained & set(unclear13.PROBE)


# ---------------------------------------------------------------- round 2 (v1.4): para14
from progen import para14  # noqa: E402


def test_para14_phrasings_clear_of_the_v11_probe():
    assert para14.check_no_probe_overlap() == []


@pytest.mark.parametrize("split", ["train", "test"])
def test_para14_labels_match_the_independent_checker(split):
    rows = para14.generate(split, 30)
    flip = {"yes": "no", "no": "yes"}
    for r in rows:
        fam = r["family"][:-2]
        fmt = r["variant"].split(":")[1]
        qid = r["variant"].split(":")[2]
        artifact = r["text"].split("\n\n", 1)[1]
        want = C.check(fam, fmt, qid, {}, artifact)
        assert r["answer"] == (flip[want] if r["inverted"] else want), r["id"]
    assert sum(r["answer"] == "yes" for r in rows) == len(rows) // 2
    if split == "test":
        held = {q for p in para14.PARA.values() for q in p["test"]}
        assert all(r["text"].split("\n\n", 1)[0] in held for r in rows)
