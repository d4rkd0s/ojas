# SPDX-License-Identifier: CC0-1.0
"""v1.2 program generators: every generated label equals an independent re-computation from the
rendered text (tests/progen_checks.py), for every variant, train side and probe side; ambiguous
items are ambiguous by construction (the checker finds the needed information absent) and their
answerable twins carry it."""

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import progen_checks as C
from progen.base import Names, parse_variant
from progen.base12 import AMB
from progen.build12 import FAMILIES12
from progen.issues import LABEL_SETS, label_variants, make_label_item, split_label_variants

REPS = 6  # per variant and wanted answer


def _s(slots):
    return {k: str(v) for k, v in slots.items()}


@pytest.mark.parametrize("fam", FAMILIES12, ids=[f.name for f in FAMILIES12])
def test_labels_match_independent_check(fam):
    rng = random.Random(f"labels12|{fam.name}")
    seen = Counter()
    for v in fam.train_variants() + fam.probe_variants():
        probe, _, fmt, qid, _ = parse_variant(v)
        for want in ("yes", "no"):
            for _ in range(REPS):
                r = fam.make(rng, Names("B" if probe else "A", rng), fmt, qid, want, rng.random(), probe)
                if r is None:
                    continue
                slots, art, ans = r
                got = C.check12(fam.name, fmt, qid, _s(slots), art)
                assert got == ans, f"{v} want={want} generator={ans} checker={got}\n{slots}\n{art}"
                seen[(fmt, qid, ans)] += 1
    for f, q in {(f, q) for f, q, _ in seen}:
        assert seen[(f, q, "yes")] and seen[(f, q, "no")], (fam.name, f, q)


@pytest.mark.parametrize("fam", FAMILIES12, ids=[f.name for f in FAMILIES12])
def test_ambiguous_pairs_by_construction(fam):
    """The ambiguous half lacks what the question needs (the checker says Ambiguous Input); the
    twin has it and gets its computed answer; both answers occur for every ambiguity question."""
    rng = random.Random(f"pairs12|{fam.name}")
    seen = Counter()
    for v in fam.train_variants() + fam.probe_variants():
        probe, _, fmt, qid, _ = parse_variant(v)
        if qid not in fam.amb_qids:
            continue
        for want in ("yes", "no"):
            for _ in range(REPS):
                r = fam.pair(rng, Names("B" if probe else "A", rng), fmt, qid, want, rng.random(), probe)
                if r is None:
                    continue
                slots, amb, twin, ans = r
                assert ans == want
                assert C.check12(fam.name, fmt, qid, _s(slots), amb) == AMB, f"{v}: not ambiguous\n{slots}\n{amb}"
                assert C.check12(fam.name, fmt, qid, _s(slots), twin) == ans, f"{v}: twin\n{slots}\n{twin}"
                assert amb != twin
                if fam.name == "effect" or qid == "owner":
                    # the ambiguous half is the twin with the needed artifact removed, nothing added
                    assert set(amb.splitlines()) <= set(twin.splitlines()), v
                seen[(qid, ans)] += 1
    for qid in fam.amb_qids:
        assert seen[(qid, "yes")] >= 3 and seen[(qid, "no")] >= 3, (fam.name, qid, seen)


def test_issue_labels_match_independent_check():
    rng = random.Random("labels12|issue")
    seen = Counter()
    allv = [v for vs in split_label_variants().values() for v in vs] + label_variants("probe")
    for v in allv:
        for _ in range(REPS * 3):
            text, opts, ans = make_label_item(rng, v)
            assert C.check_issue(text, opts) == ans, f"{v}: {opts} {ans}\n{text}"
            assert ans == AMB or ans in opts
            assert len({o.lower() for o in opts}) == len(opts) and 2 <= len(opts) <= 20
            seen[v.rsplit(":", 1)[1]] += 1
    assert set(seen) == {"bug", "feature", "question", "docs", "amb"}


def test_issue_option_order_is_shuffled_and_sets_are_held_out():
    rng = random.Random("order")
    firsts = Counter()
    for _ in range(200):
        _, opts, _ = make_label_item(rng, "issue:s1:bug")
        firsts[opts[0]] += 1
    assert len(firsts) == 4  # every label leads sometimes
    train_sets = {frozenset(s.values()) for s in LABEL_SETS["train"]}
    probe_sets = {frozenset(s.values()) for s in LABEL_SETS["probe"]}
    assert not train_sets & probe_sets
    # probe-only wording: no probe label string is used verbatim by a train set
    assert not {lab for s in probe_sets for lab in s} & {lab for s in train_sets for lab in s}


def test_v11_weak_layout_is_covered():
    """The v1.1 miss: pytest progress dots with 'N failed' and no FAILURES section must be answerable
    and labelled yes."""
    from progen.fam_tlog import TLOG

    rng = random.Random("weak")
    hit = 0
    for _ in range(200):
        r = TLOG.make(rng, Names("A", rng), "pytest_tbno", "any_fail", "yes", rng.random(), False)
        if r and "FAILURES" not in r[1] and "::" not in r[1] and " failed" in r[1].splitlines()[-1]:
            assert r[2] == "yes" and C.check12("tlog", "pytest_tbno", "any_fail", {}, r[1]) == "yes"
            hit += 1
    assert hit > 50


def test_fail_words_in_passing_test_names_are_hard_negatives():
    from progen.fam_tlog import TLOG

    rng = random.Random("hardneg")
    hard = 0
    for _ in range(400):
        fmt = rng.choice(["pytest_tbno", "pytest_q", "xdist", "unittest"])
        r = TLOG.make(rng, Names("A", rng), fmt, "any_fail", "no", rng.random(), False)
        if r and r[2] == "no" and any(w in r[1] for w in ("failure", "error_message", "failed_login")):
            hard += 1
    assert hard > 20
