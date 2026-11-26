# SPDX-License-Identifier: CC0-1.0
"""v1.1 program generators: every generated label equals an independent re-computation from the
rendered text (tests/progen_checks.py), for every variant, train side and probe side."""

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import progen_checks as C
from progen.base import Names, parse_variant
from progen.build import FAMILIES, ct_split_variants
from progen.changetype import LABELS, make_ct

REPS = 12  # per variant and wanted answer


@pytest.mark.parametrize("fam", FAMILIES, ids=[f.name for f in FAMILIES])
def test_labels_match_independent_check(fam):
    rng = random.Random(f"labels|{fam.name}")
    seen = Counter()
    checked = 0
    for v in fam.train_variants() + fam.probe_variants():
        probe, _, fmt, qid, _ = parse_variant(v)
        for want in ("yes", "no"):
            for _ in range(REPS):
                r = fam.make(rng, Names("B" if probe else "A", rng), fmt, qid, want, rng.random(), probe)
                if r is None:
                    continue
                slots, art, ans = r
                got = C.check(fam.name, fmt, qid, slots, art)
                assert got == ans, f"{v} want={want} generator={ans} checker={got}\n{slots}\n{art}"
                seen[(fmt, qid, ans)] += 1
                checked += 1
    assert checked > 200
    # every (format, question) used by the family can produce both answers
    pairs = {(f, q) for f, q, _ in seen}
    for f, q in pairs:
        assert seen[(f, q, "yes")] and seen[(f, q, "no")], (fam.name, f, q)


def test_change_type_labels_match_independent_check():
    rng = random.Random("labels|ct")
    allv = [v for vs in ct_split_variants().values() for v in vs]
    per = Counter()
    for v in allv:
        _, lab, lang, sk, mg = v.split(":")
        for _ in range(3):
            text = make_ct(rng, Names("A", rng), lab, lang, sk, int(mg[1:]))
            if text is None:
                continue
            got = C.check_change_type(text)
            assert got == lab, f"{v}: checker says {got}\n{text}"
            per[lab] += 1
    assert set(per) == set(LABELS) and min(per.values()) > 20


def test_commit_messages_mostly_do_not_name_the_label():
    rng = random.Random("msgs")
    allv = ct_split_variants()["train"]
    named = total = 0
    words = {"feature": r"feat", "bugfix": r"fix|bug", "refactor": r"refactor", "docs": r"docs?\b|documentation",
             "test": r"tests?\b", "build": r"build", "chore": r"chore", "perf": r"perf", "security": r"secur"}
    import re
    for _ in range(600):
        v = rng.choice(allv)
        _, lab, lang, sk, mg = v.split(":")
        text = make_ct(rng, Names("A", rng), lab, lang, sk, int(mg[1:]))
        if text is None:
            continue
        msg = text.split("\n", 1)[0].lower()
        total += 1
        named += bool(re.search(words[lab], msg))
    assert named / total < 0.35, named / total  # uniform over groups here; the build weights group 4 down further
