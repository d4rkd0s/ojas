# SPDX-License-Identifier: CC0-1.0
"""Checks on the built v1.1 files (data/v1.1/, gitignored). Skipped when the data is not present.

Every program-labelled row is re-labelled by the independent checkers in tests/progen_checks.py
(slot values are recovered from the question by inverting its paraphrase template)."""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import progen_checks as C
from progen.base import MAX_TOKENS, count_tokens, parse_variant
from progen.build import FAMILIES
from progen.riskfix import CUE_RE

CANDS = [Path(os.environ["OJAS_V11"])] if os.environ.get("OJAS_V11") else []
CANDS += [ROOT / "data" / "v1.1", Path.home() / "Projects/ojas/data/v1.1"]
DATA = next((p for p in CANDS if (p / "probe.jsonl").exists()), None)
pytestmark = pytest.mark.skipif(DATA is None, reason="data/v1.1 not built")
FAM = {f.name: f for f in FAMILIES}
FIELDS = {"id", "task", "text", "options", "answer", "ambiguous", "teachers", "agree", "kind", "source"}


@pytest.fixture(scope="module")
def files():
    return {s: [json.loads(x) for x in (DATA / f"{s}.jsonl").open()] for s in ("train", "val", "test", "probe")}


def slots_of(row):
    probe, fam, fmt, qid, para = parse_variant(row["variant"])
    tpl = FAM[fam].questions[qid]["probe" if probe else "train"][int(para[1:])]
    q, art = row["text"].split("\n\n", 1)
    pat = "^" + re.sub(r"\\\{(\w+)\\\}", r"(?P<\1>.+?)", re.escape(tpl)) + "$"
    m = re.match(pat, q)
    assert m, (tpl, q)
    return fam, fmt, qid, m.groupdict(), art


def test_schema_and_ids(files):
    ids = Counter()
    for s, rows in files.items():
        for r in rows:
            assert FIELDS <= set(r), r["id"]
            assert r["task"] in ("gate", "change-type", "risk-level")
            assert r["answer"] in r["options"] or (r["ambiguous"] and r["answer"] == "Ambiguous Input")
            ids[r["id"]] += 1
            if r.get("label_source") == "program":
                assert r["teachers"] == {} and r["agree"] == 1.0 and r["source"].endswith("CC0")
    assert max(ids.values()) == 1


def test_every_program_label_rechecked(files):
    n = 0
    for s, rows in files.items():
        for r in rows:
            if r.get("label_source") != "program":
                continue
            if r["task"] == "change-type":
                assert C.check_change_type(r["text"]) == r["answer"], r["id"]
            else:
                fam, fmt, qid, slots, art = slots_of(r)
                assert C.check(fam, fmt, qid, slots, art) == r["answer"], r["id"]
            n += 1
    assert n > 15000


def test_balance(files):
    for s, rows in files.items():
        prog = [r for r in rows if r.get("label_source") == "program"]
        for fam in FAM:
            c = Counter(r["answer"] for r in prog if r["family"] == fam)
            assert c["yes"] == c["no"] > 0, (s, fam, c)
        if s != "probe":
            c = Counter(r["answer"] for r in prog if r["task"] == "change-type")
            assert len(c) == 9 and max(c.values()) == min(c.values()), (s, c)
        gate = Counter(r["answer"] for r in rows if r["task"] == "gate")
        assert gate["yes"] == gate["no"], (s, gate)


def test_token_cap(files):
    for s, rows in files.items():
        for r in rows:
            if r.get("label_source") == "program":
                assert r["tokens"] == count_tokens(r["text"]) <= MAX_TOKENS, r["id"]


def test_no_leakage(files):
    train_var = {r["variant"] for r in files["train"] if "variant" in r}
    for s in ("val", "test", "probe"):
        assert not train_var & {r["variant"] for r in files[s] if "variant" in r}, s
    assert all(r["kind"] == f"probe:{r['family']}" for r in files["probe"])
    assert all(r.get("origin") == "v1.1-progen" for r in files["test"] + files["probe"])
    texts = Counter(r["text"] for rows in files.values() for r in rows)
    assert max(texts.values()) == 1
    v1_test = ROOT / "data" / "v1" / "test.jsonl"
    if not v1_test.exists():
        v1_test = Path.home() / "Projects/ojas/data/v1/test.jsonl"
    if v1_test.exists():
        tid = {json.loads(x)["id"] for x in v1_test.open()}
        assert not tid & {r["id"] for rows in files.values() for r in rows}


def test_risk_rows_have_no_cue_words(files):
    for s in ("train", "val"):
        for r in files[s]:
            if r["task"] == "risk-level":
                assert not CUE_RE.search(r["text"]), r["id"]
