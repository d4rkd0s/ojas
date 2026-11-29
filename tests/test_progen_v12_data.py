# SPDX-License-Identifier: CC0-1.0
"""Checks on the built v1.2 files (data/v1.2/, gitignored). Skipped when the data is not present.

Every program-labelled row (new v1.2 rows and replayed v1.1 program rows) is re-labelled by the
independent checkers in tests/progen_checks.py; slot values are recovered from the question by
inverting its paraphrase template."""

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
from progen.build import FAMILIES as FAMILIES11
from progen.build12 import FAMILIES12
from progen.dedupe import NearDupIndex, norm

MAIN = ROOT.parents[2] if ROOT.parent.name == "worktrees" else ROOT  # main checkout when run in a worktree
CANDS = [Path(os.environ["OJAS_V12"])] if os.environ.get("OJAS_V12") else []
CANDS += [ROOT / "data" / "v1.2", MAIN / "data" / "v1.2"]
DATA = next((p for p in CANDS if (p / "probe.jsonl").exists()), None)
pytestmark = pytest.mark.skipif(DATA is None, reason="data/v1.2 not built")
FAM = {f.name: f for f in FAMILIES12 + FAMILIES11}
FIELDS = {"id", "task", "text", "options", "answer", "ambiguous", "teachers", "agree", "kind", "source"}
NEW = ("tlog", "touch", "effect")


@pytest.fixture(scope="module")
def files():
    return {s: [json.loads(x) for x in (DATA / f"{s}.jsonl").open()] for s in ("train", "val", "test", "probe")}


def earlier(name):
    p = next((d / name for d in (ROOT / "data", MAIN / "data") if (d / name).exists()), None)
    return [json.loads(x) for x in p.open()] if p else None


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
    for rows in files.values():
        for r in rows:
            assert FIELDS <= set(r), r["id"]
            assert r["task"] in ("gate", "change-type", "risk-level", "label")
            assert r["answer"] in r["options"] or (r["ambiguous"] and r["answer"] == "Ambiguous Input")
            assert r["ambiguous"] == (r["answer"] == "Ambiguous Input")
            ids[r["id"]] += 1
            if r.get("origin") == "v1.2-progen":
                assert r["teachers"] == {} and r["agree"] == 1.0 and r["source"].endswith("@1.2.0 CC0")
                assert r["label_source"] == "program"
            if r["task"] == "label":
                assert r["kind"] in ("progen:issue", "probe:issue") and 2 <= len(r["options"]) <= 20
    assert max(ids.values()) == 1


def test_every_program_label_rechecked(files):
    n = Counter()
    for rows in files.values():
        for r in rows:
            if r.get("label_source") != "program":
                continue
            if r["task"] == "change-type":
                assert C.check_change_type(r["text"]) == r["answer"], r["id"]
            elif r["task"] == "label":
                assert C.check_issue(r["text"], r["options"]) == r["answer"], r["id"]
            else:
                fam, fmt, qid, slots, art = slots_of(r)
                got = C.check12(fam, fmt, qid, slots, art) if fam in NEW else C.check(fam, fmt, qid, slots, art)
                assert got == r["answer"], r["id"]
            n[r.get("origin")] += 1
    assert n["v1.2-progen"] == sum(1 for rows in files.values() for r in rows if r.get("origin") == "v1.2-progen")
    assert n["v1.2-progen"] > 12000 and n["v1.1-replay"] > 10000


def test_balance_and_ambiguous_share(files):
    for s, rows in files.items():
        new = [r for r in rows if r.get("origin") == "v1.2-progen"]
        for fam in NEW:
            c = Counter(r["answer"] for r in new if r["family"] == fam)
            assert c["yes"] == c["no"] > 0, (s, fam, c)
        gate = Counter(r["answer"] for r in rows if r["task"] == "gate")
        assert gate["yes"] == gate["no"], (s, gate)
        share = sum(r["ambiguous"] for r in new) / len(new)
        assert 0.12 <= share <= 0.15, (s, share)
        # each ambiguous row has its answerable twin in the same split
        by = {r["id"]: r for r in new}
        for r in new:
            if r["task"] == "gate" and r["ambiguous"]:
                t = by[r["pair"]]
                assert t["pair"] == r["id"] and t["answer"] in ("yes", "no") and t["variant"] == r["variant"]


def test_token_cap(files):
    for rows in files.values():
        for r in rows:
            if r.get("origin") == "v1.2-progen":
                assert r["tokens"] == count_tokens(r["text"]) <= MAX_TOKENS, r["id"]


def test_no_leakage(files):
    new_train_var = {r["variant"] for r in files["train"] if r.get("origin") == "v1.2-progen"}
    for s in ("val", "test", "probe"):
        assert not new_train_var & {r["variant"] for r in files[s] if r.get("origin") == "v1.2-progen"}, s
    assert all(r["kind"].startswith("probe:") for r in files["probe"])
    assert all(r.get("origin") == "v1.2-progen" for r in files["test"] + files["probe"])
    texts = Counter(r["text"] for rows in files.values() for r in rows)
    assert max(texts.values()) == 1
    old = [r for name in ("v1/test.jsonl", "v1.1/test.jsonl", "v1.1/probe.jsonl") for r in (earlier(name) or [])]
    if old:
        oid, otxt = {r["id"] for r in old}, {norm(r["text"]) for r in old}
        idx = NearDupIndex()
        for r in old:
            idx.add(r["text"], r["id"])
        for rows in files.values():
            for r in rows:
                assert r["id"] not in oid and norm(r["text"]) not in otxt, r["id"]
                if r.get("origin") == "v1.2-progen":
                    assert idx.match(r["text"]) is None, r["id"]


def test_heldout_not_near_train(files):
    idx = NearDupIndex()
    for r in files["train"]:
        idx.add(r["text"], r["id"])
    for s in ("val", "test", "probe"):
        bad = [r["id"] for r in files[s] if r.get("origin") == "v1.2-progen" and idx.match(r["text"])]
        assert not bad, (s, bad[:5])


def test_replay_and_v11_val_kept(files):
    rep = [r for r in files["train"] if r.get("origin") == "v1.1-replay"]
    c = Counter(r["origin_v11"] for r in rep)
    assert c["v1.1-progen"] == 11400 and c["v1-replay"] > 8000 and c["v1-risk-cleaned"] > 500
    fam = Counter((r["family"], r["answer"]) for r in rep if r["origin_v11"] == "v1.1-progen" and r["task"] == "gate")
    assert len({f for f, _ in fam}) == 8 and len(set(fam.values())) == 1
    v11_val = earlier("v1.1/val.jsonl")
    if v11_val:
        mine = {r["id"]: r["text"] for r in files["val"] if r.get("origin") == "v1.1-val"}
        assert mine == {r["id"]: r["text"] for r in v11_val}
