# SPDX-License-Identifier: CC0-1.0
"""v1.2 program generators: balance, ambiguous share, token cap, determinism, variant splits,
held-out probe design, and a small end-to-end build checked for leakage against every earlier
test and probe set."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from progen import VERSION
from progen.base import MAX_TOKENS, count_tokens, parse_variant
from progen.build12 import FAMILIES12, gen_gate12, gen_issue
from progen.dedupe import NearDupIndex, norm
from progen.fam_touch import TEAMS
from progen.issues import label_variants, split_label_variants


def _data(name):
    """Earlier datasets, from this checkout or from the main checkout when run in a worktree."""
    cands = [ROOT / "data" / name]
    if os.environ.get("OJAS_DATA"):
        cands.insert(0, Path(os.environ["OJAS_DATA"]) / name)
    cands.append(ROOT.parents[2] / "data" / name if ROOT.parent.name == "worktrees" else ROOT / "data" / name)
    return next((p for p in cands if (p / "test.jsonl").exists()), None)


V1, V11 = _data("v1"), _data("v1.1")


def test_version_bumped():
    assert VERSION == "1.2.0"


@pytest.mark.parametrize("fam", FAMILIES12, ids=[f.name for f in FAMILIES12])
def test_balance_ambiguity_tokens_and_determinism(fam):
    for split in ("val", "probe"):
        a = gen_gate12(fam, split, 40, 7, None, Counter())
        b = gen_gate12(fam, split, 40, 7, None, Counter())
        assert [r["text"] for r in a] == [r["text"] for r in b], "same seed must give the same items"
        c = gen_gate12(fam, split, 40, 8, None, Counter())
        assert [r["text"] for r in a] != [r["text"] for r in c]
        ans = Counter(r["answer"] for r in a)
        assert ans["yes"] == ans["no"] and ans["Ambiguous Input"] == 2 * round(fam.amb_share * 40 / 2)
        by = {r["id"]: r for r in a}
        for r in a:
            assert r["tokens"] == count_tokens(r["text"]) <= MAX_TOKENS
            assert r["teachers"] == {} and r["agree"] == 1.0 and r["label_source"] == "program"
            assert r["source"] == f"progen:{fam.name}@1.2.0 CC0"
            assert r["kind"] == (f"probe:{fam.name}" if split == "probe" else f"progen:{fam.name}")
            assert r["ambiguous"] == (r["answer"] == "Ambiguous Input")
            if "pair" in r:  # pairs share variant and question, and point at each other
                p = by[r["pair"]]
                assert p["pair"] == r["id"] and p["variant"] == r["variant"]
                assert p["text"].split("\n\n", 1)[0] == r["text"].split("\n\n", 1)[0]
                assert {r["pair_role"], p["pair_role"]} == {"ambiguous", "answerable"}
            else:
                assert not r["ambiguous"]


def test_issue_generation_balance_and_shape():
    rows = gen_issue("val", 60, 7, None, Counter())
    assert rows == gen_issue("val", 60, 7, None, Counter())
    amb = sum(r["ambiguous"] for r in rows)
    assert amb == 6
    intents = Counter(r["variant"].rsplit(":", 1)[1] for r in rows)
    assert intents["amb"] == 6 and min(v for k, v in intents.items() if k != "amb") >= 10
    for r in rows:
        assert r["task"] == "label" and r["answer"] in r["options"] + ["Ambiguous Input"]
        assert r["tokens"] == count_tokens(r["text"]) <= MAX_TOKENS
        assert r["source"] == "progen:issue@1.2.0 CC0"


@pytest.mark.parametrize("fam", FAMILIES12, ids=[f.name for f in FAMILIES12])
def test_variant_splits_and_probe_are_held_out(fam):
    sv = fam.split_variants()
    tr, va, te = set(sv["train"]), set(sv["val"]), set(sv["test"])
    assert tr and va and te and not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(fam.train_variants())
    pv = set(fam.probe_variants())
    assert pv and not (pv & (tr | va | te)) and all(parse_variant(v)[0] for v in pv)
    for qid, q in fam.questions.items():
        assert not set(q["probe"]) & set(q["train"]), (fam.name, qid)
    assert set(fam.probe_formats) and not set(fam.probe_formats) & set(fam.formats)
    # every question has at least one ambiguity-capable variant on each held-out side when it is one
    for qid in fam.amb_qids:
        for s in ("train", "val", "test"):
            assert any(parse_variant(v)[3] == qid for v in sv[s]), (fam.name, qid, s)


def test_issue_variant_split():
    sv = split_label_variants()
    tr, va, te = (set(sv[s]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for s in (tr, va, te):
        assert {v.rsplit(":", 1)[1] for v in s} == {"bug", "feature", "question", "docs", "amb"}
    assert all(v.startswith("probe:") for v in label_variants("probe"))


def test_probe_vocab_disjoint():
    assert not set(TEAMS["A"]) & set(TEAMS["B"])
    from progen import issues
    for pools in (issues.PRODUCTS, issues.PLATFORMS, issues.ACTIONS):
        assert not set(pools["A"]) & set(pools["B"])


@pytest.mark.skipif(V1 is None or V11 is None, reason="data/v1 or data/v1.1 not present")
def test_small_end_to_end_build(tmp_path):
    outs = []
    for k in (1, 2):
        out = tmp_path / f"v12-{k}"
        r = subprocess.run([sys.executable, "-m", "progen.build12", "--v1", str(V1), "--v11", str(V11), "--out", str(out),
                            "--scale", "0.04"], cwd=ROOT / "scripts" / "data", capture_output=True, text=True, timeout=600, check=False,
                           env={"PYTHONPATH": str(ROOT / "scripts" / "data"), "PATH": "/usr/bin:/bin",
                                "HOME": str(Path.home())})
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(out)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for s in ("train", "val", "test", "probe"):
        assert sha(outs[0] / f"{s}.jsonl") == sha(outs[1] / f"{s}.jsonl"), f"{s} not deterministic"
    out = outs[0]
    files = {s: [json.loads(x) for x in (out / f"{s}.jsonl").open()] for s in ("train", "val", "test", "probe")}
    earlier = [json.loads(x) for p in (V1 / "test.jsonl", V11 / "test.jsonl", V11 / "probe.jsonl") for x in p.open()]
    earlier_ids = {r["id"] for r in earlier}
    earlier_txt = {norm(r["text"]) for r in earlier}
    texts = Counter()
    for s, rows in files.items():
        for x in rows:
            texts[x["text"]] += 1
            assert x["id"] not in earlier_ids
            assert norm(x["text"]) not in earlier_txt
    assert max(texts.values()) == 1
    train_var = {x["variant"] for x in files["train"] if "variant" in x}
    for s in ("val", "test", "probe"):
        assert not train_var & {x["variant"] for x in files[s] if x.get("origin") == "v1.2-progen"}
    assert all(x["kind"].startswith("probe:") for x in files["probe"])
    # pairs stay inside one split
    for s, rows in files.items():
        ids = {x["id"] for x in rows}
        assert all(x["pair"] in ids for x in rows if "pair" in x), s
    # near duplicates: new held-out items vs train, and new items vs earlier test/probe
    idx = NearDupIndex()
    for x in files["train"]:
        idx.add(x["text"], x["id"])
    for s in ("val", "test", "probe"):
        assert not any(idx.match(x["text"]) for x in files[s] if x.get("origin") == "v1.2-progen"), s
    old = NearDupIndex()
    for x in earlier:
        old.add(x["text"], x["id"])
    for s, rows in files.items():
        assert not any(old.match(x["text"]) for x in rows if x.get("origin") == "v1.2-progen"), s
