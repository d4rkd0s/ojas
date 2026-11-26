# SPDX-License-Identifier: CC0-1.0
"""v1.1 program generators: balance, token cap, determinism, variant splits, held-out probe design,
risk-level cue stripping, dedupe, and a small end-to-end build."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from collections import Counter

from progen import base
from progen.base import MAX_TOKENS, count_tokens, parse_variant
from progen.build import FAMILIES, ct_split_variants, gen_ct, gen_gate
from progen.dedupe import NearDupIndex
from progen.riskfix import CUE_RE, fix_row

V1 = next((p for p in (ROOT / "data" / "v1", Path.home() / "Projects/ojas/data/v1") if (p / "train.jsonl").exists()), None)


@pytest.mark.parametrize("fam", FAMILIES, ids=[f.name for f in FAMILIES])
def test_balance_tokens_and_determinism(fam):
    for split in ("val", "probe"):
        a = gen_gate(fam, split, 24, 7, None, Counter())
        b = gen_gate(fam, split, 24, 7, None, Counter())
        assert [r["text"] for r in a] == [r["text"] for r in b], "same seed must give the same items"
        c = gen_gate(fam, split, 24, 8, None, Counter())
        assert [r["text"] for r in a] != [r["text"] for r in c]
        ans = Counter(r["answer"] for r in a)
        assert ans["yes"] == ans["no"] == 12
        for r in a:
            assert r["tokens"] == count_tokens(r["text"]) <= MAX_TOKENS
            assert r["teachers"] == {} and r["agree"] == 1.0 and r["label_source"] == "program"
            assert r["source"].startswith(f"progen:{fam.name}@") and r["source"].endswith("CC0")
            assert r["kind"] == (f"probe:{fam.name}" if split == "probe" else f"progen:{fam.name}")


def test_change_type_balance():
    rows = gen_ct("val", 3, 7, None, Counter())
    c = Counter(r["answer"] for r in rows)
    assert len(c) == 9 and set(c.values()) == {3}
    assert all(r["tokens"] <= MAX_TOKENS for r in rows)
    opts = [x["label"] for x in json.loads((ROOT / "src/ojas/packs/change-type.json").read_text())["labels"]]
    assert all(r["options"] == opts for r in rows)


@pytest.mark.parametrize("fam", FAMILIES, ids=[f.name for f in FAMILIES])
def test_variant_splits_and_probe_are_held_out(fam):
    sv = fam.split_variants()
    tr, va, te = set(sv["train"]), set(sv["val"]), set(sv["test"])
    assert tr and va and te and not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(fam.train_variants())
    pv = set(fam.probe_variants())
    assert pv and not (pv & (tr | va | te))
    # probe paraphrases are never used for training
    for qid, q in fam.questions.items():
        assert not set(q["probe"]) & set(q["train"]), (fam.name, qid)
    # probe adds formats the train side never sees
    assert set(fam.probe_formats) and not set(fam.probe_formats) & set(fam.formats)
    assert all(parse_variant(v)[0] for v in pv)


def test_change_type_variant_split():
    sv = ct_split_variants()
    tr, va, te = (set(sv[s]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for lab in ("feature", "docs", "chore", "security"):
        assert any(v.split(":")[1] == lab for v in te)


def test_probe_name_pools_are_disjoint():
    for pools in (base.VERBS, base.NOUNS, base.ADJ, base.ORGS, base.PROJECTS):
        assert not set(pools["A"]) & set(pools["B"])
    from progen.code import PARAM_WORDS
    assert not set(PARAM_WORDS["A"]) & set(PARAM_WORDS["B"])
    from progen.fam_deps import PKGS
    for eco in PKGS:
        assert not set(PKGS[eco]["A"]) & set(PKGS[eco]["B"])


def test_riskfix_strips_cues():
    row = {"task": "risk-level", "answer": "low", "text": (
        "Rename the `retry_after` field in `src/api/limits.py` to `retry_after_s` and update both callers in the "
        "rate limiter. The change is small and isolated. It can be easily reverted. The limiter tests were updated "
        "to use the new name and the response schema keeps the old key as an alias for one release.")}
    new, outcome = fix_row(row)
    assert outcome == "rewritten" and not CUE_RE.search(new["text"]) and "retry_after_s" in new["text"]
    bad = {"task": "risk-level", "answer": "high", "text": '{"note": "may cause an outage"}\n' + "x" * 200}
    assert fix_row(bad) == (None, "dropped:cue inside code or unsplittable")


def test_neardup_index():
    rng = random.Random(1)
    words = [f"w{rng.randint(0, 5000)}" for _ in range(300)]
    a = " ".join(words)
    b = " ".join(words[:-3] + ["zz1", "zz2", "zz3"])
    idx = NearDupIndex()
    idx.add(a, "a")
    assert idx.match(b) == "a"
    assert idx.match(" ".join(f"q{i}" for i in range(300))) is None


@pytest.mark.skipif(V1 is None, reason="data/v1 not present")
def test_small_end_to_end_build(tmp_path):
    out = tmp_path / "v11"
    r = subprocess.run([sys.executable, "-m", "progen.build", "--v1", str(V1), "--out", str(out), "--scale", "0.04"],
                       cwd=ROOT / "scripts" / "data", capture_output=True, text=True, timeout=600,
                       env={"PYTHONPATH": str(ROOT / "scripts" / "data"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr[-2000:]
    files = {s: [json.loads(x) for x in (out / f"{s}.jsonl").open()] for s in ("train", "val", "test", "probe")}
    v1_test_ids = {json.loads(x)["id"] for x in (V1 / "test.jsonl").open()}
    texts = Counter()
    for s, rows in files.items():
        for x in rows:
            texts[x["text"]] += 1
            assert x["id"] not in v1_test_ids
    assert max(texts.values()) == 1
    train_var = {x["variant"] for x in files["train"] if "variant" in x}
    for s in ("val", "test", "probe"):
        assert not train_var & {x["variant"] for x in files[s] if "variant" in x}
    assert all(x["kind"].startswith("probe:") for x in files["probe"])
    idx = NearDupIndex()
    for x in files["train"]:
        idx.add(x["text"], x["id"])
    for s in ("val", "test", "probe"):
        assert not any(idx.match(x["text"]) for x in files[s]), s
