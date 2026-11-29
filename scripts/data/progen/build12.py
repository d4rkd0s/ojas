# SPDX-License-Identifier: CC0-1.0
"""Build dataset v1.2 (docs/DATASET_V1_2.md).

    PYTHONPATH=scripts/data python -m progen.build12 --v1 data/v1 --v11 data/v1.1 --out data/v1.2 [--seed 1201]

Writes train.jsonl, val.jsonl, test.jsonl (v1.2 additions only), probe.jsonl (v1.2 probe) and
stats.json. Deterministic for a given seed. CPU only; v1 test, v1.1 test and v1.1 probe are read
only for leakage checks and never copied.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import VERSION
from .base import MAX_TOKENS, Names, count_tokens, parse_variant
from .base12 import AMB, gate_row12, question_text12
from .build import read_jsonl, summary, tok_stats, write_jsonl
from .dedupe import NearDupIndex, norm, prepare
from .fam_effect import EFFECT
from .fam_tlog import TLOG
from .fam_touch import TOUCH
from .issues import label_row, label_variants, make_label_item, split_label_variants

FAMILIES12 = [TLOG, TOUCH, EFFECT]
GATE_N = {"train": {"tlog": 2400, "touch": 2800, "effect": 2800},
          "val": {"tlog": 200, "touch": 240, "effect": 240},
          "test": {"tlog": 340, "touch": 400, "effect": 400},
          "probe": {"tlog": 150, "touch": 160, "effect": 120}}
ISSUE_N = {"train": 2000, "val": 160, "test": 260, "probe": 80}
ISSUE_AMB = 0.10
# replay of v1.1 train
REPLAY_PROG_PER_FAMILY = 1200   # per v1.1 gate family, 50/50
REPLAY_CT_PER_LABEL = 200
REPLAY_V1_GATE_CLEAR = 6220     # v1 gate rows (yes + no) kept from v1.1's v1 replay; all ambiguous rows are kept too


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Guard12:
    """Exact dedupe everywhere. Near duplicates (MinHash, Jaccard >= 0.8): a new train item may not
    resemble any earlier held-out row (v1 test, v1.1 val/test/probe) or a v1.2 held-out item; a new
    held-out item may not resemble any train row, any earlier held-out row or another v1.2 held-out
    item. The two halves of an ambiguous pair are checked against everything else, not each other."""

    def __init__(self):
        self.exact: set[str] = set()
        self.train = NearDupIndex()
        self.heldout = NearDupIndex()
        self.external = NearDupIndex()
        self.rejects = Counter()

    def ok(self, text: str, split: str) -> tuple[bool, tuple]:
        k = norm(text)
        if k in self.exact:
            self.rejects[f"{split}: exact duplicate"] += 1
            return False, None
        c = prepare(text)
        if self.external.match(text, c):
            self.rejects[f"{split}: near-duplicate of an earlier held-out row"] += 1
            return False, None
        if self.heldout.match(text, c):
            self.rejects[f"{split}: near-duplicate of a v1.2 held-out item"] += 1
            return False, None
        if split != "train" and self.train.match(text, c):
            self.rejects[f"{split}: near-duplicate of a train row"] += 1
            return False, None
        return True, c

    def add(self, text: str, split: str, key: str, c) -> None:
        self.exact.add(norm(text))
        (self.train if split == "train" else self.heldout).add(text, key, c)

    def accept(self, texts: list[str], split: str, keys: list[str]) -> bool:
        cs = []
        for t in texts:
            good, c = self.ok(t, split)
            if not good:
                return False
            cs.append(c)
        if len({norm(t) for t in texts}) != len(texts):
            return False
        for t, k, c in zip(texts, keys, cs):
            self.add(t, split, k, c)
        return True


def _fit(fam, rng, v, want, size, probe, pair):
    """Draw one item (or pair) under the token cap; -> (slots, [(artifact, answer)]) or None."""
    _, _, fmt, qid, _ = parse_variant(v)
    names = Names("B" if probe else "A", rng)
    for _ in range(4):
        r = (fam.pair if pair else fam.make)(rng, names, fmt, qid, want, size, probe)
        if r is None:
            return None
        if pair:
            slots, amb, twin, ans = r
            items = [(amb, AMB), (twin, ans)]
        else:
            slots, art, ans = r
            items = [(art, ans)]
        if ans != want:
            return None
        q = question_text12(fam, v, slots)
        toks = [count_tokens(f"{q}\n\n{a}") for a, _ in items]
        if max(toks) <= MAX_TOKENS:
            return q, items, toks
        size *= 0.55
    return None


def gen_gate12(fam, split: str, n: int, seed: int, guard: Guard12 | None, stats: Counter) -> list[dict]:
    rng = random.Random(f"{seed}|{fam.name}|{split}|v12")
    probe = split == "probe"
    variants = fam.probe_variants() if probe else fam.split_variants()[split]
    amb_vs = [v for v in variants if parse_variant(v)[3] in fam.amb_qids]
    n_pairs = 2 * round(fam.amb_share * n / 2)
    rows: list[dict] = []
    cnt = Counter()
    attempts = 0

    def size():
        return 0.45 + 0.55 * rng.random() if probe else rng.random()

    while cnt["pairs"] < n_pairs:
        attempts += 1
        if attempts > n * 80:
            raise RuntimeError(f"{fam.name}/{split}: cannot fill pairs ({cnt['pairs']} of {n_pairs})")
        want = "yes" if cnt["pairs"] % 2 == 0 else "no"
        v = rng.choice(amb_vs)
        r = _fit(fam, rng, v, want, size(), probe, pair=True)
        if r is None:
            stats[f"{fam.name}: pair not drawn"] += 1
            continue
        q, items, toks = r
        ids = [f"p12-{fam.name}-{split}-{len(rows) + i:05d}" for i in range(2)]
        texts = [f"{q}\n\n{a}" for a, _ in items]
        if guard is not None and not guard.accept(texts, split, ids):
            continue
        for i, ((a, ans), t) in enumerate(zip(items, toks)):
            row = gate_row12(fam, v, split, len(rows), q, a, ans, t)
            row["pair"] = ids[1 - i]
            row["pair_role"] = "ambiguous" if i == 0 else "answerable"
            rows.append(row)
            cnt[ans] += 1
        cnt["pairs"] += 1
    while len(rows) < n:
        attempts += 1
        if attempts > n * 80:
            raise RuntimeError(f"{fam.name}/{split}: cannot fill ({len(rows)} of {n})")
        want = "yes" if cnt["yes"] <= cnt["no"] else "no"
        v = rng.choice(variants)
        r = _fit(fam, rng, v, want, size(), probe, pair=False)
        if r is None:
            stats[f"{fam.name}: item not drawn"] += 1
            continue
        q, items, toks = r
        text = f"{q}\n\n{items[0][0]}"
        rid = f"p12-{fam.name}-{split}-{len(rows):05d}"
        if guard is not None and not guard.accept([text], split, [rid]):
            continue
        rows.append(gate_row12(fam, v, split, len(rows), q, items[0][0], items[0][1], toks[0]))
        cnt[want] += 1
    assert cnt["yes"] == cnt["no"], (fam.name, split, cnt)
    return rows


def gen_issue(split: str, n: int, seed: int, guard: Guard12 | None, stats: Counter) -> list[dict]:
    rng = random.Random(f"{seed}|issue|{split}|v12")
    vs = label_variants("probe") if split == "probe" else split_label_variants()[split]
    by = defaultdict(list)
    for v in vs:
        by[v.rsplit(":", 1)[1]].append(v)
    intents = sorted(k for k in by if k != "amb")
    n_amb = round(ISSUE_AMB * n)
    plan = ["amb"] * n_amb + [intents[i % len(intents)] for i in range(n - n_amb)]
    rows = []
    for intent in plan:
        for _ in range(200):
            v = rng.choice(by[intent])
            text, opts, ans = make_label_item(rng, v)
            nt = count_tokens(text)
            if nt > MAX_TOKENS:
                stats["issue too long"] += 1
                continue
            rid = f"p12-issue-{split}-{len(rows):05d}"
            if guard is not None and not guard.accept([text], split, [rid]):
                continue
            rows.append(label_row(v, split, len(rows), text, opts, ans, nt))
            break
        else:
            raise RuntimeError(f"issue/{split}: cannot draw {intent}")
    return rows


def replay_v11(v11_train: list[dict], seed: int) -> list[dict]:
    """Stratified replay of v1.1 train: every v1.1 gate family 50/50, change-type balanced per label,
    v1 replay rows with every ambiguous row kept and gate yes/no 50/50, all cleaned risk-level rows."""
    rng = random.Random(f"{seed}|replay12")
    out = []
    srt = lambda rs: sorted(rs, key=lambda r: r["id"])
    prog = [r for r in v11_train if r.get("origin") == "v1.1-progen"]
    for fam in sorted({r["family"] for r in prog if r["task"] == "gate"}):
        for a in ("yes", "no"):
            out += rng.sample(srt([r for r in prog if r.get("family") == fam and r["answer"] == a]), REPLAY_PROG_PER_FAMILY // 2)
    for lab in sorted({r["answer"] for r in prog if r["task"] == "change-type"}):
        out += rng.sample(srt([r for r in prog if r["task"] == "change-type" and r["answer"] == lab]), REPLAY_CT_PER_LABEL)
    v1 = [r for r in v11_train if r.get("origin") == "v1-replay"]
    out += [r for r in v1 if r["ambiguous"]]
    for a in ("yes", "no"):
        out += rng.sample(srt([r for r in v1 if r["task"] == "gate" and r["answer"] == a]), REPLAY_V1_GATE_CLEAR // 2)
    out += [r for r in v1 if r["task"] == "change-type" and not r["ambiguous"]]
    out += [r for r in v11_train if r.get("origin") == "v1-risk-cleaned"]
    return [dict(r, origin="v1.1-replay", origin_v11=r.get("origin")) for r in out]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="data/v1")
    ap.add_argument("--v11", default="data/v1.1")
    ap.add_argument("--out", default="data/v1.2")
    ap.add_argument("--seed", type=int, default=1201)
    ap.add_argument("--stats-copy", default=None, help="also write stats JSON here (repo copy)")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every new-item count (quick checks only)")
    args = ap.parse_args(argv)
    sc = lambda k: max(4, int(round(k * args.scale / 4)) * 4)
    v1 = Path(args.v1)
    v11 = Path(args.v11)
    out = Path(args.out)
    v1_test = read_jsonl(v1 / "test.jsonl")
    v11_files = {s: read_jsonl(v11 / f"{s}.jsonl") for s in ("train", "val", "test", "probe")}
    log(f"v1 test {len(v1_test)}; v1.1 " + " ".join(f"{k} {len(v)}" for k, v in v11_files.items()))

    guard = Guard12()
    for r in v1_test + v11_files["test"] + v11_files["probe"] + v11_files["val"]:
        guard.external.add(r["text"], r["id"])
        guard.exact.add(norm(r["text"]))
    replay = replay_v11(v11_files["train"], args.seed)
    for r in replay:
        guard.exact.add(norm(r["text"]))
        guard.train.add(r["text"], r["id"])
    log(f"replay {len(replay)} v1.1 train rows indexed")
    stats = Counter()

    new = {s: [] for s in ("train", "val", "test", "probe")}
    for split in ("train", "val", "test", "probe"):
        for fam in FAMILIES12:
            rows = gen_gate12(fam, split, sc(GATE_N[split][fam.name]), args.seed, guard, stats)
            new[split] += rows
            log(f"gate {fam.name:6s} {split:5s} {len(rows)} (ambiguous {sum(r['ambiguous'] for r in rows)})")
        rows = gen_issue(split, sc(ISSUE_N[split]), args.seed, guard, stats)
        new[split] += rows
        log(f"label issue  {split:5s} {len(rows)}")
    for s in new:
        for r in new[s]:
            r["origin"] = "v1.2-progen"

    v11_val = [dict(r, origin="v1.1-val", origin_v11=r.get("origin")) for r in v11_files["val"]]
    train = new["train"] + replay
    val = new["val"] + v11_val
    test, probe = new["test"], new["probe"]
    rng = random.Random(f"{args.seed}|shuffle12")
    rng.shuffle(train)
    rng.shuffle(val)
    ids = [r["id"] for r in train + val + test + probe]
    assert len(ids) == len(set(ids)), "duplicate ids"
    held = {r["id"] for r in v1_test + v11_files["test"] + v11_files["probe"]}
    assert not held & set(ids), "an earlier test or probe row leaked"
    for name, rows in (("train", train), ("val", val), ("test", test), ("probe", probe)):
        write_jsonl(out / f"{name}.jsonl", rows)

    def amb_share(rows):
        g = [r for r in rows if r.get("origin") == "v1.2-progen"]
        return {"n": len(g), "ambiguous": sum(r["ambiguous"] for r in g),
                "share": round(sum(r["ambiguous"] for r in g) / max(1, len(g)), 4)}

    fams = [f.name for f in FAMILIES12] + ["issue"]
    st = {
        "version": f"v1.2 (progen {VERSION})", "seed": args.seed,
        "files": {k: summary(v) for k, v in (("train", train), ("val", val), ("test", test), ("probe", probe))},
        "new_items": {k: summary(v) for k, v in new.items()},
        "new_items_ambiguous": {k: amb_share(v) | {f: amb_share([r for r in v if r["family"] == f]) for f in fams} for k, v in new.items()},
        "tokens_new_items": {s: {f: tok_stats([r for r in new[s] if r["family"] == f]) for f in fams} for s in new},
        "tokens_new_all": {s: tok_stats(new[s]) for s in new},
        "replay": {"n": len(replay), "by_origin": dict(Counter(r["origin_v11"] for r in replay)),
                   "by_task_answer": summary(replay)["by_task_answer"]},
        "v11_val_rows": len(v11_val),
        "generation": dict(stats), "dedupe_rejects": dict(guard.rejects),
        "variants": {f.name: {s: len(v) for s, v in f.split_variants().items()} | {"probe": len(f.probe_variants())} for f in FAMILIES12}
        | {"issue": {s: len(v) for s, v in split_label_variants().items()} | {"probe": len(label_variants("probe"))}},
    }
    (out / "stats.json").write_text(json.dumps(st, indent=1) + "\n")
    if args.stats_copy:
        Path(args.stats_copy).write_text(json.dumps(st, indent=1) + "\n")
    log(f"wrote {out}: train {len(train)} val {len(val)} test {len(test)} probe {len(probe)}")


if __name__ == "__main__":
    main()
