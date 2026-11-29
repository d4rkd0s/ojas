# SPDX-License-Identifier: CC0-1.0
"""Build dataset v1.1 (docs/DATASET_V1_1.md).

    PYTHONPATH=scripts/data python -m progen.build --v1 data/v1 --out data/v1.1 [--seed 1101]

Writes train.jsonl, val.jsonl, test.jsonl (v1.1 additions only), probe.jsonl and stats.json.
Everything is deterministic for a given seed. CPU only, a few minutes, well under 1 GB of RAM.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import V11_VERSION as VERSION
from .base import MAX_TOKENS, Names, count_tokens, gate_row, h, parse_variant, question_text
from .changetype import LABELS, make_ct, subkinds
from .dedupe import NearDupIndex, norm, prepare
from .fam_code import API, SIG
from .fam_config import CONFIG
from .fam_deps import DEPS
from .fam_files import FILES
from .fam_sql import SQL
from .fam_tests import TESTS
from .fam_trace import TRACE
from .riskfix import fix_row

FAMILIES = [SIG, TESTS, FILES, SQL, DEPS, CONFIG, API, TRACE]
GATE_N = {"train": 1750, "val": 88, "test": 176, "probe": 76}   # per family, even -> exact 50/50
CT_N = {"train": 278, "val": 17, "test": 34}                     # per label
CT_OPTIONS = [x["label"] for x in json.loads((Path(__file__).resolve().parents[3] / "src/ojas/packs/change-type.json").read_text())["labels"]]
REPLAY_N = 9000
V1_VAL_GATE_N = 600


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open() if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


class Guard:
    """Exact dedupe everywhere; near-duplicate guard between train and every held-out split."""

    def __init__(self):
        self.exact: set[str] = set()
        self.train = NearDupIndex()
        self.heldout = NearDupIndex()
        self.v1test = NearDupIndex()
        self.rejects = Counter()

    def accept(self, text: str, split: str, key: str) -> bool:
        k = norm(text)
        if k in self.exact:
            self.rejects[f"{split}: exact duplicate"] += 1
            return False
        c = prepare(text)
        if split == "train":
            if self.v1test.match(text, c):
                self.rejects["train: near-duplicate of a v1 test item"] += 1
                return False
            if self.heldout.match(text, c):
                self.rejects["train: near-duplicate of a held-out item"] += 1
                return False
            self.train.add(text, key, c)
        else:
            if self.train.match(text, c):
                self.rejects[f"{split}: near-duplicate of a train item"] += 1
                return False
            if self.heldout.match(text, c):
                self.rejects[f"{split}: near-duplicate of another held-out item"] += 1
                return False
            self.heldout.add(text, key, c)
        self.exact.add(k)
        return True


def gen_gate(fam, split: str, n_items: int, seed: int, guard: Guard | None, stats: Counter) -> list[dict]:
    rng = random.Random(f"{seed}|{fam.name}|{split}")
    variants = fam.probe_variants() if split == "probe" else fam.split_variants()[split]
    rows = []
    attempts = 0
    while len(rows) < n_items:
        want = "yes" if len(rows) % 2 == 0 else "no"
        attempts += 1
        if attempts > n_items * 60:
            raise RuntimeError(f"{fam.name}/{split}: cannot fill ({len(rows)} of {n_items})")
        v = rng.choice(variants)
        probe, _, fmt, qid, _ = parse_variant(v)
        size = 0.45 + 0.55 * rng.random() if probe else rng.random()
        names = Names("B" if probe else "A", rng)
        item = None
        for _ in range(4):
            r = fam.make(rng, names, fmt, qid, want, size, probe)
            if r is None:
                stats["make returned None"] += 1
                break
            slots, art, ans = r
            if ans != want:
                stats["answer differs from wanted"] += 1
                break
            q = question_text(fam, v, slots)
            text = f"{q}\n\n{art}"
            nt = count_tokens(text)
            if nt <= MAX_TOKENS:
                item = (q, art, ans, nt)
                break
            stats["too long, retried smaller"] += 1
            size *= 0.55
        if item is None:
            continue
        q, art, ans, nt = item
        row = gate_row(fam, v, split, len(rows), q, art, ans, nt)
        if guard is not None and not guard.accept(row["text"], split, row["id"]):
            continue
        rows.append(row)
    return rows


def ct_split_variants() -> dict[str, list[tuple[str, float]]]:
    res = {"train": [], "val": [], "test": []}
    sub = subkinds()
    for lab in LABELS:
        vs = []
        for lang, sk in sub[lab]:
            for g in range(5):
                vs.append(f"ct:{lab}:{lang}:{sk}:m{g}")
        vs.sort(key=lambda v: h("split|" + v))
        nt = max(1, round(0.14 * len(vs)))
        nv = max(1, round(0.08 * len(vs)))
        res["test"] += vs[:nt]
        res["val"] += vs[nt:nt + nv]
        res["train"] += vs[nt + nv:]
    return res


def gen_ct(split: str, per_label: int, seed: int, guard: Guard | None, stats: Counter) -> list[dict]:
    rng = random.Random(f"{seed}|ct|{split}")
    allv = ct_split_variants()[split]
    rows = []
    for lab in LABELS:
        vs = [v for v in allv if v.split(":")[1] == lab]
        weights = [0.45 if v.endswith(":m4") else 1.0 for v in vs]
        k, attempts = 0, 0
        while k < per_label:
            attempts += 1
            if attempts > per_label * 60:
                raise RuntimeError(f"ct/{lab}/{split}: cannot fill")
            v = rng.choices(vs, weights)[0]
            _, _, lang, sk, mg = v.split(":")
            text = make_ct(rng, Names("A", rng), lab, lang, sk, int(mg[1:]))
            if text is None:
                stats["ct make returned None"] += 1
                continue
            nt = count_tokens(text)
            if nt > MAX_TOKENS:
                stats["ct too long"] += 1
                continue
            row = {"id": f"p11-ct-{split}-{len(rows):05d}", "task": "change-type", "text": text, "options": list(CT_OPTIONS),
                   "answer": lab, "ambiguous": False, "teachers": {}, "agree": 1.0, "kind": "progen:change-type",
                   "source": f"progen:changetype@{VERSION} CC0", "label_source": "program", "family": "change-type",
                   "variant": v, "tokens": nt}
            if guard is not None and not guard.accept(text, split, row["id"]):
                continue
            rows.append(row)
            k += 1
    return rows


def replay_sample(v1_train: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified replay of v1 train: every ambiguous item kept, gate yes/no 50/50, change-type
    clear items proportional per label; task shares proportional to v1 (risk-level handled apart)."""
    rng = random.Random(f"{seed}|replay")
    gate = [r for r in v1_train if r["task"] == "gate"]
    ct = [r for r in v1_train if r["task"] == "change-type"]
    n_ct = round(n * len(ct) / (len(gate) + len(ct)))
    n_gate = n - n_ct
    out = []
    amb = [r for r in gate if r["ambiguous"]]
    out += amb
    rest = (n_gate - len(amb)) // 2
    for a in ("yes", "no"):
        pool = sorted([r for r in gate if r["answer"] == a], key=lambda r: r["id"])
        out += rng.sample(pool, rest)
    ct_amb = [r for r in ct if r["ambiguous"]]
    out += ct_amb
    clear = [r for r in ct if not r["ambiguous"]]
    left = n - len(out)
    by = defaultdict(list)
    for r in sorted(clear, key=lambda r: r["id"]):
        by[r["answer"]].append(r)
    quota = {lab: round(left * len(rs) / len(clear)) for lab, rs in by.items()}
    for lab, rs in sorted(by.items()):
        out += rng.sample(rs, min(len(rs), quota[lab]))
    # top up / trim to exactly n from the largest change-type labels
    extra = [r for r in clear if r not in out]
    rng.shuffle(extra)
    while len(out) < n and extra:
        out.append(extra.pop())
    return [dict(r, origin="v1-replay") for r in out[:n]]


def tok_stats(rows):
    t = [r["tokens"] for r in rows if "tokens" in r]
    if not t:
        return {}
    t.sort()
    return {"n": len(t), "min": t[0], "mean": round(statistics.mean(t), 1), "median": t[len(t) // 2],
            "p95": t[int(0.95 * (len(t) - 1))], "max": t[-1], "share_80_450": round(sum(80 <= x <= 450 for x in t) / len(t), 3)}


def summary(rows):
    out = {"n": len(rows), "by_task_answer": {}, "by_family_answer": {}}
    c = Counter((r["task"], r["answer"]) for r in rows)
    for (t, a), k in sorted(c.items()):
        out["by_task_answer"].setdefault(t, {})[a] = k
    c = Counter((r.get("family", r.get("origin", "v1")), r["answer"]) for r in rows)
    for (f, a), k in sorted(c.items()):
        out["by_family_answer"].setdefault(f, {})[a] = k
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="data/v1")
    ap.add_argument("--out", default="data/v1.1")
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--stats-copy", default=None, help="also write stats JSON here (repo copy)")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every count (quick checks only)")
    args = ap.parse_args(argv)
    sc = lambda k: max(2, int(round(k * args.scale / 2)) * 2)
    v1 = Path(args.v1)
    out = Path(args.out)
    v1_train, v1_val, v1_test = (read_jsonl(v1 / f"{s}.jsonl") for s in ("train", "val", "test"))
    log(f"v1: train {len(v1_train)} val {len(v1_val)} test {len(v1_test)} (test only indexed for leakage checks)")

    guard = Guard()
    for r in v1_test:
        guard.v1test.add(r["text"], r["id"])
    stats = Counter()

    # risk-level fix
    risk = {"train": [], "val": []}
    risk_report = {}
    for s, rows in (("train", v1_train), ("val", v1_val)):
        rr = [r for r in rows if r["task"] == "risk-level"]
        oc = Counter()
        for r in rr:
            nr, o = fix_row(r)
            oc[o.split(":")[0] if o.startswith("dropped") else o] += 1
            if o.startswith("dropped"):
                oc[o] += 1
            if nr is not None:
                risk[s].append(dict(nr, origin="v1-risk-cleaned"))
        risk_report[s] = {"before": len(rr), "after": len(risk[s]), "outcomes": dict(oc),
                          "labels_before": dict(Counter(r["answer"] for r in rr)),
                          "labels_after": dict(Counter(r["answer"] for r in risk[s]))}
    log("risk-level:", json.dumps(risk_report))

    # replay rows go into the train index first, so held-out program items cannot near-duplicate them
    replay = replay_sample(v1_train, REPLAY_N, args.seed)
    for r in replay + risk["train"]:
        guard.exact.add(norm(r["text"]))
        guard.train.add(r["text"], r["id"])
    log(f"replay sample {len(replay)} rows indexed")

    prog = {s: [] for s in ("train", "val", "test", "probe")}
    for split in ("train", "val", "test", "probe"):
        for fam in FAMILIES:
            rows = gen_gate(fam, split, sc(GATE_N[split]), args.seed, guard, stats)
            prog[split] += rows
            log(f"gate {fam.name:7s} {split:5s} {len(rows)}")
        if split != "probe":
            rows = gen_ct(split, max(1, round(CT_N[split] * args.scale)), args.seed, guard, stats)
            prog[split] += rows
            log(f"change-type {split:5s} {len(rows)}")
    for s in prog:
        for r in prog[s]:
            r["origin"] = "v1.1-progen"

    # v1 val rows for the mixed validation set
    rng = random.Random(f"{args.seed}|v1val")
    vg = [r for r in v1_val if r["task"] == "gate"]
    amb = sorted([r for r in vg if r["ambiguous"]], key=lambda r: r["id"])
    n_amb = round(V1_VAL_GATE_N * len(amb) / len(vg))
    pick = rng.sample(amb, n_amb)
    half = (V1_VAL_GATE_N - n_amb) // 2
    for a in ("yes", "no"):
        pick += rng.sample(sorted([r for r in vg if r["answer"] == a], key=lambda r: r["id"]), half)
    v1_val_rows = [dict(r, origin="v1-val") for r in pick] + \
                  [dict(r, origin="v1-val") for r in v1_val if r["task"] == "change-type"] + risk["val"]

    train = prog["train"] + replay + risk["train"]
    val = prog["val"] + v1_val_rows
    test = prog["test"]
    probe = prog["probe"]
    rng = random.Random(f"{args.seed}|shuffle")
    rng.shuffle(train)
    rng.shuffle(val)
    ids = [r["id"] for r in train + val + test + probe]
    assert len(ids) == len(set(ids)), "duplicate ids"
    v1_test_ids = {r["id"] for r in v1_test}
    assert not v1_test_ids & set(ids), "a v1 test row leaked"

    for name, rows in (("train", train), ("val", val), ("test", test), ("probe", probe)):
        write_jsonl(out / f"{name}.jsonl", rows)

    st = {
        "version": f"v1.1 (progen {VERSION})", "seed": args.seed,
        "files": {k: summary(v) for k, v in (("train", train), ("val", val), ("test", test), ("probe", probe))},
        "program_items": {k: summary(v) for k, v in prog.items()},
        "tokens_program_items": {s: {f.name: tok_stats([r for r in prog[s] if r["family"] == f.name]) for f in FAMILIES}
                                 | {"change-type": tok_stats([r for r in prog[s] if r["family"] == "change-type"])}
                                 for s in prog},
        "tokens_program_all": {s: tok_stats(prog[s]) for s in prog},
        "risk_level_fix": risk_report,
        "replay": {"n": len(replay), "by_task_answer": summary(replay)["by_task_answer"]},
        "v1_val_rows": {"n": len(v1_val_rows), "by_task_answer": summary(v1_val_rows)["by_task_answer"]},
        "generation": dict(stats), "dedupe_rejects": dict(guard.rejects),
        "variants": {f.name: {s: len(v) for s, v in f.split_variants().items()} | {"probe": len(f.probe_variants())} for f in FAMILIES},
    }
    (out / "stats.json").write_text(json.dumps(st, indent=1) + "\n")
    if args.stats_copy:
        Path(args.stats_copy).write_text(json.dumps(st, indent=1) + "\n")
    log(f"wrote {out}: train {len(train)} val {len(val)} test {len(test)} probe {len(probe)}")


if __name__ == "__main__":
    main()
