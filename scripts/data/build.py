# SPDX-License-Identifier: CC0-1.0
"""Build step: teacher agreement filter, dedupe, balance, split, stats (workstream B).

    python build.py --teachers qwen3,olmo3,granite4 [--out ~/ojas-data/v1]

Rules (documented in docs/DATASET.md):
- Clear items keep the writer's intended answer only when EVERY answering teacher's top option equals it.
- Designed-ambiguous items become "Ambiguous Input" only when the teachers split: their top options
  differ, or their mean top-option probability is below --split-conf. Otherwise they are dropped.
- Items the writer did not design as ambiguous but the teachers split on are dropped (never relabelled).
- Exact dedupe on normalised text; near-duplicate artifacts (MinHash Jaccard >= 0.8 on word 5-shingles)
  across groups drop the later group. Split is by generation cell (see grid.split_of), and a final
  cross-split check removes any test/val group whose artifact near-duplicates a train artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import common
from common import log, read_jsonl, write_jsonl

AMBIGUOUS = "Ambiguous Input"
TEACHER_NAMES = {}


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", s.lower()).split())


def shingles(s: str, k: int = 5) -> set[str]:
    w = norm(s).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


NPERM, BANDS = 64, 16


def minhash(sh: set[str]) -> list[int]:
    out = []
    for p in range(NPERM):
        salt = p.to_bytes(2, "little")
        out.append(min(int.from_bytes(hashlib.blake2b(salt + x.encode(), digest_size=8).digest(), "little")
                       for x in sh))
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def near_dup_groups(contexts: dict[str, str], order: list[str], thr: float = 0.8) -> set[str]:
    """Return group ids whose context near-duplicates an earlier group's context."""
    rows = NPERM // BANDS
    buckets: dict[tuple, list[str]] = defaultdict(list)
    sh = {g: shingles(contexts[g]) for g in order}
    drop = set()
    for g in order:
        mh = minhash(sh[g])
        keys = [(b, tuple(mh[b * rows:(b + 1) * rows])) for b in range(BANDS)]
        cands = {o for k in keys for o in buckets[k]}
        if any(o not in drop and jaccard(sh[g], sh[o]) >= thr for o in cands):
            drop.add(g)
            continue
        for k in keys:
            buckets[k].append(g)
    return drop


def load_tokenizer():
    """The student's tokenizer, so `tokens` matches what Ojas sees."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", required=True, help="comma list of answers/<tag>.jsonl tags")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split-conf", type=float, default=0.75)
    ap.add_argument("--max-tokens", type=int, default=2300)
    ap.add_argument("--ambig-max", type=float, default=0.15)
    ap.add_argument("--stats", default=None, help="also write stats JSON here (repo copy)")
    args = ap.parse_args(argv)
    tags = args.teachers.split(",")

    cands = read_jsonl(common.DATA / "candidates.jsonl")
    ans: dict[str, dict[str, dict]] = defaultdict(dict)
    for t in tags:
        for r in read_jsonl(common.DATA / "answers" / f"{t}.jsonl"):
            ans[r["id"]][t] = r
            TEACHER_NAMES[t] = r["teacher"]

    tok = load_tokenizer()

    reasons = Counter()
    teacher_hits = defaultdict(Counter)  # tag -> {agree, total} vs writer intent on clear items
    pair = defaultdict(Counter)
    kept = []
    ret = defaultdict(Counter)  # (task / intended answer) -> candidates, kept by the agreement filter
    for it in cands:
        a = ans.get(it["id"], {})
        if any(t not in a for t in tags):
            reasons["missing teacher answer"] += 1
            continue
        tops = {t: a[t]["answer"] for t in tags}
        rkey = f"{it['task']} / {it['intended'] or 'designed ambiguous'}"
        ret[rkey]["n"] += 1
        confs = {t: max(a[t]["probs"].values()) for t in tags}
        for i, t in enumerate(tags):
            for u in tags[i + 1:]:
                pair[f"{t}~{u}"]["total"] += 1
                pair[f"{t}~{u}"]["agree"] += tops[t] == tops[u]
        unanimous = len(set(tops.values())) == 1
        mean_conf = sum(confs.values()) / len(confs)
        if it["designed_ambiguous"]:
            if unanimous and mean_conf >= args.split_conf:
                reasons["designed ambiguous but teachers agreed"] += 1
                continue
            answer, ambiguous = AMBIGUOUS, True
            maj = Counter(tops.values()).most_common(1)[0][1]
            agree = maj / len(tags)
        else:
            for t in tags:
                teacher_hits[t]["total"] += 1
                teacher_hits[t]["agree"] += tops[t] == it["intended"]
            if not all(v == it["intended"] for v in tops.values()):
                reasons["teachers disagree with each other or the writer"] += 1
                continue
            answer, ambiguous, agree = it["intended"], False, 1.0
        ret[rkey]["kept"] += 1
        ntok = len(tok.encode(it["text"]))
        if ntok > args.max_tokens:
            reasons["too long"] += 1
            continue
        row = {
            "id": it["id"], "task": it["task"], "text": it["text"], "options": it["options"],
            "answer": answer, "ambiguous": ambiguous,
            "teachers": {TEACHER_NAMES[t]: tops[t] for t in tags}, "agree": round(agree, 4),
            "kind": it["kind"], "source": f"ojas-synth-v1 (writer {it['writer']}; CC0)",
            "group": it["group"], "domain": it["domain"], "split": it["split"], "tokens": ntok,
            "teacher_conf": {TEACHER_NAMES[t]: round(confs[t], 4) for t in tags},
        }
        if ambiguous:
            row["reason"] = it["reason"]
        kept.append(row)
    log(f"agreement filter: {len(kept)} kept of {len(cands)}; dropped {dict(reasons)}")

    # exact dedupe
    seen, uniq = set(), []
    for r in kept:
        k = norm(r["text"])
        if k in seen:
            reasons["exact duplicate"] += 1
            continue
        seen.add(k)
        uniq.append(r)

    # near-dup artifacts across groups; train groups first so held-out duplicates are the ones dropped
    ctx = {c["group"]: c["context"] for c in cands}
    rank = {"train": 0, "val": 1, "test": 2}
    gsplit = {r["group"]: r["split"] for r in uniq}
    groups = sorted(gsplit, key=lambda g: (rank[gsplit[g]], g))
    dup = near_dup_groups(ctx, groups)
    reasons["near-duplicate artifact (group dropped)"] += sum(r["group"] in dup for r in uniq)
    uniq = [r for r in uniq if r["group"] not in dup]

    # balance: gate yes/no 50/50 per split; ambiguous at most --ambig-max per task and split
    rng = random.Random(0)
    final = []
    by = defaultdict(list)
    for r in uniq:
        by[(r["task"], r["split"])].append(r)
    for (task, split), rows in sorted(by.items()):
        rng.shuffle(rows)
        amb = [r for r in rows if r["ambiguous"]]
        clear = [r for r in rows if not r["ambiguous"]]
        if task == "gate":
            yes = [r for r in clear if r["answer"] == "yes"]
            no = [r for r in clear if r["answer"] == "no"]
            n = min(len(yes), len(no))
            reasons["gate yes/no balancing"] += len(clear) - 2 * n
            clear = yes[:n] + no[:n]
        cap = int(args.ambig_max * len(clear) / (1 - args.ambig_max))
        if len(amb) > cap:
            reasons["ambiguous above cap"] += len(amb) - cap
            amb = amb[:cap]
        part = clear + amb
        part.sort(key=lambda r: r["id"])
        final += part

    out = Path(args.out) if args.out else common.DATA / "v1"
    splits = {s: [r for r in final if r["split"] == s] for s in ("train", "val", "test")}
    for s, rows in splits.items():
        write_jsonl(out / f"{s}.jsonl", [{k: v for k, v in r.items() if k != "split"} for r in rows])

    def hist(rows):
        edges = [0, 100, 200, 400, 800, 1200, 1600, 2000, 10**9]
        names = ["<100", "100-199", "200-399", "400-799", "800-1199", "1200-1599", "1600-1999", "2000+"]
        c = Counter()
        for r in rows:
            for i in range(len(edges) - 1):
                if edges[i] <= r["tokens"] < edges[i + 1]:
                    c[names[i]] += 1
        return {n: c[n] for n in names}

    stats = {
        "version": "v1", "candidates": len(cands), "kept": len(final),
        "teachers": TEACHER_NAMES, "split_conf": args.split_conf,
        "drop_reasons": dict(reasons),
        "teacher_vs_writer_on_clear_items": {
            TEACHER_NAMES[t]: round(c["agree"] / max(1, c["total"]), 4) for t, c in teacher_hits.items()},
        "pairwise_teacher_agreement": {
            "~".join(TEACHER_NAMES[x] for x in k.split("~")): round(c["agree"] / max(1, c["total"]), 4)
            for k, c in pair.items()},
        "retention": {k: dict(v) for k, v in sorted(ret.items())},
        "splits": {}, "length_tokens_smollm2": hist(final), "domains": len({r["domain"] for r in final}),
        "kinds": dict(Counter(r["kind"] for r in final if r["task"] == "gate").most_common()),
        "mean_tokens": round(sum(r["tokens"] for r in final) / max(1, len(final)), 1),
    }
    for s, rows in splits.items():
        st = {}
        for task in ("gate", "change-type", "risk-level"):
            tr = [r for r in rows if r["task"] == task]
            st[task] = {"n": len(tr), "answers": dict(Counter(r["answer"] for r in tr).most_common()),
                        "ambiguous_frac": round(sum(r["ambiguous"] for r in tr) / max(1, len(tr)), 4),
                        "groups": len({r["group"] for r in tr})}
        stats["splits"][s] = st
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    if args.stats:
        Path(args.stats).write_text(json.dumps(stats, indent=2) + "\n")
    log(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
