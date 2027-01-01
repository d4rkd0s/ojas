# SPDX-License-Identifier: CC0-1.0
"""Family `touch13` (v1.3, docs/rounds/v1.3.md): the "which files does this touch?" questions v1.2.1
gets wrong, rebuilt as minimal pairs.

v1.2.1 on the v1.2 test: only_gen 12 wrong of 35 answered, owner 11/54, big 10/19, only_docs 10/32,
any_prod 10/21; by rendering, `--stat` 29/123 and `--name-only` 13/41. ci, mig, lock and any_tests were
near perfect, so they are not regenerated (v1.2.1's touch rows stay as replay).

Every item is a pair that differs in one place, so the answer hinges on the rule, not on surface cues:
- only_docs / only_gen: all files docs (generated); the twin swaps one file for a near miss
  (source with a docs- or vendor-like name, a config file, a lockfile);
- any_prod: one hand-written source file among tests, docs and config; the twin swaps it for a test;
- big: the same files with line counts just above N (1.05-1.4 N) and just below (0.65-0.95 N);
- owner: the same files and CODEOWNERS; the twin appends one rule that reassigns the asked team's files
  (last match wins).
Paths, renderers and CODEOWNERS semantics are fam_touch's, so answers follow the same reference rules.
Probe: probe renderings (numstat, hg status), probe questions and the second name pool.
"""

from __future__ import annotations

import random

from .base import MAX_TOKENS, Names, count_tokens
from .base12 import gate_row12
from .fam_touch import TOUCH, _files, kind, make_rules, owner_of, path_of, render, render_rules

QIDS = {"only_docs": 3, "only_gen": 3, "any_prod": 3, "big": 3, "owner": 2}
FMTS = {"only_docs": {"stat": 3, "nameonly": 3, "namestatus": 2, "ghfiles": 1, "tree": 1, "diff": 1},
        "only_gen": {"stat": 3, "nameonly": 3, "namestatus": 2, "ghfiles": 1, "tree": 1, "diff": 1},
        "any_prod": {"stat": 3, "nameonly": 3, "namestatus": 2, "ghfiles": 1, "tree": 1, "diff": 1},
        "big": {"stat": 4, "ghfiles": 1, "tree": 1},
        "owner": {"stat": 2, "nameonly": 2, "namestatus": 2, "ghfiles": 1, "tree": 1}}
PROBE_FMTS = {"only_docs": ["numstat", "hgstatus"], "only_gen": ["numstat", "hgstatus"],
              "any_prod": ["numstat", "hgstatus"], "big": ["numstat"], "owner": ["numstat", "hgstatus"]}
NEAR_MISS = {"only_docs": ["src", "cfg", "test"], "only_gen": ["src", "cfg", "lock"]}


def _w(rng, d):
    keys = list(d)
    return rng.choices(keys, weights=[d[k] for k in keys])[0]


def _swap(rng, names, probe, files, i, cat, hard):
    for _ in range(25):
        p = path_of(cat, rng, names, probe, hard=hard)
        if kind(p) == cat and p not in {f["path"] for f in files}:
            g = dict(files[i], path=p, st="M", old=None)
            return files[:i] + [g] + files[i + 1:]
    return None


def _scale(files, total, rng):
    w = [rng.random() + 0.05 for _ in files]
    s = sum(w)
    out = []
    for f, x in zip(files, w):
        t = max(1, int(total * x / s))
        g = dict(f)
        if g["st"] == "A":
            g["add"], g["del"] = t, 0
        elif g["st"] == "D":
            g["add"], g["del"] = 0, t
        else:
            g["add"] = int(t * rng.uniform(0.3, 1.0))
            g["del"] = t - g["add"]
        out.append(g)
    return out


def _answer(qid, files, slots, rules):
    kinds = [kind(f["path"]) for f in files] + [kind(f["old"]) for f in files if f.get("old")]
    if qid == "only_docs":
        return all(k == "docs" for k in kinds)
    if qid == "only_gen":
        return all(k == "gen" for k in kinds)
    if qid == "any_prod":
        return "src" in kinds
    if qid == "big":
        return sum(f["add"] + f["del"] for f in files) > slots["N"]
    return any(owner_of(f["path"], rules) == slots["TEAM"] for f in files)


def make_pair(rng: random.Random, names: Names, fmt: str, qid: str, probe: bool):
    """-> (slots, [(artifact, answer), (artifact, answer)]) with one yes and one no, or None."""
    k = rng.randint(2, 7)
    slots, rules_a, rules_b = {}, None, None
    if qid in ("only_docs", "only_gen"):
        t = "docs" if qid == "only_docs" else "gen"
        a = _files(rng, names, probe, [t] * k, fmt, qid)
        if a is None:
            return None
        b = _swap(rng, names, probe, a, rng.randrange(k), rng.choice(NEAR_MISS[qid]), hard=True)
    elif qid == "any_prod":
        cats = [rng.choice(["test", "test", "docs", "cfg", "ci", "lock"]) for _ in range(k)]
        i = rng.randrange(k)
        cats[i] = "src"
        a = _files(rng, names, probe, cats, fmt, qid)
        if a is None:
            return None
        b = _swap(rng, names, probe, a, i, "test", hard=False)
    elif qid == "big":
        files = _files(rng, names, probe, [rng.choice(["src", "src", "test", "docs", "cfg"]) for _ in range(k)], fmt, qid)
        if files is None:
            return None
        slots["N"] = rng.choice([50, 100, 150, 200, 300, 500, 1000])
        a = _scale(files, slots["N"] * rng.uniform(1.05, 1.4), rng)
        b = _scale(files, slots["N"] * rng.uniform(0.65, 0.95), rng)
    else:  # owner
        files = _files(rng, names, probe, [rng.choice(["src", "src", "test", "docs", "cfg"]) for _ in range(k)], fmt, qid)
        if files is None:
            return None
        slots["TEAM"] = team = f"@{names.org()}/{rng.choice(['falcon', 'otter', 'maple', 'cobalt', 'granite'] if names.pool == 'A' else ['heron', 'birch', 'onyx', 'saffron'])}"
        rules_a = make_rules(rng, names, files, team, "yes")
        if rules_a is None:
            return None
        others = sorted({t for _, t in rules_a if t != team}) or [f"@{team.split('/')[0][1:]}/platform"]
        rules_b = list(rules_a)
        for f in files:
            if owner_of(f["path"], rules_b) == team:
                d = "/" + f["path"].split("/")[0] + "/" if "/" in f["path"] else "*." + f["path"].rsplit(".", 1)[-1]
                rules_b.append((d, rng.choice(others)))
        a = b = files
    if b is None:
        return None
    seed = rng.random()
    items = []
    for files, rules in ((a, rules_a), (b, rules_b)):
        art = render(fmt, files, random.Random(seed), names)
        if rules is not None:
            art = render_rules(rules) + "\n\n" + art
        items.append((art, "yes" if _answer(qid, files, slots, rules) else "no"))
    if sorted(x[1] for x in items) != ["no", "yes"]:
        return None
    return slots, items


def generate(split: str, n_pairs: int, seed: int = 13, avoid: set | None = None) -> list[dict]:
    """n_pairs minimal pairs (2 * n_pairs rows), balanced yes/no, under the 470-token cap."""
    probe = split == "probe"
    rng = random.Random(f"{seed}|touch13|{split}")
    seen = set(avoid or ())
    rows: list[dict] = []
    tries = 0
    while len(rows) < 2 * n_pairs:
        tries += 1
        if tries > n_pairs * 60:
            raise RuntimeError(f"touch13/{split}: only {len(rows) // 2} of {n_pairs} pairs")
        qid = _w(rng, QIDS)
        fmt = rng.choice(PROBE_FMTS[qid]) if probe else _w(rng, FMTS[qid])
        names = Names("B" if probe else "A", rng)
        r = make_pair(rng, names, fmt, qid, probe)
        if r is None:
            continue
        slots, items = r
        qs = TOUCH.questions[qid]["probe" if probe else "train"]
        para = rng.randrange(len(qs))
        q = qs[para].format(**slots)
        texts = [f"{q}\n\n{art}" for art, _ in items]
        toks = [count_tokens(t) for t in texts]
        if max(toks) > MAX_TOKENS or any(t in seen for t in texts):
            continue
        v = f"{'probe:' if probe else ''}touch13:{fmt}:{qid}:h{para}"
        ids = [f"t13-{split}-{len(rows) + i:05d}" for i in range(2)]
        for i, ((art, ans), tk) in enumerate(zip(items, toks)):
            row = gate_row12(TOUCH, v, split, len(rows), q, art, ans, tk)
            row.update(id=ids[i], family="touch13", kind=f"{'probe' if probe else 'progen'}:touch13",
                       source="progen:touch13@1.3.0 CC0", pair=ids[1 - i],
                       pair_role="minimal-pair", origin="v1.3-progen")
            rows.append(row)
        seen.update(texts)
    return rows
