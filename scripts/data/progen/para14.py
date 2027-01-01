# SPDX-License-Identifier: CC0-1.0
"""Round 2 (v1.4, docs/rounds/v1.4.md): the two v1.1-probe questions v1.2.1 misses, asked many ways.

v1.2.1 on the v1.1 probe: "breaking change for users of the public API" (api/break_import) 14 wrong of
43 answered, and "could this migration fail on a table with rows" (sql/fail_rows) 13 of 28. The same
model gets rm_pub (same answers as break_import) and drop_col right every time, so the rule is known;
what fails is the wording. v1.1 trained each question on three phrasings only.

Items come from the unchanged v1.1 generators (fam_code.API, fam_sql.SQL) in the training languages and
dialects only (py/js/ts/go; postgres/alembic), so the probe's unseen formats (rb, java, rails, tsql) stay
unseen. New phrasings:
- TRAIN: many direct phrasings, plus inverted ones ("is this safe / backward compatible?") whose label is
  flipped (yes <-> no), so the model reads the question rather than its keywords;
- TEST: held-out phrasings for a clean measurement on the round's own test set.
`check_no_probe_overlap` keeps every phrasing away from the v1.1 probe wording (word overlap < 0.5 and
no shared four-word run), so the v1.1 probe stays a fair test.
"""

from __future__ import annotations

import random
import re

from .base import MAX_TOKENS, Names, count_tokens, gate_row
from .fam_code import API, TRAIN_LANGS
from .fam_sql import SQL

PARA = {
    ("api", "break_import"): {
        "train": ["Would this change break callers of the module?",
                  "Does this diff introduce a backward-incompatible change?",
                  "Can code that depends on this module stop working after this change?",
                  "Would upgrading to this version break downstream code?",
                  "Does this change force callers of the module to update their code?",
                  "Does this patch break backward compatibility for importers?",
                  "Could an existing import or call of this module now fail?",
                  "Will anything that calls this module's exported functions break?",
                  "Does this diff remove something that other modules may rely on?",
                  "Would dependent code need changes after this is merged?"],
        "inverted": ["Is this change backward compatible for code that imports the module?",
                     "Can existing callers keep using this module unchanged after this diff?",
                     "Is it safe to ship this without a major version bump?"],
        "test": ["Would a project that imports this module need to change after this diff?",
                 "Does this diff break compatibility with the previous release?"],
    },
    ("sql", "fail_rows"): {
        "train": ["Could existing rows make this migration fail?",
                  "Will this migration break on a populated table?",
                  "Would applying this to a non-empty production table fail?",
                  "Does this migration only succeed on an empty table?",
                  "Might the database reject this migration because of data already stored?",
                  "Could this schema change fail against live data?",
                  "Would this abort on a table that is already in use?",
                  "Is there a risk of this migration erroring on a table with records in it?",
                  "Can the data already in the table cause this to fail?",
                  "Would this migration fail in production where the table has data?"],
        "inverted": ["Is this migration safe to run on a table that already has data?",
                     "Will this migration succeed no matter what rows the table holds?",
                     "Can this run against a populated table without errors?"],
        "test": ["Does this migration depend on the table having no data?",
                 "Could this fail when run against a table with stored records?"],
    },
}
FAMILY = {"api": API, "sql": SQL}
FORMATS = {"api": TRAIN_LANGS, "sql": ["postgres", "alembic"]}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def overlap(a: str, b: str) -> tuple[float, bool]:
    """(word Jaccard, shares a four-word run)."""
    wa, wb = _words(a), _words(b)
    j = len(set(wa) & set(wb)) / max(1, len(set(wa) | set(wb)))
    grams = lambda w: {tuple(w[i:i + 4]) for i in range(len(w) - 3)}  # noqa: E731
    return j, bool(grams(wa) & grams(wb))


def check_no_probe_overlap() -> list[str]:
    """Problems, empty when every new phrasing is clear of the v1.1 probe wording."""
    bad = []
    for (fam, qid), p in PARA.items():
        probe_qs = FAMILY[fam].questions[qid]["probe"]
        for q in p["train"] + p["inverted"] + p["test"]:
            for pq in probe_qs:
                j, g = overlap(q, pq)
                if j >= 0.5 or g:
                    bad.append(f"{q!r} ~ probe {pq!r} (jaccard {j:.2f}, 4-gram {g})")
        shared = set(p["test"]) & set(p["train"] + p["inverted"])
        bad += [f"test phrasing also trained: {q!r}" for q in shared]
    return bad


def generate(split: str, n: int, seed: int = 14, avoid: set | None = None) -> list[dict]:
    """n rows per question, balanced yes/no. split "train" uses train + inverted phrasings, "test" the
    held-out ones (items from a different seed stream)."""
    bad = check_no_probe_overlap()
    if bad:
        raise SystemExit("phrasings too close to the v1.1 probe:\n" + "\n".join(bad))
    rows, seen = [], set(avoid or ())
    for (fam, qid), p in PARA.items():
        rng = random.Random(f"{seed}|para14|{fam}|{qid}|{split}")
        pool = [(q, False) for q in p["train"]] + [(q, True) for q in p["inverted"]] if split != "test" \
            else [(q, False) for q in p["test"]]
        got, tries, cnt = 0, 0, {"yes": 0, "no": 0}
        while got < n:
            tries += 1
            if tries > n * 60:
                raise RuntimeError(f"para14 {fam}/{qid}/{split}: {got} of {n}")
            q, inv = rng.choice(pool)
            want_label = "yes" if cnt["yes"] <= cnt["no"] else "no"
            gen_want = {"yes": "no", "no": "yes"}[want_label] if inv else want_label
            fmt = rng.choice(FORMATS[fam])
            r = FAMILY[fam].make(rng, Names("A", rng), fmt, qid, gen_want, rng.random(), False)
            if r is None:
                continue
            slots, art, ans = r
            if ans != gen_want:
                continue
            label = {"yes": "no", "no": "yes"}[ans] if inv else ans
            qq = q.format(**slots)
            text = f"{qq}\n\n{art}"
            tok = count_tokens(text)
            if tok > MAX_TOKENS or text in seen:
                continue
            idx = [x for x, _ in pool].index(q)
            v = f"{fam}14:{fmt}:{qid}:{'i' if inv else 't'}{idx}"
            row = gate_row(FAMILY[fam], v, split, len(rows), qq, art, label, tok)
            row.update(id=f"q14-{fam}-{split}-{len(rows):05d}", family=f"{fam}14", kind=f"progen:{fam}14",
                       source=f"progen:{fam}14@1.4.0 CC0", origin="v1.4-progen", inverted=inv)
            rows.append(row)
            seen.add(text)
            cnt[label] += 1
            got += 1
    return rows
