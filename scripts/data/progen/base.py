# SPDX-License-Identifier: CC0-1.0
"""Shared pieces for the v1.1 program generators: name pools, diff rendering, variants, tokens.

Two disjoint vocabularies: pool "A" feeds train/val/test, pool "B" feeds only the probe set, so the
probe never sees an identifier, table, package or path word that training saw.
"""

from __future__ import annotations

import difflib
import hashlib
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import V11_VERSION

GATE_OPTIONS = ["yes", "no"]
MAX_TOKENS = 469  # text must stay under 470 SmolLM2 tokens

# ---------------------------------------------------------------------------- vocabularies
VERBS = {
    "A": ("get fetch load build parse render sync update create delete list find resolve validate compute "
          "format apply merge split send read write open close start stop reset refresh export import encode "
          "decode normalize schedule dispatch register lookup count filter sort check ensure prepare collect "
          "publish archive restore upload download notify approve reject cancel retry flush").split(),
    "B": ("harvest plant observe forecast calibrate catalog irrigate measure survey chart prune graft tally "
          "ferment distill dredge anchor ballast smelt quarry weave spin dye sift mill bake brew steep "
          "trawl moor hoist splice tan cure glaze kiln temper forge carve etch").split(),
}
NOUNS = {
    "A": ("user order invoice payment account session token cart item product price discount customer address "
          "shipment report record entry event message queue job task worker config setting profile avatar "
          "comment post thread page index cache key batch chunk file request response header cookie role "
          "permission group team project ticket refund coupon subscription plan tenant webhook receipt "
          "balance ledger transfer vendor review rating tag label bucket upload stream channel").split(),
    "B": ("telescope orbit comet nebula crop seedling barrel vineyard glacier sensor reading voyage cargo "
          "mineral specimen fossil rainfall tide beacon lantern harbor hull mast compass sextant almanac "
          "orchard furrow silo granary loom spindle fleece kiln anvil ingot ore lode cellar cask hop malt "
          "meadow pasture hive comb nectar pollen").split(),
}
ADJ = {
    "A": "active pending stale primary default legacy remote local cached raw full partial daily".split(),
    "B": "lunar tidal northern alpine coastal amber copper woolen frosty dusky briny mossy".split(),
}
ORGS = {"A": "acme globex initech umbrella hooli vandelay stark wayne".split(),
        "B": "brightwater fernhill oakmoor saltmarsh stonebridge thornfield".split()}
PROJECTS = {"A": "shop billing ledger portal gateway catalog notifier scheduler inventory auth".split(),
            "B": "observatory farmstead seaport foundry apiary winery quarryworks".split()}


@dataclass
class Names:
    pool: str
    rng: random.Random

    def verb(self):
        return self.rng.choice(VERBS[self.pool])

    def noun(self):
        return self.rng.choice(NOUNS[self.pool])

    def adj(self):
        return self.rng.choice(ADJ[self.pool])

    def org(self):
        return self.rng.choice(ORGS[self.pool])

    def project(self):
        return self.rng.choice(PROJECTS[self.pool])

    def words(self, k=2):
        out = [self.verb()]
        while len(out) < k:
            w = self.noun() if self.rng.random() < 0.8 else self.adj()
            if w not in out:
                out.append(w)
        if k == 3 and self.rng.random() < 0.5:  # verb adj noun reads better
            out = [out[0], self.adj(), self.noun()]
        return out

    def ident(self, style: str, k: int | None = None) -> str:
        k = k or self.rng.choice([2, 2, 2, 3])
        return case(self.words(k), style)

    def noun_ident(self, style: str, k: int = 1) -> str:
        ws = [self.noun()]
        while len(ws) < k:
            ws.insert(0, self.adj() if self.rng.random() < 0.5 else self.noun())
        return case(ws, style)


def case(ws: list[str], style: str) -> str:
    if style == "snake":
        return "_".join(ws)
    if style == "camel":
        return ws[0] + "".join(w.title() for w in ws[1:])
    if style == "pascal":
        return "".join(w.title() for w in ws)
    if style == "kebab":
        return "-".join(ws)
    if style == "upper":
        return "_".join(w.upper() for w in ws)
    raise ValueError(style)


def plural(w: str) -> str:
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


# ---------------------------------------------------------------------------- diffs
def short_sha(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(7))


def file_diff(path: str, before: str, after: str, rng: random.Random, context: int = 3,
              new: bool = False, deleted: bool = False, git_header: bool = True) -> str:
    """A git-style unified diff for one file (before/after are full file texts)."""
    a = [] if new else before.splitlines()
    b = [] if deleted else after.splitlines()
    body = list(difflib.unified_diff(a, b, lineterm="", n=context))
    head = []
    if git_header:
        head.append(f"diff --git a/{path} b/{path}")
        if new:
            head.append("new file mode 100644")
            head.append(f"index 0000000..{short_sha(rng)}")
        elif deleted:
            head.append("deleted file mode 100644")
            head.append(f"index {short_sha(rng)}..0000000")
        else:
            head.append(f"index {short_sha(rng)}..{short_sha(rng)} 100644")
    head.append("--- /dev/null" if new else f"--- a/{path}")
    head.append("+++ /dev/null" if deleted else f"+++ b/{path}")
    return "\n".join(head + body[2:])


def diff_sides(diff: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split a diff body into (removed, added, before, after) line lists (headers excluded)."""
    rem, add, bef, aft = [], [], [], []
    for ln in diff.splitlines():
        if ln.startswith(("--- ", "+++ ", "diff --git", "index ", "@@", "new file", "deleted file",
                          "rename ", "similarity ")):
            continue
        if ln.startswith("-"):
            rem.append(ln[1:])
            bef.append(ln[1:])
        elif ln.startswith("+"):
            add.append(ln[1:])
            aft.append(ln[1:])
        else:
            t = ln[1:] if ln.startswith(" ") else ln
            bef.append(t)
            aft.append(t)
    return rem, add, bef, aft


# ---------------------------------------------------------------------------- tokens
@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    snaps = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots"
    for snap in sorted(snaps.glob("*")):
        f = snap / "tokenizer.json"
        if f.exists():
            return Tokenizer.from_file(str(f))
    raise FileNotFoundError(f"SmolLM2-135M-Instruct tokenizer.json not found under {snaps}")


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


# ---------------------------------------------------------------------------- variants and families
def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


@dataclass
class Family:
    """A program-labelled gate family.

    `formats` / `probe_formats`: artifact formats (languages, frameworks, file kinds).
    `questions`: qid -> {"train": [paraphrase...], "probe": [paraphrase...]}; paraphrases use
    str.format slots that `make` fills.
    `make(rng, names, fmt, qid, want, size, probe)` -> (slots, artifact, answer) with the answer
    computed from the generated structure, or None when it cannot produce `want` for this variant.
    `formats_for(qid)` can narrow formats per question.
    """

    name: str
    formats: list[str]
    probe_formats: list[str]
    questions: dict[str, dict[str, list[str]]]
    make: callable
    qformats: dict[str, list[str]] = field(default_factory=dict)  # qid -> allowed formats (train side)
    probe_qformats: dict[str, list[str]] = field(default_factory=dict)

    def train_variants(self) -> list[str]:
        out = []
        for qid, q in self.questions.items():
            for fmt in self.qformats.get(qid, self.formats):
                for i in range(len(q["train"])):
                    out.append(f"{self.name}:{fmt}:{qid}:t{i}")
        return out

    def probe_variants(self) -> list[str]:
        """Probe variants: held-out formats with any paraphrase, or train formats with held-out
        paraphrases. Every probe variant id carries the 'probe' prefix and a held-out paraphrase
        index, so none can equal a train variant id."""
        out = []
        for qid, q in self.questions.items():
            fmts = self.probe_qformats.get(qid, self.probe_formats) + self.qformats.get(qid, self.formats)
            for fmt in dict.fromkeys(fmts):
                for i in range(len(q["probe"])):
                    out.append(f"probe:{self.name}:{fmt}:{qid}:h{i}")
        return out

    def split_variants(self) -> dict[str, list[str]]:
        """Assign every train-side variant to train, val or test (stratified per question)."""
        res = {"train": [], "val": [], "test": []}
        byq: dict[str, list[str]] = {}
        for v in self.train_variants():
            byq.setdefault(v.split(":")[2], []).append(v)
        for qid, vs in byq.items():
            vs = sorted(vs, key=lambda v: h("split|" + v))
            n = len(vs)
            nt = max(1, round(0.14 * n))
            nv = max(1, round(0.08 * n))
            res["test"] += vs[:nt]
            res["val"] += vs[nt:nt + nv]
            res["train"] += vs[nt + nv:]
        return res


def parse_variant(v: str) -> tuple[bool, str, str, str, str]:
    parts = v.split(":")
    probe = parts[0] == "probe"
    if probe:
        parts = parts[1:]
    fam, fmt, qid, para = parts
    return probe, fam, fmt, qid, para


def question_text(fam: Family, v: str, slots: dict) -> str:
    probe, _, _, qid, para = parse_variant(v)
    lst = fam.questions[qid]["probe" if probe else "train"]
    return lst[int(para[1:])].format(**slots)


def gate_row(fam: Family, v: str, split: str, n: int, question: str, artifact: str, answer: str,
             tokens: int) -> dict:
    probe = v.startswith("probe:")
    return {
        "id": f"p11-{fam.name}-{split}-{n:05d}",
        "task": "gate",
        "text": f"{question}\n\n{artifact}",
        "options": list(GATE_OPTIONS),
        "answer": answer,
        "ambiguous": False,
        "teachers": {},
        "agree": 1.0,
        "kind": f"probe:{fam.name}" if probe else f"progen:{fam.name}",
        "source": f"progen:{fam.name}@{V11_VERSION} CC0",
        "label_source": "program",
        "family": fam.name,
        "variant": v,
        "tokens": tokens,
    }


def strip_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)
