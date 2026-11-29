# SPDX-License-Identifier: CC0-1.0
"""Shared pieces for the v1.2 program generators (docs/DATASET_V1_2.md).

v1.2 families add one thing to the v1.1 `Family`: ambiguity by construction. A question id listed in
`amb_qids` has a `pair` maker that builds one scenario twice: once with the information the question
needs left out of the artifact (answer "Ambiguous Input"), once with it shown (answer computed, yes
or no). Both halves share a variant id, so they always land in the same split.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import VERSION
from .base import GATE_OPTIONS, Family, Names, parse_variant

AMB = "Ambiguous Input"


@dataclass
class Family12(Family):
    """`make(rng, names, fmt, qid, want, size, probe)` -> (slots, artifact, answer) | None, want yes/no.
    `pair(rng, names, fmt, qid, want, size, probe)` -> (slots, amb_artifact, twin_artifact, twin_answer)
    | None for qids in `amb_qids`; `want` is the twin's answer."""

    pair: callable = None
    amb_qids: set = field(default_factory=set)
    amb_share: float = 0.10  # share of items that are ambiguous (each comes with an answerable twin)


def question_text12(fam: Family12, v: str, slots: dict) -> str:
    probe, _, _, qid, para = parse_variant(v)
    return fam.questions[qid]["probe" if probe else "train"][int(para[1:])].format(**slots)


def gate_row12(fam: Family12, v: str, split: str, n: int, question: str, artifact: str, answer: str,
               tokens: int) -> dict:
    probe = v.startswith("probe:")
    return {
        "id": f"p12-{fam.name}-{split}-{n:05d}",
        "task": "gate",
        "text": f"{question}\n\n{artifact}",
        "options": list(GATE_OPTIONS),
        "answer": answer,
        "ambiguous": answer == AMB,
        "teachers": {},
        "agree": 1.0,
        "kind": f"probe:{fam.name}" if probe else f"progen:{fam.name}",
        "source": f"progen:{fam.name}@{VERSION} CC0",
        "label_source": "program",
        "family": fam.name,
        "variant": v,
        "tokens": tokens,
    }


def pick(rng: random.Random, xs):
    return xs[rng.randrange(len(xs))]


def names_for(probe: bool, rng: random.Random) -> Names:
    return Names("B" if probe else "A", rng)
