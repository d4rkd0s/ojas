# SPDX-License-Identifier: CC0-1.0
"""Risk-level fix (docs/DATASET.md known issue): v1 risk-level rows often state their own rubric
("could cause an outage", "easily reverted", "thousands of users"), so a model can learn the cue
words instead of reading the change.

Rule, per row of data/v1/{train,val}.jsonl (test is never touched):
- In prose lines (not diff, code, JSON or YAML lines), drop every sentence that contains a cue.
- If a cue remains anywhere (inside code/JSON, or a sentence could not be isolated), drop the row.
- If rewriting removed more than 45 % of the text, or left under 120 characters, drop the row
  (too little evidence left for the original teacher label to stand).
- Rewritten rows keep their teacher-agreed label and are marked `"rewritten": "v1.1 cue strip"`.
"""

from __future__ import annotations

import re

CUES = [
    r"outages?", r"downtime", r"data loss", r"los(e|s|ing) (all |any |customer |user )?data", r"data corruption",
    r"corrupt(s|ed|ing)? (the )?data", r"thousands of (users|customers|requests)", r"millions of (users|customers|requests)",
    r"all (users|customers)", r"blast radius", r"easily (be )?(reverted|reversed|rolled back|undone)",
    r"easy to (revert|roll ?back|undo|reverse)", r"can be (easily |quickly |safely )?(reverted|reversed|rolled back|undone)",
    r"(ir)?reversible", r"small and isolated", r"isolated change", r"users? (will|would|should|might|may)( not)? notice",
    r"no (user-facing|customer-facing) (impact|change)", r"user-facing impact", r"minimal (risk|impact)", r"low[- ]risk",
    r"high[- ]risk", r"risky", r"catastrophic", r"severe(ly)?", r"security hole", r"hard to (undo|revert|roll ?back)",
    r"(safe|unsafe) to (ship|deploy|roll out)", r"break(s|ing)? (production|prod)\b", r"production incident",
]
CUE_RE = re.compile(r"\b(" + "|".join(CUES) + r")\b", re.I)
CODE_LINE = re.compile(r"^\s*([-+@{}\[\]\"']|diff |index |---|\+\+\+|[A-Za-z_][\w.\-]*\s*[:=]\s|\s{2,}|\t|#|//|<)")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\"'])")


def strip_cues(text: str) -> tuple[str, int]:
    """Remove cue sentences from prose lines; returns (new text, sentences removed)."""
    out, removed = [], 0
    for line in text.split("\n"):
        if not CUE_RE.search(line) or CODE_LINE.match(line):
            out.append(line)
            continue
        sents = SENT.split(line)
        keep = [s for s in sents if not CUE_RE.search(s)]
        removed += len(sents) - len(keep)
        if keep:
            out.append(" ".join(keep))
    new = "\n".join(out)
    new = re.sub(r"\n{3,}", "\n\n", new).strip()
    return new, removed


def fix_row(row: dict) -> tuple[dict | None, str]:
    """Returns (row or None, outcome) where outcome is clean / rewritten / dropped:<reason>."""
    t = row["text"]
    if not CUE_RE.search(t):
        return row, "clean"
    new, removed = strip_cues(t)
    if CUE_RE.search(new):
        return None, "dropped:cue inside code or unsplittable"
    if len(new) < 120 or len(new) < 0.55 * len(t):
        return None, "dropped:too little left"
    r = dict(row)
    r["text"] = new
    r["rewritten"] = "v1.1 cue strip"
    r["removed_sentences"] = removed
    return r, "rewritten"
