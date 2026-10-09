# SPDX-License-Identifier: CC0-1.0
"""Format filters for terse training answers (PLAN.md phase 1).

Each check returns a reason string on failure so the pipeline can report
why samples were dropped, not just how many.
"""

from __future__ import annotations

import re
from typing import Callable

from .guard import split_sentences

MAX_TOKENS = 60
_MARKDOWN = re.compile(r"(^\s*([-*+]|#{1,6}|\d+[.)])\s)|\*\*|__|`|\|.*\||^>", re.MULTILINE)
_PREAMBLE = re.compile(
    r"^(sure|certainly|of course|great question|absolutely|okay|ok)\b|\bas an ai\b",
    re.IGNORECASE,
)


def check(answer: str, count_tokens: Callable[[str], int] | None = None) -> list[str]:
    """Return a list of failure reasons; empty means the answer passes."""
    reasons: list[str] = []
    text = answer.strip()
    if not text:
        return ["empty"]
    n = len(split_sentences(text))
    if n < 2:
        reasons.append("too_few_sentences")
    elif n > 3:
        reasons.append("too_many_sentences")
    if "\n" in text:
        reasons.append("newline")
    if _MARKDOWN.search(text):
        reasons.append("markdown")
    if _PREAMBLE.search(text):
        reasons.append("preamble")
    if not text.endswith((".", "!", "?", '."', '!"', '?"')):
        reasons.append("unterminated")
    if count_tokens is not None and count_tokens(text) > MAX_TOKENS:
        reasons.append("too_long")
    return reasons
