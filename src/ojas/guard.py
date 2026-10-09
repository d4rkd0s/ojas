# SPDX-License-Identifier: CC0-1.0
"""Sentence-count guard: a rarely-firing backstop behind the trained behaviour.

The model is trained to stop on its own after 2-3 sentences. This guard trims
a streamed answer at the third sentence boundary and reports whether it fired,
so compliance can be measured with the guard switched off.
"""

from __future__ import annotations

import re

MAX_SENTENCES = 3
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=\S)")
_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|Mr|Mrs|Dr|St|No)\.$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split on terminal punctuation followed by whitespace; keeps common abbreviations whole."""
    parts: list[str] = []
    buf = ""
    for piece in _BOUNDARY.split(text.strip()):
        buf = f"{buf} {piece}".strip() if buf else piece
        if _ABBREV.search(buf):
            continue
        parts.append(buf)
        buf = ""
    if buf:
        parts.append(buf)
    return [p for p in parts if p]


def trim(text: str, max_sentences: int = MAX_SENTENCES) -> tuple[str, bool]:
    """Return (trimmed_text, fired). fired is True when the guard had to cut."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return text.strip(), False
    return " ".join(sentences[:max_sentences]), True


def compliant(text: str, lo: int = 2, hi: int = MAX_SENTENCES) -> bool:
    """True when the answer has between lo and hi sentences inclusive."""
    return lo <= len(split_sentences(text)) <= hi
