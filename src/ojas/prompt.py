# SPDX-License-Identifier: CC0-1.0
"""The one prompt format Ojas is trained and served with (v0.1 contract).

Training (workstream C) and serving (E, F) both import these functions; never hand-build a prompt
elsewhere. SmolLM2 uses ChatML. An option is scored as `option + END`, so "yes" and "yes, but"
are different continuations and the end token closes the answer.
"""

from __future__ import annotations

from typing import Sequence

GATE_OPTIONS = ("yes", "no")
END = "<|im_end|>"


def system_text(options: Sequence[str], pack: str | None = None) -> str:
    kind = f" Label pack: {pack}." if pack else ""
    return (
        "You are Ojas, a decision engine. Read the question and its context, then answer with "
        f"exactly one of: {', '.join(options)}.{kind}"
    )


def build_prompt(text: str, options: Sequence[str] = GATE_OPTIONS, pack: str | None = None) -> str:
    """Full prompt up to and including the assistant header; the option follows directly."""
    return (
        f"<|im_start|>system\n{system_text(options, pack)}{END}\n"
        f"<|im_start|>user\n{text.strip()}{END}\n"
        "<|im_start|>assistant\n"
    )


def continuation(option: str) -> str:
    return f"{option}{END}"
