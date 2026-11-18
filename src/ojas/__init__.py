# SPDX-License-Identifier: CC0-1.0
"""Ojas gives any program or agent a fast, honest yes, no, or label, with its confidence,
on any machine, free forever.

    >>> import ojas
    >>> ojas.gate("Does this diff change a public API? <diff>")        # Decision(answer='yes', ...)
    >>> ojas.label("<commit message and diff>", pack="change-type")    # Decision(answer='refactor', ...)
    >>> ojas.label("<issue text>", labels=["bug", "feature", "docs"])

Importing `ojas` is dependency-free and fast: `gate`, `label` and `Engine` load their backend
(MLX or llama.cpp) only on first use.
"""

from __future__ import annotations

__version__ = "0.0.1.dev0"

# Retired 2-3 sentence answer mode (research only; scripts/eval_format.py still reads it).
SYSTEM_PROMPT = (
    "You are Ojas. Answer in two or three short plain sentences. "
    "No lists, no markdown, no preamble."
)

__all__ = ["gate", "label", "Decision", "AMBIGUOUS", "Engine", "__version__"]


def __getattr__(name: str):  # PEP 562 lazy re-exports
    if name in ("gate", "label"):
        from . import api

        return getattr(api, name)
    if name in ("Decision", "AMBIGUOUS"):
        from . import core

        return getattr(core, name)
    if name == "Engine":
        from .engine import Engine

        return Engine
    raise AttributeError(f"module 'ojas' has no attribute {name!r}")
