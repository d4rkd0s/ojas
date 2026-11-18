# SPDX-License-Identifier: CC0-1.0
"""Python API: `ojas.gate` and `ojas.label` (v0.1 contract, docs/V01_CONTRACT.md).

One `Engine` per (model, backend) is loaded on first use and kept for the life of the process, so
only the first call pays the model load; every later call is one prompt evaluation.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from .core import Decision

_ENGINES: dict[tuple, object] = {}
_LOCK = threading.Lock()


def _key(model, backend: str) -> tuple:
    # The env vars feed the engine's model lookup when `model` is None, so they are part of the key.
    m = str(Path(model).expanduser()) if model is not None else None
    return (m, backend, os.environ.get("OJAS_MODEL"), os.environ.get("OJAS_HOME"))


def get_engine(model: str | Path | None = None, backend: str = "auto"):
    """The cached `ojas.engine.Engine` for this model and backend (loaded on first call)."""
    key = _key(model, backend)
    eng = _ENGINES.get(key)
    if eng is None:
        with _LOCK:
            eng = _ENGINES.get(key)
            if eng is None:
                from .engine import Engine

                eng = Engine(model, backend=backend)
                _ENGINES[key] = eng
    return eng


def clear_cache() -> None:
    """Drop every loaded engine (frees the model memory)."""
    with _LOCK:
        _ENGINES.clear()


def _timed(fn, *args, **kw) -> Decision:
    t0 = time.perf_counter()
    d = fn(*args, **kw)
    if d.ms is None:
        d.ms = (time.perf_counter() - t0) * 1000
    return d


def _check_text(text) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return text


def gate(
    text: str,
    *,
    model: str | Path | None = None,
    backend: str = "auto",
    threshold: float | None = None,
) -> Decision:
    """Yes/no decision on a packed technical question. `answer` is "yes", "no" or
    "Ambiguous Input" (when the top probability is below the threshold)."""
    eng = get_engine(model, backend)
    return _timed(eng.gate, _check_text(text), threshold=threshold)


def label(
    text: str,
    labels: Sequence[str] | None = None,
    pack: str | None = None,
    *,
    model: str | Path | None = None,
    backend: str = "auto",
    threshold: float | None = None,
) -> Decision:
    """Pick one label: from a built-in `pack` ("change-type", "risk-level") or from caller-supplied
    `labels` (multi-word labels work; every option is scored in full)."""
    if (labels is None) == (pack is None):
        raise ValueError("give exactly one of labels= or pack=")
    if labels is not None:
        labels = [str(x).strip() for x in labels]
        if len([x for x in labels if x]) < 2 or any(not x for x in labels):
            raise ValueError("labels needs at least two non-empty labels")
        if len({x.lower() for x in labels}) != len(labels):
            raise ValueError("labels must be distinct")
    eng = get_engine(model, backend)
    return _timed(eng.label, _check_text(text), labels=labels, pack=pack, threshold=threshold)
