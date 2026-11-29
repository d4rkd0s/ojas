# SPDX-License-Identifier: CC0-1.0
"""Training data for the Ojas gate (workstream C): rows -> targets -> token ids -> batches.

Rows follow docs/DATASET.md (workstream B): {"id", "task", "text", "options", "answer",
"ambiguous", ...}. Every prompt is built with `ojas.prompt.build_prompt` and every option scored as
`ojas.prompt.continuation(option)`, exactly as the engine serves them; the caller's text is cut
with the engine's own input guard (`ojas.engine.fit_input`) before the prompt is built, and the
continuation ids come from the MLX backend's own prefix-stable split. Nothing here hand-builds a
prompt. No MLX import at module level (encode_row imports the backend's splitter lazily).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from ojas.core import AMBIGUOUS
from ojas.engine import fit_input, load_pack, validate_labels
from ojas.prompt import GATE_OPTIONS, build_prompt, continuation

TASKS = ("gate", "change-type", "risk-level", "label")
# "label": caller-supplied labels (Engine.label(text, labels=[...])). The row carries its own
# options; the prompt is build_prompt(text, options, pack=None), exactly as the engine serves it.


def pack_of(task: str) -> str | None:
    """The `pack` argument the engine passes to build_prompt for this task."""
    return None if task in ("gate", "label") else task


def task_options(task: str, row: dict | None = None) -> list[str]:
    """Options the engine serves for this task; for "label" they are the row's own caller labels,
    normalised by the engine's own validate_labels."""
    if task == "label":
        if row is None:
            raise ValueError("task 'label' takes its options from the row")
        return validate_labels(list(row["options"]))
    return list(GATE_OPTIONS) if task == "gate" else load_pack(task)["options"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_row(row: dict) -> None:
    """Raise ValueError when a row does not match the contract the engine serves."""
    for k in ("id", "task", "text", "options", "answer"):
        if k not in row:
            raise ValueError(f"row {row.get('id')!r}: missing {k!r}")
    task = row["task"]
    if task not in TASKS:
        raise ValueError(f"row {row['id']!r}: unknown task {task!r}")
    try:
        served = task_options(task, row)
    except ValueError as e:
        raise ValueError(f"row {row['id']!r}: {e}") from None
    if list(row["options"]) != served:
        raise ValueError(
            f"row {row['id']!r}: options {row['options']} differ from what the engine serves for "
            f"{task!r} ({served}); the prompt would not match serving"
        )
    amb = row["answer"] == AMBIGUOUS
    if not amb and row["answer"] not in row["options"]:
        raise ValueError(f"row {row['id']!r}: answer {row['answer']!r} not in options")
    if "ambiguous" in row and bool(row["ambiguous"]) != amb:
        raise ValueError(f"row {row['id']!r}: 'ambiguous' flag disagrees with the answer")
    if not isinstance(row["text"], str) or not row["text"].strip():
        raise ValueError(f"row {row['id']!r}: empty text")


def target(row: dict) -> list[float]:
    """One-hot on the answer; a uniform soft target over the options for Ambiguous Input."""
    opts = row["options"]
    if row["answer"] == AMBIGUOUS:
        return [1.0 / len(opts)] * len(opts)
    return [1.0 if o == row["answer"] else 0.0 for o in opts]


@dataclass
class Encoded:
    id: str
    task: str
    options: list[str]
    gold: str  # an option, or AMBIGUOUS
    target: list[float]
    prefix: list[int]
    conts: list[list[int]]
    meta: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.prefix)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def split_ids(encode: Callable[[str], list[int]], tokenizer, prefix: str, conts: Sequence[str]):
    """The MLX backend's own prefix-stable split (MLXBackend._split), reused unchanged."""
    from ojas.backends.mlx_backend import MLXBackend

    shim = SimpleNamespace(encode=encode, tokenizer=tokenizer)
    return MLXBackend._split(shim, prefix, list(conts))


def encode_row(row: dict, encode, tokenizer, max_input_tokens: int) -> Encoded:
    """Row -> token ids, cut and prompted exactly as Engine.gate / Engine.label serve it."""
    validate_row(row)
    count = lambda t: len(encode(t))
    fitted, meta = fit_input(row["text"], count, max_input_tokens)
    prefix = build_prompt(fitted, row["options"], pack_of(row["task"]))
    p, conts = split_ids(encode, tokenizer, prefix, [continuation(o) for o in row["options"]])
    return Encoded(
        id=row["id"],
        task=row["task"],
        options=list(row["options"]),
        gold=row["answer"],
        target=target(row),
        prefix=list(p),
        conts=[list(c) for c in conts],
        meta={"truncated": bool(meta.get("truncated"))},
    )


def make_batches(
    lengths: Sequence[int],
    batch_size: int,
    seed: int,
    epoch: int,
    max_tokens: int | None = None,
    window: int = 50,
) -> list[list[int]]:
    """Deterministic batches of row indices for one epoch.

    Shuffle (seeded by seed and epoch), sort windows of `window * batch_size` rows by length so a
    batch pads little, cut into batches of at most `batch_size` rows and at most `max_tokens`
    padded prefix tokens (rows x longest), then shuffle the batch order.
    """
    rng = random.Random(seed * 1_000_003 + epoch)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    batches: list[list[int]] = []
    w = max(1, window * batch_size)
    for start in range(0, len(idx), w):
        chunk = sorted(idx[start : start + w], key=lambda i: lengths[i])
        cur: list[int] = []
        for i in chunk:
            longest = max([lengths[j] for j in cur] + [lengths[i]])
            if cur and (
                len(cur) >= batch_size or (max_tokens and longest * (len(cur) + 1) > max_tokens)
            ):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches
