# SPDX-License-Identifier: CC0-1.0
"""Programmatically labelled yes/no probe for the input-size study (workstream A).

Every item is generated here from templates and random names, so the label is known by
construction (no teacher, no model output) and the data is CC0. One decisive fact sits in packed
technical context (a config, a log, or a diff); realistic distractor lines of the same kind pad the
context to a target token length, with the decisive fact placed at a chosen depth.

The same padding machinery also takes gate items in the v0.1 contract schema (JSONL with "text",
"answer") so pass 2 can rerun the study on real gate data with the trained model.

Item dict (contract-compatible plus probe fields):
  {"id", "task": "gate", "text", "options": ["yes","no"], "answer", "ambiguous": false,
   "kind", "source": "probe-v1", "depth", "target_tokens", "prompt_tokens"}
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ojas.prompt import GATE_OPTIONS, build_prompt

KINDS = ("config", "log", "diff")
DEPTHS = (0.1, 0.5, 0.9)

_WORDS = ["cache", "auth", "billing", "search", "ingest", "export", "router", "mailer", "scheduler", "ledger", "profile", "session", "upload", "thumbnail", "payment", "invoice", "report", "metrics", "gateway", "queue", "worker", "indexer", "notifier", "archive", "backup", "sync", "audit", "tenant", "catalog", "pricing", "checkout", "inventory", "shipping", "review"]
_SUFFIX = ["timeout", "retries", "pool_size", "max_connections", "ttl_seconds", "batch_size", "port", "workers", "buffer_kb"]
_SERVICES = [f"{w}-svc" for w in _WORDS]
_EVENTS_ERR = (
    "connection refused by upstream", "disk quota exceeded on /var/data", "TLS handshake failed",
    "deadlock detected, transaction rolled back", "out of memory while allocating buffer",
    "certificate expired", "schema validation failed for payload", "upstream returned HTTP 503",
)
_EVENTS_INFO = (
    "request completed in {n} ms", "cache warmed with {n} keys", "health check ok",
    "rotated log file", "flushed {n} records", "accepted connection from 10.0.{n}.4",
    "job finished, {n} rows processed", "config reloaded",
)


def _ident(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}_{rng.choice(_SUFFIX)}"


def _func(rng: random.Random) -> str:
    verb = rng.choice(["load", "save", "parse", "render", "fetch", "build", "apply", "merge", "validate", "resolve", "encode"])
    return f"{verb}_{rng.choice(_WORDS)}"


def _ts(rng: random.Random) -> str:
    return f"2026-11-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:" \
           f"{rng.randint(0, 59):02d}Z"


# ---------------------------------------------------------------- distractor line generators

def config_line(rng: random.Random, avoid: str = "") -> str:
    while True:
        key = _ident(rng)
        if key != avoid:
            break
    val = rng.choice([str(rng.randint(1, 5000)), rng.choice(["true", "false"]),
                      f'"{rng.choice(_WORDS)}"', f"{rng.randint(1, 60)}s"])
    return f"{key}: {val}"


def log_line(rng: random.Random, avoid_service: str = "") -> str:
    svc = rng.choice([s for s in _SERVICES if s != avoid_service])
    level = rng.choices(["INFO", "DEBUG", "WARN", "ERROR"], [6, 3, 2, 1])[0]
    if level == "ERROR":
        msg = rng.choice(_EVENTS_ERR)
    else:
        msg = rng.choice(_EVENTS_INFO).format(n=rng.randint(2, 999))
    return f"{_ts(rng)} {level:<5} [{svc}] {msg}"


def diff_block(rng: random.Random, avoid_func: str = "") -> list[str]:
    """A small hunk touching some other function: body edits, additions or deletions."""
    while True:
        fn = _func(rng)
        if fn != avoid_func:
            break
    path = f"src/{rng.choice(_WORDS)}/{rng.choice(_WORDS)}.py"
    a, b = rng.randint(10, 400), rng.randint(2, 6)
    var = rng.choice(_WORDS)
    style = rng.choice(["edit", "add", "delete"])
    head = [f"--- a/{path}", f"+++ b/{path}", f"@@ -{a},{b} +{a},{b} @@"]
    if style == "edit":
        body = [f" def {fn}({var}):", f"-    return {var}.get('{rng.choice(_WORDS)}')",
                f"+    return {var}.get('{rng.choice(_WORDS)}', None)"]
    elif style == "add":
        body = [f"+def {fn}({var}):", f"+    return {rng.randint(0, 9)}"]
    else:
        body = [f"-def {fn}({var}):", f"-    return {var}"]
    return head + body


# ---------------------------------------------------------------- probe items

@dataclass
class Core:
    kind: str
    question: str
    fact: list[str]  # decisive line(s), kept together
    answer: str
    avoid: str  # identifier the distractors must not reuse
    header: str  # first line of context (e.g. "config.yaml:")


def make_core(kind: str, answer: str, rng: random.Random) -> Core:
    yes = answer == "yes"
    if kind == "config":
        key = _ident(rng)
        val = rng.randint(10, 900)
        if rng.random() < 0.5:
            asked = val if yes else val + rng.choice([-7, 3, 11, 50])
            q = f"In this config, is `{key}` set to {asked}?"
        else:
            t = val - rng.randint(1, 9) if yes else val + rng.randint(1, 9)
            q = f"In this config, is `{key}` greater than {t}?"
        return Core(kind, q, [f"{key}: {val}"], answer, key, "# service.yaml")
    if kind == "log":
        svc = rng.choice(_SERVICES)
        if yes:
            fact = f"{_ts(rng)} ERROR [{svc}] {rng.choice(_EVENTS_ERR)}"
        else:
            fact = f"{_ts(rng)} WARN  [{svc}] {rng.choice(_EVENTS_ERR)} (retrying)"
        q = f"Does this log contain an ERROR-level line from `{svc}`?"
        return Core(kind, q, [fact], answer, svc, "$ journalctl -o short-iso")
    if kind == "diff":
        fn = _func(rng)
        path = f"src/{rng.choice(_WORDS)}/api.py"
        a = rng.randint(10, 400)
        if yes:
            body = [f"-def {fn}(request, *, strict=False):", "-    \"\"\"Public entry point.\"\"\"",
                    "-    return _impl(request, strict)"]
        else:
            body = [f" def {fn}(request, *, strict=False):", "     \"\"\"Public entry point.\"\"\"",
                    "-    return _impl(request, strict)", "+    return _impl(request, strict=strict)"]
        fact = [f"--- a/{path}", f"+++ b/{path}", f"@@ -{a},4 +{a},{4 if not yes else 0} @@"] + body
        q = f"Does this diff delete the function `{fn}`?"
        return Core(kind, q, fact, answer, fn, f"diff --git a/{path} b/{path}")
    raise ValueError(kind)


def distractor_units(kind: str, avoid: str, rng: random.Random) -> Callable[[], list[str]]:
    if kind == "config":
        return lambda: [config_line(rng, avoid)]
    if kind == "log":
        return lambda: [log_line(rng, avoid)]
    if kind == "diff":
        return lambda: diff_block(rng, avoid)
    if kind == "config-text":  # config lines whose values are never numbers (lookup probe)
        # `avoid` is a comma-separated set of keys (the asked key and its decoys) that padding must
        # never reuse; a padding line repeating the asked key would change its YAML value.
        banned = {k for k in avoid.split(",") if k}

        def text_line() -> list[str]:
            while True:
                key = _ident(rng)
                if key not in banned:
                    break
            return [f"{key}: " + rng.choice(['true', 'false', f'"{rng.choice(_WORDS)}"',
                                             f'"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}"'])]
        return text_line
    # generic padding for caller-supplied gate items: mixed technical context
    return lambda: rng.choice([lambda: [config_line(rng)], lambda: [log_line(rng)],
                               lambda: diff_block(rng)])()


def assemble(question: str, header: str, before: Sequence[str], fact: Sequence[str],
             after: Sequence[str]) -> str:
    ctx = "\n".join([header, *before, *fact, *after])
    return f"{question}\n\n{ctx}"


def pad_to_length(question: str, header: str, fact: list[str], kind: str, avoid: str,
                  target: int, depth: float, count_tokens: Callable[[str], int],
                  rng: random.Random, options: Sequence[str] = GATE_OPTIONS) -> tuple[str, int]:
    """Add distractor units around `fact` until the full prompt has ~`target` tokens.

    `target` counts the whole served prompt (build_prompt: system + user + assistant header).
    The fact sits after `depth` of the distractor units. Returns (text, prompt_tokens); the
    result never exceeds `target` and is within one distractor unit of it.
    """
    gen = distractor_units(kind, avoid, rng)
    units: list[list[str]] = []

    def total(us: list[list[str]]) -> int:
        k = round(depth * len(us))
        before = [ln for u in us[:k] for ln in u]
        after = [ln for u in us[k:] for ln in u]
        return count_tokens(build_prompt(assemble(question, header, before, fact, after), options))

    base = total(units)
    if base > target:
        return assemble(question, header, [], fact, []), base
    # Estimate tokens per unit from a sample, then fill in big steps and refine exactly.
    sample = [gen() for _ in range(32)]
    per_unit = max(1.0, (total(sample) - base) / len(sample))
    units = sample
    while True:
        cur = total(units)
        if cur > target:
            break
        need = int((target - cur) / per_unit)
        if need <= 1:
            units.append(gen())
            continue
        units.extend(gen() for _ in range(max(1, int(need * 0.9))))
    while units and total(units) > target:
        units.pop()
    k = round(depth * len(units))
    before = [ln for u in units[:k] for ln in u]
    after = [ln for u in units[k:] for ln in u]
    text = assemble(question, header, before, fact, after)
    return text, count_tokens(build_prompt(text, options))


def probe_items(n: int, target: int, count_tokens: Callable[[str], int], seed: int = 0,
                kinds: Sequence[str] = KINDS, depths: Sequence[float] = DEPTHS) -> list[dict]:
    """`n` balanced items (kind x depth x answer cycle) padded to `target` prompt tokens.

    The seed fixes the decisive facts independent of `target`, so item i asks the same question at
    every length; only the padding changes.
    """
    items = []
    grid = [(k, d, a) for k in kinds for d in depths for a in ("yes", "no")]
    for i in range(n):
        kind, depth, ans = grid[i % len(grid)]
        rng = random.Random(f"{seed}-{i}")
        core = make_core(kind, ans, rng)
        pad_rng = random.Random(f"{seed}-{i}-pad")
        text, ntok = pad_to_length(core.question, core.header, core.fact, kind, core.avoid,
                                   target, depth, count_tokens, pad_rng)
        items.append({
            "id": f"probe-{seed}-{i}", "task": "gate", "text": text, "options": list(GATE_OPTIONS),
            "answer": ans, "ambiguous": False, "kind": kind, "source": "probe-v1",
            "depth": depth, "target_tokens": target, "prompt_tokens": ntok,
        })
    return items


# ---------------------------------------------------------------- lookup probe (4-way retrieval)

def lookup_items(n: int, target: int, count_tokens: Callable[[str], int], seed: int = 0,
                 depths: Sequence[float] = DEPTHS) -> list[dict]:
    """4-way retrieval: "What is `key` set to?" with the true value and three decoy values that
    also sit in the same config (as values of other keys, at random depths).

    Base models can answer this by copying, so unlike the yes/no gate it shows how input length
    and fact depth degrade finding the fact before any training. Chance is 0.25.
    """
    items = []
    for i in range(n):
        depth = depths[i % len(depths)]
        rng = random.Random(f"lookup-{seed}-{i}")
        vals = rng.sample(range(100, 1000), 4)
        key = _ident(rng)
        decoy_keys = []
        while len(decoy_keys) < 3:
            k = _ident(rng)
            if k != key and k not in decoy_keys:
                decoy_keys.append(k)
        options = [str(v) for v in vals]
        rng.shuffle(options)
        q = f"In this config, what is `{key}` set to?"
        pad_rng = random.Random(f"lookup-{seed}-{i}-pad")
        # numeric-free padding so the only 3-digit values in play are the four options
        text, _ = pad_to_length(q, "# service.yaml", [f"{key}: {vals[0]}"], "config-text",
                                ",".join([key, *decoy_keys]), max(target - 40, 0), depth,
                                count_tokens, pad_rng, options)
        lines = text.split("\n")
        fact_at = lines.index(f"{key}: {vals[0]}")
        body = list(range(3, len(lines)))
        for k, v in zip(decoy_keys, vals[1:]):
            pos = rng.choice([b for b in body if abs(b - fact_at) > 2] or body)
            lines.insert(pos, f"{k}: {v}")
            fact_at += pos <= fact_at
            body = list(range(3, len(lines)))
        text = "\n".join(lines)
        items.append({
            "id": f"lookup-{seed}-{i}", "task": "lookup", "text": text, "options": options,
            "answer": str(vals[0]), "ambiguous": False, "kind": "lookup", "source": "probe-v1",
            "depth": depth, "target_tokens": target,
            "prompt_tokens": count_tokens(build_prompt(text, options)),
        })
    return items


# ---------------------------------------------------------------- caller-supplied gate items

def split_question(text: str) -> tuple[str, list[str]]:
    """Gate item text -> (question line(s), context lines). The question is the first paragraph."""
    text = text.strip()
    if "\n\n" in text:
        q, ctx = text.split("\n\n", 1)
    else:
        lines = text.splitlines()
        q, ctx = lines[0], "\n".join(lines[1:])
    return q, ctx.splitlines()


def pad_gate_items(rows: Sequence[dict], target: int, count_tokens: Callable[[str], int],
                   seed: int = 0, depths: Sequence[float] = DEPTHS) -> list[dict]:
    """Pad contract-schema gate rows with generic technical distractors to `target` tokens.

    The item's own context is kept intact as the "fact" block, placed at each depth in turn.
    Rows longer than `target` already are kept unpadded and marked `over_target`.
    """
    out = []
    for i, row in enumerate(rows):
        depth = depths[i % len(depths)]
        q, ctx = split_question(row["text"])
        opts = row.get("options") or list(GATE_OPTIONS)
        rng = random.Random(f"{seed}-{row.get('id', i)}-pad")
        text, ntok = pad_to_length(q, "Context:", ctx, "mixed", "", target, depth, count_tokens,
                                   rng, opts)
        new = dict(row)
        new.update(text=text, depth=depth, target_tokens=target, prompt_tokens=ntok,
                   over_target=ntok > target)
        out.append(new)
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _cli() -> None:  # pragma: no cover - convenience preview
    import argparse
    p = argparse.ArgumentParser(description="Preview probe items (word-count tokenizer).")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--target", type=int, default=256)
    a = p.parse_args()
    for it in probe_items(a.n, a.target, lambda s: len(s.split()) * 2):
        print(json.dumps({k: it[k] for k in ("id", "kind", "depth", "answer", "prompt_tokens")}))
        print(it["text"][:600], "\n---")


if __name__ == "__main__":
    _cli()
