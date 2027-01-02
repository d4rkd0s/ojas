# SPDX-License-Identifier: CC0-1.0
"""Turn an Ojas dataset (train.jsonl / val.jsonl rows) into Soup training rows.

    python scripts/soup/make_data.py --data data/v1.2.1 --out data/v1.2.1/soup [--objective sft]

--objective sft (round 1's third parity run): one chat row per item, the answer as the assistant turn,
for Soup's `task: sft` (the only task Soup fine-tunes in full, `lora.r: 0`). Soup trains the answer
tokens only (`data.train_on_responses_only`, on by default), which is train_gate.py's cross-entropy over
the whole vocabulary instead of over the options. An Ambiguous Input item becomes one row per option,
so the loss is lowest when the options are equally likely: the uniform soft target, in SFT form.

--objective pairs (default; the first two parity runs):

Ojas trains with cross-entropy over the answer options. In Soup that objective is closest to a
preference loss (ORPO by default: likelihood of the right option plus a push away from each wrong
one, no reference model, and it works with layer streaming). Each row becomes:
  - a clear row: one pair per wrong option, chosen = the answer, rejected = that option;
  - an Ambiguous Input row: every ordered pair of options, so the contrasts cancel and the model
    learns to stay unsure, as the uniform soft target does in train_gate.py.
The prompt is the exact system and user turn the engine serves (ojas.prompt), as a message list,
so Soup's chat template renders the same text the engine scores. check_template() proves it.
Writes <out>/train.jsonl, <out>/val.jsonl and <out>/manifest.json (row counts, source sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "train")]

import tdata  # noqa: E402
from ojas.engine import fit_input  # noqa: E402
from ojas.prompt import build_prompt, continuation, system_text  # noqa: E402

AMBIGUOUS = "Ambiguous Input"


def pairs(row: dict, text: str | None = None) -> list[dict]:
    """`text`: the row text already cut by the engine's input guard (default: the raw text)."""
    task = row["task"]
    opts = tdata.task_options(task, row)
    prompt = [{"role": "system", "content": system_text(opts, tdata.pack_of(task))},
              {"role": "user", "content": (row["text"] if text is None else text).strip()}]
    if row["answer"] == AMBIGUOUS:
        combos = list(permutations(opts, 2))
    else:
        combos = [(row["answer"], o) for o in opts if o != row["answer"]]
    return [{"prompt": prompt, "chosen": [{"role": "assistant", "content": c}],
             "rejected": [{"role": "assistant", "content": r}], "ids": row["id"]}
            for c, r in combos]


def sft_rows(row: dict, text: str | None = None) -> list[dict]:
    """Chat rows for Soup SFT (chatml format): one per answer, one per option for Ambiguous Input."""
    task = row["task"]
    opts = tdata.task_options(task, row)
    prompt = [{"role": "system", "content": system_text(opts, tdata.pack_of(task))},
              {"role": "user", "content": (row["text"] if text is None else text).strip()}]
    answers = list(opts) if row["answer"] == AMBIGUOUS else [row["answer"]]
    return [{"messages": prompt + [{"role": "assistant", "content": a}], "ids": row["id"]} for a in answers]


def check_template(tokenizer_dir: str, rows: list[dict]) -> None:
    """The chat template must render the engine's prompt exactly, then the option."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    for row in rows:
        p = pairs(row)[0]
        got = tok.apply_chat_template(p["prompt"] + p["chosen"], tokenize=False)
        task = row["task"]
        want = build_prompt(row["text"], tdata.task_options(task, row), tdata.pack_of(task)) \
            + continuation(p["chosen"][0]["content"])
        if not got.startswith(want):
            raise SystemExit(f"chat template differs from the engine prompt on {row['id']}:\n"
                             f"engine: {want[-200:]!r}\ntemplate: {got[-200:]!r}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dir with train.jsonl and val.jsonl")
    ap.add_argument("--out", type=Path, help="default <data>/soup")
    ap.add_argument("--limit", type=int, default=0, help="first N rows of each split (smoke tests)")
    ap.add_argument("--objective", choices=("pairs", "sft"), default="pairs",
                    help="pairs: preference pairs for orpo/simpo (format dpo); sft: chat rows (format chatml)")
    ap.add_argument("--check-tokenizer", help="HF id or dir: prove the chat template matches the engine")
    ap.add_argument("--tokenizer", help="HF id or dir that counts tokens for --max-input-tokens "
                    "(default: --check-tokenizer)")
    ap.add_argument("--max-input-tokens", type=int, default=470,
                    help="cut each input as the engine's input guard does (470 = v1.2.1); 0 = no cut")
    a = ap.parse_args(argv)
    fit = None
    if a.max_input_tokens:
        tok_id = a.tokenizer or a.check_tokenizer
        if not tok_id:
            raise SystemExit("--max-input-tokens needs --tokenizer or --check-tokenizer (or pass 0)")
        from transformers import AutoTokenizer

        _tok = AutoTokenizer.from_pretrained(tok_id)
        count = lambda t: len(_tok.encode(t, add_special_tokens=False))  # noqa: E731
        fit = lambda t: fit_input(t, count, a.max_input_tokens)  # noqa: E731
    out = a.out or a.data / "soup"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"objective": {"pairs": "preference pairs (chosen = answer)",
                              "sft": "sft chat rows (assistant = answer; one per option if ambiguous)"}[a.objective]
                + "; see scripts/soup/make_data.py"}
    make = sft_rows if a.objective == "sft" else pairs
    for split in ("train", "val"):
        src = a.data / f"{split}.jsonl"
        rows = tdata.read_jsonl(src)
        rows = rows[: a.limit] if a.limit else rows
        if a.check_tokenizer and split == "train":
            by_task = {}
            for r in rows:
                by_task.setdefault((r["task"], r["answer"] == AMBIGUOUS), r)
            check_template(a.check_tokenizer, list(by_task.values()))
        n = cut = 0
        with (out / f"{split}.jsonl").open("w") as f:
            for r in rows:
                text = None
                if fit:
                    text, meta = fit(r["text"])
                    cut += bool(meta.get("truncated"))
                for p in make(r, text):
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
                    n += 1
        manifest[split] = {"source": str(src), "source_sha256": sha256(src), "rows": len(rows), "pairs": n,
                           "max_input_tokens": a.max_input_tokens, "truncated_rows": cut}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
