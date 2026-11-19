# SPDX-License-Identifier: CC0-1.0
"""Writer pass: one open teacher writes artifacts and questions (workstream B).

    python gen.py --jobs gate:0:5600,change-type:0:4000,risk-level:0:4000 \
        --model ~/ojas-data/models/qwen25-7b-awq --name Qwen/Qwen2.5-7B-Instruct-AWQ
    python gen.py parse            # raw writer output -> candidates.jsonl

Resumable: raw output is appended per chunk to raw/<task>.jsonl and finished groups are skipped.
The writer's intended answer is only a proposal; independent answering teachers decide what is kept.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from common import DATA, gpu_budget, append_jsonl, done_ids, log, read_jsonl, write_jsonl
from grid import CHANGE_TYPES, RISK_LEVELS, gate_spec, pack_spec

WRITER_SYSTEM = (
    "You write realistic software-engineering material for a test set. Follow the output format "
    "exactly and write nothing outside the requested tags."
)


def gate_prompt(s: dict) -> str:
    angles = "; ".join(s["angles"])
    amb = ""
    if s["ambig"]:
        amb = (
            "\nAlso write ONE extra question that is deliberately ambiguous because "
            f"{s['ambig_desc']}. Its answer must not be determinable as a clear yes or no. Put it in "
            '<ambiguous reason="one short sentence saying why it is ambiguous">question</ambiguous>.'
        )
    return f"""Create one realistic {s['kind']} from this area: {s['domain']}.
Write it as the raw artifact itself (no markdown headings, no bold, no commentary). Make it concrete: real-looking names, file paths, versions, numbers and timestamps. About {s['lines']} lines (roughly {s['tokens']} tokens).

Then write 6 yes/no questions a developer could ask about this exact artifact:
- exactly 2 questions whose correct answer is yes and 4 whose correct answer is no, in mixed order;
- each must be decidable from what is shown plus general software knowledge, with one clearly correct answer that an expert would not dispute;
- each must depend on specific details in the artifact (particular lines, values, versions, behaviour), not on trivia or on things that are not shown (other files, whether paths exist);
- at most one question may simply look up a value; the others must need technical reasoning about what is shown (what the code or config actually does, whether a constraint or version range is satisfied, what a change breaks or fixes, what an error really means);
- the "no" questions must be plausible: about something a hasty reader could get wrong. A "no" must be proven by what IS shown (a different value, version, behaviour or outcome is visible), never by the mere absence of information;
- one sentence each, ending with "?", never revealing the answer.
Before each answer, write the evidence: quote or point to the exact detail that decides it, then check the answer against it.
Useful angles: {angles}.{amb}

Output format, exactly:
<artifact>
(the artifact)
</artifact>
<q evidence="the deciding detail" answer="yes or no">question</q>
(6 questions in total, one per line)"""


def pack_prompt(s: dict) -> str:
    if s["task"] == "change-type":
        desc = CHANGE_TYPES[s["label"]]
        if s["ambig"]:
            what = f"a change where {s['ambig_desc']}"
        else:
            what = f"a clear-cut {s['label']} change: it {desc}"
        return f"""Write one realistic commit from a project in this area: {s['domain']}.
The commit is {what}.
Give a short, natural commit message (one line, optionally a short body). Do NOT use prefixes like "feat:", "fix:", "docs:", "chore:" and do not name the category. Then the unified diff, about {s['lines']} lines, with real-looking paths and code.

Output format, exactly:
<message>
(commit message)
</message>
<diff>
(unified diff)
</diff>"""
    desc = RISK_LEVELS[s["label"]]
    if s["ambig"]:
        what = f"a change where {s['ambig_desc']}"
    else:
        what = f"a change whose deployment risk is clearly {s['label']}: {desc}"
    return f"""Write one realistic proposed change from a project in this area: {s['domain']}.
Form: {s['kind']}. It is {what}.
About {s['lines']} lines, concrete names, paths and values. Do not state or hint at the risk level in words (no "low risk", "safe", "dangerous", "critical"); the reader must judge it from the content.

Output format, exactly:
<change>
(the change)
</change>"""


def spec_for(task: str, i: int) -> dict:
    return gate_spec(i) if task == "gate" else pack_spec(task, i)


def run_writer(args) -> None:
    from vllm import LLM, SamplingParams

    todo = []
    for job in args.jobs.split(","):
        task, a, b = job.split(":")
        done = done_ids(DATA / "raw" / f"{task}.jsonl", "group")
        specs = [spec_for(task, i) for i in range(int(a), int(b))]
        mine = [s for s in specs if s["group"] not in done]
        log(f"{task}: {len(mine)} groups to write ({len(specs) - len(mine)} done)")
        todo += [(k / max(1, len(mine)), s) for k, s in enumerate(mine)]
    # interleave tasks so an interrupted run still yields every task in proportion
    todo = [s for _, s in sorted(todo, key=lambda x: x[0])]
    if not todo:
        return
    chat_kw = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    util, kv_gb = gpu_budget(args.model, args.gpu_util, args.kv_gb)
    llm = LLM(model=args.model, dtype="half", gpu_memory_utilization=util, kv_cache_memory_bytes=int(kv_gb * 2**30),
              max_num_batched_tokens=4096, max_num_seqs=args.max_seqs,
              max_model_len=4096, enable_prefix_caching=True, seed=0)
    for c in range(0, len(todo), args.chunk):
        if args.deadline and time.time() > args.deadline:
            log(f"deadline reached; stopping with {len(todo) - c} groups unwritten")
            break
        chunk = todo[c:c + args.chunk]
        t0 = time.time()
        convs = [[{"role": "system", "content": WRITER_SYSTEM},
                  {"role": "user", "content": gate_prompt(s) if s["task"] == "gate" else pack_prompt(s)}]
                 for s in chunk]
        # temperature only: top_p sampling falls back to slow Triton kernels on the T4 (-30 % tok/s)
        params = [SamplingParams(temperature=0.75, max_tokens=s["max_tokens"],
                                 seed=int(s["group"][1:]) * 7 + 1) for s in chunk]
        outs = llm.chat(convs, params, use_tqdm=False, **chat_kw)
        rows, ntok = [], 0
        for s, o in zip(chunk, outs):
            g = o.outputs[0]
            ntok += len(g.token_ids)
            rows.append({"group": s["group"], "spec": s, "raw": g.text, "finish": g.finish_reason,
                         "writer": args.name})
        for task in {r["spec"]["task"] for r in rows}:
            append_jsonl(DATA / "raw" / f"{task}.jsonl", [r for r in rows if r["spec"]["task"] == task])
        dt = time.time() - t0
        log(f"chunk {c // args.chunk}: {len(chunk)} groups, {ntok} tok, {dt:.0f}s, {ntok / dt:.0f} tok/s")


# ---------------------------------------------------------------- parse

TAG = r"<{t}>\s*(.*?)\s*</{t}>"
Q_RE = re.compile(r'<q\s+(?:evidence="(.*?)"\s+)?answer="?\s*(yes|no)\s*"?\s*>\s*(.*?)\s*</q>', re.S | re.I)
AMB_RE = re.compile(r'<ambiguous reason="(.*?)">\s*(.*?)\s*</ambiguous>', re.S | re.I)
FENCE = re.compile(r"^```[\w+-]*\n(.*?)\n?```$", re.S)
PREFIX = re.compile(r"^\s*(feat|fix|docs|chore|refactor|perf|test|tests|build|ci|style|security|sec)(\(.*?\))?!?:", re.I)
RISK_WORDS = re.compile(r"\b(low|medium|high)[- ]risk\b|\brisk(y| level)\b", re.I)


def tag(text: str, t: str) -> str | None:
    m = re.search(TAG.format(t=t), text, re.S)
    if not m:
        return None
    body = m.group(1).strip("\n")
    f = FENCE.match(body.strip())
    return (f.group(1) if f else body).strip("\n")


def parse_gate(r: dict) -> list[dict]:
    s = r["spec"]
    art = tag(r["raw"], "artifact")
    if not art or len(art) < 40 or r["finish"] != "stop":
        return []
    out = []
    qs = Q_RE.findall(r["raw"])
    seen = set()
    for k, (_evidence, ans, q) in enumerate(qs[:6]):
        q = " ".join(q.split()).rstrip("]) ")
        if not q.endswith("?") or len(q) < 15 or q.lower() in seen:
            continue
        seen.add(q.lower())
        out.append({"q": q, "intended": ans.lower(), "ambiguous": False, "reason": None, "n": k})
    if s["ambig"]:
        m = AMB_RE.search(r["raw"])
        if m:
            q = " ".join(m.group(2).split()).rstrip("]) ")
            if q.endswith("?") and q.lower() not in seen:
                out.append({"q": q, "intended": None, "ambiguous": True,
                            "reason": f"{s['ambig']}: {' '.join(m.group(1).split())}", "n": 9})
    items = []
    for x in out:
        text = f"{x['q']}\n\n{art}" if s["q_first"] else f"{art}\n\n{x['q']}"
        items.append({
            "id": f"{s['group']}-{x['n']}", "group": s["group"], "task": "gate", "cell": s["cell"],
            "split": s["split"], "domain": s["domain"], "kind": s["kind"], "context": art,
            "question": x["q"], "text": text, "options": ["yes", "no"], "intended": x["intended"],
            "designed_ambiguous": x["ambiguous"], "reason": x["reason"], "writer": r["writer"],
        })
    return items


def parse_pack(r: dict) -> list[dict]:
    s = r["spec"]
    if r["finish"] != "stop":
        return []
    if s["task"] == "change-type":
        msg, diff = tag(r["raw"], "message"), tag(r["raw"], "diff")
        if not msg or not diff or len(diff) < 40 or PREFIX.match(msg):
            return []
        text = f"{msg.strip()}\n\n{diff}"
        opts = list(CHANGE_TYPES)
    else:
        ch = tag(r["raw"], "change")
        if not ch or len(ch) < 40 or RISK_WORDS.search(ch):
            return []
        text = ch
        opts = list(RISK_LEVELS)
    return [{
        "id": f"{s['group']}-0", "group": s["group"], "task": s["task"], "cell": s["cell"],
        "split": s["split"], "domain": s["domain"], "kind": s["kind"], "context": text, "question": None,
        "text": text, "options": opts, "intended": None if s["ambig"] else s["label"],
        "designed_ambiguous": bool(s["ambig"]), "reason": f"mixed: {s['ambig_desc']}" if s["ambig"] else None,
        "writer": r["writer"],
    }]


def parse_all() -> None:
    items, stats = [], {}
    for task in ("gate", "change-type", "risk-level"):
        raws = read_jsonl(DATA / "raw" / f"{task}.jsonl")
        n = 0
        seen = set()
        for r in raws:
            if r["group"] in seen:
                continue
            seen.add(r["group"])
            got = parse_gate(r) if task == "gate" else parse_pack(r)
            n += len(got)
            items += got
        stats[task] = {"groups": len(seen), "candidates": n}
    write_jsonl(DATA / "candidates.jsonl", items)
    log("parsed", stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="write", choices=["write", "parse"])
    ap.add_argument("--jobs", default="gate:0:100", help="comma list of task:start:end")
    ap.add_argument("--model", default=str(Path.home() / "ojas-data/models/qwen25-7b-awq"))
    ap.add_argument("--name", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--deadline", type=float, default=0, help="unix time; stop starting new chunks after it")
    ap.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=False (Qwen3)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--gpu-util", type=float, default=0.0, help="0 = fit to free memory")
    ap.add_argument("--kv-gb", type=float, default=0.0, help="fixed KV cache size; the GPU is shared")
    ap.add_argument("--max-seqs", type=int, default=96)
    args = ap.parse_args()
    if args.cmd == "parse":
        parse_all()
    else:
        run_writer(args)


if __name__ == "__main__":
    main()
