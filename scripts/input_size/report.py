# SPDX-License-Identifier: CC0-1.0
"""Render scripts/input_size/results/*.json as Markdown tables (pasted into docs/INPUT_SIZE.md).

  python scripts/input_size/report.py [results_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _len(n: int) -> str:
    return {8184: "8k"}.get(n, f"{n // 1024}k" if n >= 1024 else str(n))


def load(d: Path) -> list[dict]:
    """Load result files; files with the same mode and label are merged by length, and a
    successful row replaces an error row (fill-in runs, e.g. an 8k rerun after a GPU OOM)."""
    merged: dict[tuple, dict] = {}
    for p in sorted(d.glob("*.json")):
        doc = json.loads(p.read_text())
        doc["_file"] = p.name
        key = (doc["mode"], doc.get("label") or p.name, doc["args"].get("probe", "yesno"))
        if key not in merged:
            merged[key] = doc
            continue
        base = merged[key]
        rows = {r["length"]: r for r in base["results"]}
        for r in doc["results"]:
            old = rows.get(r["length"])
            n_old = 0 if old is None or "error" in old else old.get("overall", {}).get("n", 0)
            n_new = 0 if "error" in r else r.get("overall", {}).get("n", 1)
            if old is None or n_new > n_old:
                rows[r["length"]] = r
        base["results"] = [rows[k] for k in sorted(rows)]
        base["_file"] += f" + {p.name}"
    return list(merged.values())


def latency_table(docs: list[dict]) -> str:
    lat = [d for d in docs if d["mode"] == "latency"]
    lengths = sorted({r["length"] for d in lat for r in d["results"]})
    head = "| Tier | " + " | ".join(_len(n) for n in lengths) + " |"
    lines = [head, "|---|" + "---:|" * len(lengths)]
    for d in lat:
        by = {r["length"]: r for r in d["results"]}
        cells = []
        for n in lengths:
            r = by.get(n)
            if r is None:
                cells.append("—")
            elif "error" in r:
                cells.append("OOM" if "memory" in r["error"] else "err")
            else:
                ms = r["median_ms"]
                txt = f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"
                cells.append(f"**{txt}**" if ms > 1000 else txt)
        lines.append(f"| {d.get('label') or d['_file']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def prefill_table(docs: list[dict]) -> str:
    lat = [d for d in docs if d["mode"] == "latency"]
    lines = ["| Tier | prefill tok/s @512 | @2k | option scoring ms | peak mem MB | load avg at start |",
             "|---|---:|---:|---:|---:|---|"]
    for d in lat:
        by = {r["length"]: r for r in d["results"] if "error" not in r}
        t5 = by.get(512, {}).get("tok_per_s")
        t2 = by.get(2048, {}).get("tok_per_s")
        opt = by.get(512, {}).get("options_ms")
        mem = max((r.get("peak_mem_mb", 0) for r in by.values()), default=0)
        la = d["host"].get("loadavg_at_start", ["?"])[0]
        lines.append(f"| {d.get('label') or d['_file']} | {t5 and f'{t5:,.0f}' or '—'} | "
                     f"{t2 and f'{t2:,.0f}' or '—'} | {opt and f'{opt:.0f}' or '—'} | "
                     f"{mem:,.0f} | {la} |")
    return "\n".join(lines)


def max_under(docs: list[dict], budget_ms: float = 1000) -> str:
    lines = ["| Tier | longest measured input under 1 s |", "|---|---:|"]
    for d in [d for d in docs if d["mode"] == "latency"]:
        ok = [r["length"] for r in d["results"] if "error" not in r and r["median_ms"] <= budget_ms]
        lines.append(f"| {d.get('label') or d['_file']} | {_len(max(ok)) if ok else 'none'} |")
    return "\n".join(lines)


def accuracy_table(docs: list[dict]) -> str:
    out = []
    for d in [d for d in docs if d["mode"] == "accuracy"
              and not d.get("label", "").startswith("CPU GGUF")]:  # those feed quant_agreement
        out.append(f"**{d.get('label') or d['_file']}** (n per length = {d['args']['n']}, "
                   f"threshold {d['args'].get('threshold')})\n")
        out.append("| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | "
                   "acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |")
        out.append("|---|---:|---:|---:|---:|---:|---|---|---:|")
        for r in d["results"]:
            if "error" in r:
                out.append(f"| {_len(r['length'])} | error: {r['error'][:60]} |||||||")
                continue
            o = r["overall"]
            dep = " / ".join(f"{r['by_depth'][k]['accuracy']:.2f}" for k in sorted(r["by_depth"]))
            kd = " / ".join(f"{r['by_kind'][k]['accuracy']:.2f}"
                            for k in ("config", "log", "diff") if k in r["by_kind"]) or "—"
            yr = "—" if o.get("yes_rate") is None else f"{o['yes_rate']:.2f}"
            auc = "—" if o.get("auc_yes") is None else f"{o['auc_yes']:.3f}"
            out.append(f"| {_len(r['length'])} | {o['accuracy']:.3f} | {yr} | "
                       f"{auc} | {o['mean_p_correct']:.3f} | "
                       f"{o['brier']:.3f} | {dep} | {kd} | {r['median_ms']:.0f} |")
        out.append("")
    return "\n".join(out)


def quant_agreement(docs: list[dict]) -> str:
    """Per-item agreement of each CPU GGUF run with the T4 fp16 run on the same probe items."""
    ref = {}
    for d in docs:
        if d["mode"] == "accuracy" and d.get("label", "").startswith("T4 MLX fp16") \
                and d["args"].get("probe", "yesno") == "yesno":
            tier = d["label"].split()[-1]
            for r in d["results"]:
                for it in r.get("items", []):
                    ref[(tier, r["length"], it["id"])] = it
    lines = [("| GGUF run | length | items | same top answer as fp16 | mean abs diff p(yes) | "
              "max abs diff p(yes) |"), "|---|---:|---:|---:|---:|---:|"]
    for d in docs:
        if d["mode"] != "accuracy" or not d.get("label", "").startswith("CPU GGUF"):
            continue
        tier = d["label"].split()[2]
        for r in d["results"]:
            pairs = [(it, ref[(tier, r["length"], it["id"])]) for it in r.get("items", [])
                     if (tier, r["length"], it["id"]) in ref]
            if not pairs:
                continue
            diffs = [abs(a["probs"]["yes"] - b["probs"]["yes"]) for a, b in pairs]
            same = sum(a["pred"] == b["pred"] for a, b in pairs) / len(pairs)
            lines.append(f"| {d['label']} | {_len(r['length'])} | {len(pairs)} | {same:.2f} | "
                         f"{sum(diffs) / len(diffs):.3f} | {max(diffs):.3f} |")
    return "\n".join(lines)


def main() -> int:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    docs = load(d)
    print("## Latency (median of reps, prompt + 2 options)\n")
    print(latency_table(docs), "\n")
    print(prefill_table(docs), "\n")
    print(max_under(docs), "\n")
    print("## Accuracy versus length\n")
    print(accuracy_table(docs))
    print("## Quantisation agreement with fp16\n")
    print(quant_agreement(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
