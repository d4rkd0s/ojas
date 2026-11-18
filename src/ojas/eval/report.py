# SPDX-License-Identifier: CC0-1.0
"""Render docs/EVAL.md from measured eval results (workstream D).

Every number in the file comes from `results` (written by scripts/eval/run_eval.py). The release
bar lists each MISSION.md target with its measured value and a plain verdict per metric; there is
deliberately no single pass/fail.
"""

from __future__ import annotations

from collections.abc import Sequence

ACC_BAND = (0.90, 0.95)  # MISSION.md: accuracy on answered questions, target band 90-95 %
SPEED_MS = 1000.0  # MISSION.md: under 1 second per decision on any machine
# MISSION.md asks "does 0.9 confidence mean right 9 times in 10" without a tolerance. D's reading:
ECE_OK = 0.05  # ECE at or under this reads as "calibrated"
HIGH_CONF_TOL = 0.05  # accuracy of ~0.9-confidence answers within 5 points of their confidence


def pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f} %"


def num(x, digits=3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def ms(x) -> str:
    return "n/a" if x is None else (f"{x:.0f} ms" if x >= 10 else f"{x:.1f} ms")


def table(header: Sequence[str], rows: Sequence[Sequence]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# --- verdicts -----------------------------------------------------------------------------------
def acc_verdict(a) -> str:
    if a is None:
        return "not measured"
    lo, hi = ACC_BAND
    if a < lo:
        return f"below the {lo:.0%}-{hi:.0%} band"
    if a <= hi:
        return "in band"
    return "above the band (good; check the set is not too easy)"


def speed_verdict(p95) -> str:
    if p95 is None:
        return "not measured"
    return "meets (<1 s)" if p95 < SPEED_MS else "misses (>=1 s)"


def calib_verdict(ece, high) -> str:
    if ece is None:
        return "not measured"
    parts = ["ECE within 0.05" if ece <= ECE_OK else "ECE above 0.05"]
    if high and high.get("n"):
        gap = abs(high["accuracy"] - high["mean_conf"])
        parts.append(
            f"~0.9-confidence answers right {pct(high['accuracy'], 0)} "
            f"({'within' if gap <= HIGH_CONF_TOL else 'off by more than'} 5 points)"
        )
    else:
        parts.append("no answers near 0.9 confidence to check")
    return "; ".join(parts)


# --- sections -----------------------------------------------------------------------------------
def primary_runs(results: Sequence[dict]) -> tuple[list[dict], bool]:
    """Runs the release bar reads: trained models, or (fixture/dev) base models if none trained."""
    trained = [r for r in results if r["role"] == "trained"]
    return (trained, True) if trained else ([r for r in results if r["role"] == "base"], False)


def release_bar(results, gold, input_size_note, haiku_note) -> list[str]:
    runs, trained = primary_runs(results)
    lines = ["## Release bar (MISSION.md targets, read together)", ""]
    if not trained:
        lines += [("No trained model was measured, so this reads the **base models** only; it says "
                  "nothing about whether v0.1 meets the bar."), ""]
    rows = []
    for r in runs:
        g = r["tasks"].get("gate")
        if not g:
            continue
        rows.append([f"Accuracy on answered gate questions, {r['label']}", "90-95 %",
                     (f"{pct(g['accuracy_answered'])} of {g['answered_clear']} answered "
                      f"(coverage {pct(g['coverage'])} of {g['n_clear']} clear)"),
                     acc_verdict(g["accuracy_answered"])])
    for r in runs:
        g = r["tasks"].get("gate")
        if not g:
            continue
        rows.append([f"Abstain rate (gate), {r['label']}", "no number set; read with accuracy",
                     (f"{pct(g['abstain_rate'])} overall; {pct(g['ambiguous_abstain_recall'])} of "
                     f"designed-ambiguous items; precision {pct(g['abstain_precision'])}"),
                     "reported (no target to judge against)"])
    for r in runs:
        g = r["tasks"].get("gate")
        if not g:
            continue
        rows.append([f"Calibration (gate), {r['label']}", "0.9 confidence = right 9 in 10",
                     f"ECE {num(g['ece'])}, Brier {num(g['brier'])}",
                     calib_verdict(g["ece"], g["high_conf"])])
    for r in runs:
        lat = r["latency_all"]
        rows.append([f"Speed, {r['tier']}", "< 1 s per decision, any machine",
                     f"p50 {ms(lat['p50_ms'])}, p95 {ms(lat['p95_ms'])}",
                     speed_verdict(lat["p95_ms"])])
    rows.append(["Speed on an SSE-only Celeron", "< 1 s",
                 "only measured when a run on such a CPU is merged in (--merge)",
                 "open"])
    rows.append(["Input size", "measured safe maximum", input_size_note,
                 "see the length table below"])
    rows.append(["Agreement with a Haiku-class baseline", "read alongside accuracy", haiku_note,
                 "not measured" if "not measured" in haiku_note else "reported"])
    ga = gold.get("mean_agree")
    rows.append(["Ground truth", "open teachers agree; never Claude/GPT",
                 (f"{gold['n']} gold items; mean teacher agreement "
                 f"{num(ga, 2) if ga is not None else 'n/a (no teacher fields)'}; "
                 f"min teachers per item {gold.get('min_teachers') or 'n/a'}"),
                 "teacher-agreed" if ga is not None else "not a teacher-labelled set"])
    rows.append(["Go public", "gate meets the bar and the CLI works end to end",
                 "not a metric", "owners' call on all rows above"])
    lines += table(["Target", "MISSION.md", "Measured", "Verdict"], rows)
    lines += ["", (f"Verdict rules: accuracy band {ACC_BAND[0]:.0%}-{ACC_BAND[1]:.0%} on clear "
              "items the model answered; speed uses p95 over every gold item; calibration reads "
              f"ECE <= {ECE_OK} and the accuracy of answers given with 0.85-0.95 confidence "
              f"within {round(HIGH_CONF_TOL * 100)} points of that confidence (MISSION.md gives no tolerance; "
              "these two cut-offs are the eval's reading).")]
    return lines


def side_by_side(results, tasks) -> list[str]:
    lines = ["## Side by side, per task", ""]
    for task in tasks:
        rows = []
        for r in results:
            s = r["tasks"].get(task)
            if not s:
                continue
            rows.append([r["label"], r["role"], num(s["threshold"], 2), pct(s["raw_accuracy"]),
                         pct(s["accuracy_answered"]), pct(s["coverage"]), pct(s["abstain_rate"]),
                         pct(s["ambiguous_abstain_recall"]), pct(s["abstain_precision"]),
                         num(s["ece"]), num(s["brier"]), num(s["aurc"]),
                         ms(s["latency"]["p50_ms"]), ms(s["latency"]["p95_ms"])])
        if not rows:
            continue
        n = next(r["tasks"][task] for r in results if task in r["tasks"])
        lines += [f"### {task} ({n['n_clear']} clear + {n['n_ambiguous']} ambiguous items)", ""]
        lines += table(["model", "role", "threshold", "acc (no abstain)", "acc answered",
                        "coverage", "abstain (all)", "ambiguous abstained", "abstain precision",
                        "ECE", "Brier", "AURC", "p50", "p95"], rows)
        lines.append("")
    return lines


def risk_coverage_section(results, tasks) -> list[str]:
    lines = ["## Risk-coverage (accuracy when answering vs coverage, by threshold)", ""]
    for task in tasks:
        for r in results:
            s = r["tasks"].get(task)
            if not s or r["backend"] == "haiku":
                continue
            rows = [[num(x["threshold"], 2), pct(x["coverage"]), pct(x["accuracy_answered"]),
                     pct(x["ambiguous_abstain_recall"])] for x in s["risk_coverage"]]
            lines += [f"**{task} / {r['label']}**", ""]
            lines += table(["threshold", "coverage", "acc answered", "ambiguous abstained"], rows)
            lines.append("")
    return lines


def reliability_section(results, tasks) -> list[str]:
    lines = ["## Reliability (10 equal-width confidence bins, clear items)", ""]
    for task in tasks:
        for r in results:
            s = r["tasks"].get(task)
            if not s or r["backend"] == "haiku":
                continue
            rows = [[f"{b['lo']:.1f}-{b['hi']:.1f}", b["n"], num(b["conf"]), num(b["acc"])]
                    for b in s["reliability"] if b["n"]]
            lines += [f"**{task} / {r['label']}** (ECE {num(s['ece'])})", ""]
            lines += table(["confidence bin", "n", "mean confidence", "accuracy"], rows)
            lines.append("")
    return lines


def latency_section(results) -> list[str]:
    rows = []
    for r in results:
        lat = r["latency_all"]
        rows.append([r["label"], r["tier"], lat["n"], ms(lat["p50_ms"]), ms(lat["p95_ms"]),
                     ms(lat["mean_ms"]), ms(lat["max_ms"]), f"{r['load_s']:.1f} s"])
    lines = ["## Latency per tier (every gold item, after one warm-up decision)", ""]
    lines += table(["model", "tier", "n", "p50", "p95", "mean", "max", "load"], rows)
    lines += ["", ("Latency is wall time of one full decision (input guard, prompt, option "
              "scoring) as the engine reports it in `Decision.ms`.")]
    return lines


def length_section(results, tasks) -> list[str]:
    lines = ["## Input length buckets (tokens of the caller's text)", ""]
    for task in tasks:
        for r in results:
            s = r["tasks"].get(task)
            if not s or not s["by_length"] or r["backend"] == "haiku":
                continue
            rows = [[b["bucket"], b["n"], pct(b["raw_accuracy"]), pct(b["accuracy_answered"]),
                     pct(b["coverage"]), ms(b["p50_ms"]), ms(b["p95_ms"])] for b in s["by_length"]]
            lines += [f"**{task} / {r['label']}**", ""]
            lines += table(["tokens", "n", "acc (no abstain)", "acc answered", "coverage",
                            "p50", "p95"], rows)
            lines.append("")
    return lines


def render(res: dict) -> str:
    results, gold, meta = res["results"], res["gold"], res["meta"]
    tasks = [t for t in res["tasks"]]
    out: list[str] = ["# Ojas evaluation", ""]
    if meta.get("fixture"):
        out += [("> **FIXTURE RUN, NOT RESULTS.** This file was produced from a tiny hand-written "
                "code fixture (`tests/fixtures/`) to prove the eval pipeline runs end to end. "
                "None of its numbers say anything about Ojas's quality or speed. `make eval` on "
                "the v1 gold set replaces it."), ""]
    if meta.get("limit"):
        out += [f"> Quick sample: at most {meta['limit']} items per task.", ""]
    out += [f"Generated {meta['date']} by `{meta['command']}` (commit {meta.get('commit', '?')}).",
            "",
            f"- Gold set: `{gold['path']}`, {gold['n']} items, sha256 `{gold['sha256'][:16]}...`",
            "- Items per task: " + ", ".join(
                f"{t} {v['n']} ({v['ambiguous']} ambiguous)" for t, v in gold["tasks"].items()),
            "- Hosts: " + "; ".join(
                f"{h.get('system')} {h.get('machine')}, {h.get('cpu')}"
                + (f", {h['gpu']}" if h.get("gpu") else "") for h in meta["hosts"]),
            ("- Thresholds: each model's own (its `ojas.json`, tuned on validation data by "
            "workstream C; engine defaults for base models). Never tuned on this gold set."),
            ""]
    if meta.get("notes"):
        out += ["Not measured in this run:", ""] + [f"- {n}" for n in meta["notes"]] + [""]
    out += release_bar(results, gold, meta.get("input_size_note", "see docs/INPUT_SIZE.md"),
                       meta.get("haiku_note", "not measured: no API key")) + [""]
    out += side_by_side(results, tasks)
    out += latency_section(results) + [""]
    out += risk_coverage_section(results, tasks)
    out += reliability_section(results, tasks)
    out += length_section(results, tasks)
    if res.get("agreement"):
        rows = [[a["label"], a["task"], a["n"], pct(a["agreement"])] for a in res["agreement"]]
        out += ["## Agreement with the Haiku-class baseline", ""]
        out += table(["model", "task", "n", "same answer"], rows) + [""]
    out += ["## Definitions", "",
            ("- *Clear* items have a gold option; *ambiguous* items were built to have none "
            "(gold `Ambiguous Input`), so abstaining is right there."),
            ("- **acc answered**: correct / answered, clear items, at the model's threshold. "
            "**coverage**: answered / clear items. **abstain (all)**: abstentions / all items."),
            ("- **ambiguous abstained**: share of designed-ambiguous items the model abstained "
            "on. **abstain precision**: share of all abstentions that were on ambiguous items."),
            ("- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - "
            "confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean "
            "error rate over every coverage level when answering most-confident first (lower "
            "is better). All three use clear items and no threshold."),
            ("- The Haiku-class baseline, when measured, is scored against the same gold labels "
            "only; its answers are never used as labels, as a judge, or for tuning."), ""]
    return "\n".join(out)
