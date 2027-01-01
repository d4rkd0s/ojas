# SPDX-License-Identifier: CC0-1.0
"""Draw the README progress chart: mini's accuracy on the fixed gold sets, version by version.

    python scripts/release/progress_chart.py            # rewrite docs/progress/*
    python scripts/release/progress_chart.py --check    # exit 1 if the files are out of date

Reads docs/progress/versions.json (one entry per version, with its date) and the per-set eval reports
docs/eval/<version>/EVAL.<set>.md, taking each model's gate "acc (no abstain)": right answers on every
clear yes/no question, with no credit for abstaining. That is the one number that means the same thing
for every version (accuracy "when it answers" depends on how much each version answers).

Writes docs/progress/progress-light.svg and progress-dark.svg (the README shows them with <picture>)
and docs/progress/PROGRESS.md (the same numbers as a table, and each version's average gain).
Run it on every release (CLAUDE.md). Colours: the dataviz reference palette, slots 1 to 5, validated on
GitHub's light (#ffffff) and dark (#0d1117) surfaces; every line carries a direct label.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "progress"
SETS = [  # the fixed yardsticks, in legend order
    ("v1test", "v1 test", "real-world questions"),
    ("v11test", "v1.1 test", "program-checked"),
    ("v11probe", "v1.1 probe", "unseen formats"),
    ("v12test", "v1.2 test", "program-checked"),
    ("v12probe", "v1.2 probe", "unseen formats"),
]
FILE_SET = {"probe": "v11probe"}  # docs/eval/v1.1 named its probe report EVAL.probe.md
THEME = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6", "axis": "#bdbdbd",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]},
    "dark": {"surface": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#262c36", "axis": "#4a515c",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]},
}


def read_evals() -> dict[tuple[str, str], float]:
    """{(model label, set): acc no-abstain %} from every docs/eval/*/EVAL.<set>.md gate table.
    A model's own version folder wins over a later re-run of it."""
    out: dict[tuple[str, str], tuple[float, int]] = {}
    for f in sorted((ROOT / "docs" / "eval").glob("*/EVAL.*.md")):
        st = f.stem.split(".", 1)[1]
        st = FILE_SET.get(st, st)
        if st not in {s for s, _, _ in SETS}:
            continue
        txt = f.read_text()
        if "### gate" not in txt:
            continue
        rows = txt.split("### gate", 1)[1].split("\n### ", 1)[0].splitlines()
        head = next((r for r in rows if r.startswith("| model")), None)
        if not head:
            continue
        cols = [c.strip() for c in head.strip("|").split("|")]
        i = cols.index("acc (no abstain)")
        for r in rows:
            c = [x.strip() for x in r.strip("|").split("|")]
            if len(c) != len(cols) or not re.match(r"^[\d.]+ %$", c[i]):
                continue
            own = int(f.parent.name.lstrip("v") == c[0].split(" v")[-1])
            if (c[0], st) not in out or own > out[(c[0], st)][1]:
                out[(c[0], st)] = (float(c[i].rstrip(" %")), own)
    return {k: v for k, (v, _) in out.items()}


def table() -> list[dict]:
    spec = json.loads((OUT / "versions.json").read_text())["versions"]
    ev = read_evals()
    rows = []
    for v in spec:
        vals = dict(v.get("values", {}))
        if v.get("model"):
            for s, _, _ in SETS:
                if (v["model"], s) in ev:
                    vals.setdefault(s, ev[(v["model"], s)])
        rows.append({**v, "values": vals})
    for prev, cur in zip(rows, rows[1:]):
        common = [s for s, _, _ in SETS if s in prev["values"] and s in cur["values"]]
        cur["gain"] = round(sum(cur["values"][s] - prev["values"][s] for s in common) / len(common), 1) if common else None
        cur["gain_sets"] = len(common)
    return rows


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Nudge label positions apart (at least `gap` px) while keeping their order and bounds."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for _ in range(50):
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < gap:
                mid = (pos[k] + pos[k - 1]) / 2
                pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
        pos = [min(max(p, lo), hi) for p in pos]
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def svg(rows: list[dict], mode: str) -> str:
    t = THEME[mode]
    W, H = 920, 500
    L, R, T, B = 64, 190, 92, 118
    pw, ph = W - L - R, H - T - B
    y0, y1 = 40, 100
    n = len(rows)
    X = lambda i: L + (pw * i / (n - 1) if n > 1 else pw / 2)
    Y = lambda v: T + ph * (1 - (v - y0) / (y1 - y0))
    e = html.escape
    o = [(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
          f'aria-labelledby="t d" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'),
         '<title id="t">Ojas mini accuracy by version</title>',
         f'<desc id="d">{e(alt_text(rows))}</desc>',
         f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
         f'<text x="{L}" y="34" font-size="19" font-weight="600" fill="{t["text"]}">How Ojas improved, version by version</text>',
         (f'<text x="{L}" y="58" font-size="13" fill="{t["muted"]}">mini: right answers on every clear yes/no question (no credit for abstaining), '
          f'on fixed test sets never trained on</text>')]
    for g in range(y0, y1 + 1, 10):
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{L - 10}" y="{Y(g) + 4:.1f}" font-size="12" text-anchor="end" fill="{t["muted"]}">{g} %</text>')
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(y0):.1f}" y2="{Y(y0):.1f}" stroke="{t["axis"]}" stroke-width="1"/>')
    for i, r in enumerate(rows):
        x = X(i)
        name = r.get("label") or r["version"]
        o.append(f'<text x="{x:.1f}" y="{T + ph + 24}" font-size="13" font-weight="600" text-anchor="middle" fill="{t["text"]}">{e(name)}</text>')
        sub = r.get("sub") or (r["date"] + ("" if r.get("released", True) else ", not released"))
        o.append(f'<text x="{x:.1f}" y="{T + ph + 42}" font-size="12" text-anchor="middle" fill="{t["muted"]}">{e(sub)}</text>')
        if r.get("gain") is not None:
            sign = "+" if r["gain"] >= 0 else "\u2212"
            o.append(f'<text x="{x:.1f}" y="{T + ph + 62}" font-size="12" font-weight="600" text-anchor="middle" fill="{t["text"]}">'
                     f'{sign}{abs(r["gain"]):.1f} pts</text>')
            o.append(f'<text x="{x:.1f}" y="{T + ph + 78}" font-size="11" text-anchor="middle" fill="{t["muted"]}">'
                     f'avg over {r["gain_sets"]} set{"s" if r["gain_sets"] != 1 else ""}</text>')
    ends = []
    for k, (s, name, kind) in enumerate(SETS):
        pts = [(X(i), Y(r["values"][s])) for i, r in enumerate(rows) if s in r["values"]]
        if not pts:
            continue
        c = t["series"][k]
        if len(pts) > 1:
            d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y) in enumerate(pts))
            o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in pts:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="{t["surface"]}" stroke-width="2"/>')
        last = [r for r in rows if s in r["values"]][-1]
        ends.append((pts[-1][1], c, name, kind, last["values"][s]))
    ly = spread([e_[0] for e_ in ends], 30, T, T + ph)
    for (y, c, name, kind, v), yy in zip(ends, ly):
        x = L + pw + 14
        o.append(f'<line x1="{L + pw + 6}" x2="{x - 2}" y1="{y:.1f}" y2="{yy:.1f}" stroke="{c}" stroke-width="1.5"/>')
        o.append(f'<text x="{x}" y="{yy - 1:.1f}" font-size="12.5" font-weight="600" fill="{t["text"]}">'
                 f'<tspan fill="{c}">\u25cf</tspan> {e(name)} {v:.1f} %</text>')
        o.append(f'<text x="{x + 13}" y="{yy + 13:.1f}" font-size="11" fill="{t["muted"]}">{e(kind)}</text>')
    o.append(f'<text x="{L}" y="{H - 14}" font-size="11" fill="{t["muted"]}">Each gain compares a version with the one before, '
             f'on the sets both were measured on. Numbers: docs/progress/PROGRESS.md.</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def alt_text(rows: list[dict]) -> str:
    parts = []
    for r in rows:
        vals = ", ".join(f"{name} {r['values'][s]:.1f}%" for s, name, _ in SETS if s in r["values"])
        parts.append(f"{r.get('label') or r['version']} ({r['date']}): {vals}")
    return "Accuracy on every clear question, by version. " + "; ".join(parts) + "."


def markdown(rows: list[dict]) -> str:
    head = "| Version | Date | " + " | ".join(n for _, n, _ in SETS) + " | Gain vs previous |"
    lines = ["# Ojas progress", "",
             "mini's right answers on every clear yes/no question (gate, no credit for abstaining), on the fixed",
             "test sets. Written by `scripts/release/progress_chart.py` from `docs/eval/*/EVAL.*.md`; the chart in",
             "the README is drawn from the same numbers. The gain is the average change over the sets both",
             "versions were measured on.", "", head, "|" + "---|" * (len(SETS) + 3)]
    for r in rows:
        name = (r.get("label") or r["version"]) + ("" if r.get("released", True) else " (not released)")
        vals = " | ".join(f"{r['values'][s]:.1f} %" if s in r["values"] else "" for s, _, _ in SETS)
        g = r.get("gain")
        gain = "" if g is None else f"{'+' if g >= 0 else '-'}{abs(g):.1f} pts ({r['gain_sets']} sets)"
        lines.append(f"| {name} | {r['date']} | {vals} | {gain} |")
    lines += ["", "Set kinds: " + "; ".join(f"{n}: {k}" for _, n, k in SETS) + "."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if the written files differ")
    a = ap.parse_args(argv)
    rows = table()
    files = {OUT / "progress-light.svg": svg(rows, "light"), OUT / "progress-dark.svg": svg(rows, "dark"),
             OUT / "PROGRESS.md": markdown(rows)}
    stale = [p for p, txt in files.items() if not p.exists() or p.read_text() != txt]
    if a.check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run scripts/release/progress_chart.py)", file=sys.stderr)
        return 1 if stale else 0
    for p, txt in files.items():
        p.write_text(txt)
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
