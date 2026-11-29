# SPDX-License-Identifier: CC0-1.0
"""Draw assets/ojas-speed.svg: rough time per Ojas decision on common computers.

Numbers come from measurements in docs/INPUT_SIZE.md and the input-size study and v1 eval (short question,
~130 tokens, mini model). Edit ROWS when new measurements land, then rerun:
    python scripts/make_speed_chart.py
"""

from __future__ import annotations

from pathlib import Path

# (setup, detail, seconds, value label)
ROWS = [
    ("Gaming PC or cloud GPU", "NVIDIA graphics card", 0.07, "0.07 s"),
    ("Apple Silicon Mac", "M-series or A-series chip", 0.12, "0.12 s"),
    ("Everyday laptop or desktop", "Intel or AMD, 4 cores", 0.89, "0.9 s"),
    ("Old PC", "pre-2011 Celeron-class, no AVX", 3.9, "3.9 s"),
]
W, H = 960, 440
SAND, CARD, INK, MUTED, BAR, GRID = "#E7D6B6", "#F4EAD6", "#3A2413", "#7A6248", "#8A5A2B", "#D9C6A3"
SERIF = "Iowan Old Style, Georgia, 'Times New Roman', serif"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
X0, X1, MAXS = 330, 870, 5.0  # plot area in px, axis max in seconds
x = lambda s: X0 + (X1 - X0) * s / MAXS


def main() -> None:
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'role="img" aria-labelledby="t d">',
         '<title id="t">How fast is one Ojas decision?</title>',
         '<desc id="d">' + "; ".join(f"{a}: {v}" for a, _, _, v in ROWS) + '</desc>',
         f'<rect width="{W}" height="{H}" rx="18" fill="{CARD}"/>',
         f'<text x="40" y="58" font-family="{SERIF}" font-size="30" fill="{INK}">How fast is one Ojas decision?</text>',
         f'<text x="40" y="88" font-family="{SANS}" font-size="16" fill="{MUTED}">Short question (~130 tokens), mini model (v1.1). Shorter bar = faster.</text>']
    top, step = 132, 62
    # grid + axis labels
    for s in (0, 1, 2, 3, 4, 5):
        gx = x(s)
        yb = top + step * len(ROWS) - 22
        o.append(f'<line x1="{gx:.1f}" y1="{yb - 6 if s else top - 18}" x2="{gx:.1f}" y2="{yb}" stroke="{GRID if s else MUTED}" stroke-width="{1.5 if s else 1}"/>')
        lab = "0" if s == 0 else f"{s:g} s"
        o.append(f'<text x="{gx:.1f}" y="{top + step * len(ROWS) - 2}" text-anchor="middle" font-family="{SANS}" font-size="13" fill="{MUTED}">{lab}</text>')
    yb = top + step * len(ROWS) - 22
    o.append(f'<line x1="{X0}" y1="{yb}" x2="{x(MAXS):.1f}" y2="{yb}" stroke="{GRID}" stroke-width="1"/>')
    # 1-second goal line
    gx = x(1.0)
    o.append(f'<line x1="{gx:.1f}" y1="{top - 28}" x2="{gx:.1f}" y2="{top + step * len(ROWS) - 22}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    o.append(f'<text x="{gx + 8:.1f}" y="{top - 16}" text-anchor="start" font-family="{SANS}" font-size="13" fill="{INK}">goal: under 1 second</text>')
    for i, (name, detail, sec, val) in enumerate(ROWS):
        y = top + i * step
        o.append(f'<text x="40" y="{y + 4}" font-family="{SANS}" font-size="17" font-weight="600" fill="{INK}">{name}</text>')
        o.append(f'<text x="40" y="{y + 25}" font-family="{SANS}" font-size="14" fill="{MUTED}">{detail}</text>')
        bw, bh = x(sec) - X0, 22
        # rounded data end only, square at the baseline
        o.append(f'<path d="M{X0},{y - 8} h{bw - 4:.1f} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h{-(bw - 4):.1f} z" fill="{BAR}"/>')
        if x(sec) > x(1.0) + 20 or (x(sec) + 110 > x(1.0) and x(sec) > x(1.0) - 20):  # would hit the goal line: label inside the bar
            o.append(f'<text x="{x(sec) - 10:.1f}" y="{y + 8}" text-anchor="end" font-family="{SANS}" font-size="15" font-weight="600" fill="{CARD}">{val}</text>')
        else:
            o.append(f'<text x="{x(sec) + 10:.1f}" y="{y + 9}" font-family="{SANS}" font-size="15" fill="{INK}" paint-order="stroke" stroke="{CARD}" stroke-width="7" stroke-linejoin="round">{val}</text>')
    o.append(f'<text x="40" y="{H - 30}" font-family="{SANS}" font-size="13" fill="{MUTED}">'
             'Measured on stand-ins: NVIDIA T4 GPU, MacBook Neo, 4-core cloud CPU, no-AVX build (2 threads). '
             '</text>')
    o.append(f'<text x="40" y="{H - 12}" font-family="{SANS}" font-size="13" fill="{MUTED}">'
             'Typical ~400-token questions take about 3x longer on CPUs. A speed update is planned.</text>')
    o.append('</svg>')
    out = Path(__file__).resolve().parent.parent / "assets" / "ojas-speed.svg"
    out.write_text("\n".join(o) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
