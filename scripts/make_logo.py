# SPDX-License-Identifier: CC0-1.0
"""Render the Ojas logo (ओजस्) to a self-contained SVG with outlined glyphs.

Text is shaped with HarfBuzz (correct Devanagari conjuncts and virama) and
converted to paths, so the logo looks the same everywhere, with no font needed.
Font: Tiro Devanagari Sanskrit (SIL Open Font License 1.1). The OFL covers the
font software; rendered artwork made with it carries no restriction.

Usage: python scripts/make_logo.py --font TiroDevanagariSanskrit-Regular.ttf --out assets/ojas-logo.svg
"""

from __future__ import annotations

import argparse

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont


def shape_to_path(font_path: str, text: str, size: float, x: float, baseline: float,
                  tracking: float = 0.0) -> tuple[str, float]:
    """Return (svg path data, advance width) for text set at size, left edge x."""
    blob = hb.Blob.from_file_path(font_path)
    face = hb.Face(blob)
    font = hb.Font(face)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": True})

    tt = TTFont(font_path)
    glyphs = tt.getGlyphSet()
    order = tt.getGlyphOrder()
    scale = size / tt["head"].unitsPerEm

    pen = SVGPathPen(glyphs)
    cx = 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        name = order[info.codepoint]
        gx = x + (cx + pos.x_offset) * scale
        gy = baseline - pos.y_offset * scale
        glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, gx, gy)))
        cx += pos.x_advance + tracking
    cx -= tracking  # no spacing after the last glyph, so centring is true
    return pen.getCommands(), cx * scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    W, H = 640, 300
    # Measure first, then centre.
    _, w_dev = shape_to_path(args.font, "ओजस्", 150, 0, 0)
    dev, _ = shape_to_path(args.font, "ओजस्", 150, (W - w_dev) / 2, 178)
    _, w_lat = shape_to_path(args.font, "OJAS", 34, 0, 0, tracking=380)
    lat, _ = shape_to_path(args.font, "OJAS", 34, (W - w_lat) / 2, 248, tracking=380)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">
  <title id="t">ओजस् · Ojas</title>
  <desc id="d">Ojas, Sanskrit for vital golden life essence, set in gold.</desc>
  <defs>
    <linearGradient id="gold" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#FCE7A2"/>
      <stop offset="0.45" stop-color="#E2B04A"/>
      <stop offset="1" stop-color="#A8701A"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#F5C451" stop-opacity="0.30"/>
      <stop offset="1" stop-color="#F5C451" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <ellipse cx="{W / 2}" cy="128" rx="250" ry="120" fill="url(#glow)"/>
  <path d="{dev}" fill="url(#gold)"/>
  <path d="{lat}" fill="#B9842A"/>
</svg>
"""
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(svg)
    print(f"wrote {args.out} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
