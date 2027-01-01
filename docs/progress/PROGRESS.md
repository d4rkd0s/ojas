# Ojas progress

mini's right answers on every clear yes/no question (gate, no credit for abstaining), on the fixed
test sets. Written by `scripts/release/progress_chart.py` from `docs/eval/*/EVAL.*.md`; the chart in
the README is drawn from the same numbers. The gain is the average change over the sets both
versions were measured on.

| Version | Date | v1 test | v1.1 test | v1.1 probe | v1.2 test | v1.2 probe | Gain vs previous |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 2026-11-20 | 50.6 % |  |  |  |  |  |
| v1 (not released) | 2026-11-20 | 88.3 % | 58.3 % | 58.6 % |  |  | +37.7 pts (1 sets) |
| v1.1.0 | 2026-11-29 | 89.7 % | 95.2 % | 88.0 % | 70.8 % | 72.3 % | +22.6 pts (3 sets) |
| v1.2.1 | 2026-12-01 | 89.3 % | 96.7 % | 89.0 % | 85.9 % | 84.8 % | +5.9 pts (5 sets) |

Set kinds: v1 test: real-world questions; v1.1 test: program-checked; v1.1 probe: unseen formats; v1.2 test: program-checked; v1.2 probe: unseen formats.
