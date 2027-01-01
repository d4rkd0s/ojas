# Ojas: rules for Claude sessions

## Every release updates the progress chart

The README shows `docs/progress/progress-{light,dark}.svg` under the intro video: mini's accuracy on the fixed
test sets, one point per version, with its date and its average gain. It must never lag the latest release.

When you ship a new version (tag, GitHub release, PyPI), in the same commit as the README's version bump:

1. Make sure the version's eval reports are in `docs/eval/<version>/EVAL.<set>.md` (the gate table's
   `acc (no abstain)` column is what the chart plots).
2. Add the version to `docs/progress/versions.json`: `{"version": "v1.3.0", "model": "mini v1.3", "date":
   "YYYY-MM-DD", "released": true}`. `model` is the row label in those reports. A new fixed test set goes in
   `SETS` in `scripts/release/progress_chart.py` (at most five lines stay readable; fold or drop the oldest).
3. Run `python scripts/release/progress_chart.py`, open both SVGs and look at them (labels must not collide).
4. Commit `docs/progress/` with the release. `tests/test_progress_chart.py` fails if the chart is stale or
   the latest tag is missing from `versions.json`.

A round that fails its gate ships nothing and is not added: the chart shows released versions (and the
unreleased v1, kept because it is the first trained model).
