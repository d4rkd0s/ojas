# SPDX-License-Identifier: CC0-1.0
"""The README progress chart is up to date and covers the latest release (CLAUDE.md)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "release"))
import progress_chart


def test_chart_files_match_the_data():
    assert progress_chart.main(["--check"]) == 0, "run scripts/release/progress_chart.py and commit docs/progress/"


def test_every_release_tag_is_charted():
    try:
        tags = subprocess.run(["git", "tag", "-l", "v*"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return
    charted = {v["version"] for v in json.loads((ROOT / "docs/progress/versions.json").read_text())["versions"]}
    missing = sorted(set(tags) - charted)
    assert not missing, f"add {missing} to docs/progress/versions.json and rerun scripts/release/progress_chart.py"


def test_every_version_has_numbers_and_gains_add_up():
    rows = progress_chart.table()
    assert all(r["values"] for r in rows)
    for prev, cur in zip(rows, rows[1:]):
        common = [s for s, _, _ in progress_chart.SETS if s in prev["values"] and s in cur["values"]]
        assert common, f"{cur['version']} shares no test set with {prev['version']}"
    v121 = next(r for r in rows if r["version"] == "v1.2.1")
    assert v121["values"]["v1test"] == 89.3  # docs/eval/v1.2.1/EVAL.v1test.md (its own report, not a later re-run)
