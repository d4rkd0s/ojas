# SPDX-License-Identifier: CC0-1.0
"""scripts/soup/make_data.py: Ojas rows to Soup preference pairs, and the legacy-trainer guard."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_data", ROOT / "scripts/soup/make_data.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

from ojas.prompt import system_text  # noqa: E402


def _row(answer, task="gate", options=("yes", "no")):
    return {"id": "r1", "task": task, "text": "  Is it?\n\nctx  ", "options": list(options), "answer": answer}


def test_clear_gate_row_is_one_pair_with_engine_prompt():
    (p,) = M.pairs(_row("yes"))
    assert p["chosen"] == [{"role": "assistant", "content": "yes"}]
    assert p["rejected"] == [{"role": "assistant", "content": "no"}]
    assert p["prompt"] == [{"role": "system", "content": system_text(["yes", "no"], None)},
                           {"role": "user", "content": "Is it?\n\nctx"}]


def test_ambiguous_row_pairs_cancel():
    ps = M.pairs(_row(M.AMBIGUOUS))
    got = sorted((p["chosen"][0]["content"], p["rejected"][0]["content"]) for p in ps)
    assert got == [("no", "yes"), ("yes", "no")]


def test_label_row_has_a_pair_per_wrong_option():
    ps = M.pairs(_row("bug report", task="label", options=("bug report", "feature request", "question")))
    assert len(ps) == 2 and {p["chosen"][0]["content"] for p in ps} == {"bug report"}
    assert {p["rejected"][0]["content"] for p in ps} == {"feature request", "question"}


def test_legacy_trainer_refuses_without_opt_in():
    env = {k: v for k, v in os.environ.items() if k != "OJAS_LEGACY_TRAINER"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/train_gate.py"), "--data", "x"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "Soup" in r.stderr
