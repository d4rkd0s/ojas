# SPDX-License-Identifier: CC0-1.0
"""Per-task temperature and calibrated thresholds from a trained model's ojas.json."""
import json
import math

import pytest

from ojas import backends as B
from ojas.engine import Engine
from test_e_engine import FakeBackend

CHANGE = ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"]


def _engine(tmp_path, monkeypatch, cfg, table):
    (tmp_path / "ojas.json").write_text(json.dumps({"name": "ojas-gate-nano", **cfg}))
    monkeypatch.setattr(B, "load", lambda path, backend: FakeBackend(table))
    return Engine(tmp_path, warmup=False)


def test_gate_and_pack_scores_are_divided_by_their_temperature(tmp_path, monkeypatch):
    table = {"yes": -0.1, "no": -2.1, "docs": -0.2, "bugfix": -1.2}
    cfg = {"threshold": {"gate": 0.6}, "threshold_calibrated": {"gate": 0.55, "change-type": 0.4},
           "temperature": {"gate": 2.0, "change-type": 0.5}}
    e = _engine(tmp_path, monkeypatch, cfg, table)
    d = e.gate("Is this safe?")
    assert d.probs["yes"] == pytest.approx(1 / (1 + math.exp(-2.0 / 2.0)))
    assert d.threshold == 0.55 and d.answer == "yes"  # calibrated threshold replaces the raw one
    s = e.score("x", CHANGE, pack="change-type")
    assert s[CHANGE.index("docs")] == pytest.approx(-0.2 / 0.5)
    assert e.label("x", pack="change-type").threshold == 0.4


def test_caller_labels_and_models_without_temperature_are_unchanged(tmp_path, monkeypatch):
    table = {"bug": -0.5, "feature request": -1.5, "yes": -0.1, "no": -2.1}
    e = _engine(tmp_path, monkeypatch, {"temperature": {"gate": 2.0}}, table)
    assert e.score("x", ["bug", "feature request"]) == pytest.approx([-0.5 / 2, -1.5 / 3])  # mean, no T
    plain = _engine(tmp_path, monkeypatch, {"threshold": 0.66}, table)
    assert plain.gate("q?").probs["yes"] == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert plain.gate("q?").threshold == 0.66


def test_label_probabilities_still_equal_softmax_of_score(tmp_path, monkeypatch):
    table = {"docs": -0.2, "bugfix": -1.2, "chore": -0.9}
    e = _engine(tmp_path, monkeypatch, {"temperature": {"change-type": 0.7}}, table)
    s = e.score("x", CHANGE, pack="change-type")
    z = [math.exp(v - max(s)) for v in s]
    d = e.label("x", pack="change-type")
    assert d.probs["docs"] == pytest.approx(z[CHANGE.index("docs")] / sum(z))
