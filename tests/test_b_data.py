# SPDX-License-Identifier: CC0-1.0
"""Workstream B: dataset pipeline pieces that run without a GPU (parse, split, dedupe, teacher probs)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))

import answer  # noqa: E402
import build  # noqa: E402
import gen  # noqa: E402
import grid  # noqa: E402


def test_specs_are_deterministic_and_balanced():
    assert grid.gate_spec(17) == grid.gate_spec(17)
    labels = [grid.pack_spec("change-type", i)["label"] for i in range(90)]
    assert all(labels.count(x) == 10 for x in grid.CHANGE_TYPES)
    risks = [grid.pack_spec("risk-level", i)["label"] for i in range(30)]
    assert all(risks.count(x) == 10 for x in grid.RISK_LEVELS)


def test_split_is_by_cell_with_expected_shares():
    cells = [f"gate|{d}|{k}" for d in grid.DOMAINS for k in grid.GATE_KINDS]
    splits = [grid.split_of(c) for c in cells]
    test, val = splits.count("test") / len(cells), splits.count("val") / len(cells)
    assert 0.05 < test < 0.13 and 0.02 < val < 0.08
    for i in range(50):  # every group in a cell lands in that cell's split
        s = grid.gate_spec(i)
        assert s["split"] == grid.split_of(s["cell"])


RAW = """<artifact>
```diff
--- a/app.py
+++ b/app.py
@@ -1,3 +1,3 @@
-def f(x): return x + 1
+def f(x): return x + 2
```
</artifact>
<q evidence="line +def f shows "x + 2"" answer="yes">Does the diff change the return value of f?</q>
<q evidence="no signature change" answer="no">Does the diff change the signature of f?</q>
<q answer="yes">Is app.py modified?</q>
<q evidence="x" answer="no">Does the diff delete app.py?</q>
<ambiguous reason="no threshold">Is the change safe?</ambiguous>
"""


def test_parse_gate_extracts_questions_and_strips_fence():
    spec = grid.gate_spec(3)
    spec.update(ambig="underspecified", q_first=True)
    items = gen.parse_gate({"spec": spec, "raw": RAW, "finish": "stop", "writer": "w"})
    assert [i["intended"] for i in items[:4]] == ["yes", "no", "yes", "no"]
    assert items[-1]["designed_ambiguous"] and items[-1]["intended"] is None
    assert not items[0]["context"].startswith("```")
    assert items[0]["text"].startswith("Does the diff change the return value")
    assert {i["split"] for i in items} == {spec["split"]}


def test_parse_pack_rejects_conventional_prefix_and_risk_words():
    s = next(x for x in (grid.pack_spec("change-type", i) for i in range(20)) if not x["ambig"])
    ok = gen.parse_pack({"spec": s, "finish": "stop", "writer": "w",
                         "raw": "<message>\nAdd export button\n</message>\n<diff>\n" + "+x\n" * 30 + "</diff>"})
    bad = gen.parse_pack({"spec": s, "finish": "stop", "writer": "w",
                          "raw": "<message>\nfeat: add export\n</message>\n<diff>\n" + "+x\n" * 30 + "</diff>"})
    assert len(ok) == 1 and ok[0]["intended"] == s["label"] and bad == []
    r = grid.pack_spec("risk-level", 0)
    leak = gen.parse_pack({"spec": r, "finish": "stop", "writer": "w",
                           "raw": "<change>\nThis is a low-risk change\n" + "y\n" * 30 + "</change>"})
    assert leak == []


def test_option_probs_renormalise_over_allowed_tokens():
    lp = {1: SimpleNamespace(decoded_token="yes", logprob=-0.1),
          2: SimpleNamespace(decoded_token=" Yes", logprob=-3.0),
          3: SimpleNamespace(decoded_token="no", logprob=-2.5),
          4: SimpleNamespace(decoded_token="maybe", logprob=-1.0)}
    p = answer.option_probs(lp, ["yes", "no"])
    assert abs(sum(p) - 1) < 1e-9 and p[0] > 0.9
    assert answer.option_probs({}, ["A", "B", "C"]) == [1 / 3] * 3


def test_near_duplicate_artifacts_drop_later_group():
    base = "def handler(event): return process(event['body'], retries=3, timeout=30) " * 4
    ctx = {"g1": base, "g2": base + " # tweak", "g3": "SELECT id FROM users WHERE email = $1 LIMIT 1;" * 3}
    assert build.near_dup_groups(ctx, ["g1", "g2", "g3"]) == {"g2"}
