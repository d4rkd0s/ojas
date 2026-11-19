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


def _cand(i, task="gate", intended="yes", amb=False, split="train", ctx=None):
    ctx = ctx or f"artifact {i} " + " ".join(f"line{i}_{k}" for k in range(30))
    opts = ["yes", "no"] if task == "gate" else list(grid.RISK_LEVELS)
    return {"id": f"g{i:06d}-0", "group": f"g{i:06d}", "task": task, "cell": f"{task}|d|k{i}",
            "split": split, "domain": "d", "kind": "unified diff", "context": ctx, "question": "Q?",
            "text": f"Q {i}?\n\n{ctx}", "options": opts, "intended": None if amb else intended,
            "designed_ambiguous": amb, "reason": "underspecified: vague" if amb else None, "writer": "w"}


def test_build_filters_balances_and_splits(tmp_path, monkeypatch):
    import json

    import common

    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(build, "load_tokenizer", lambda: SimpleNamespace(encode=lambda t: t.split()))
    cands = [
        _cand(1, intended="yes"), _cand(2, intended="yes"), _cand(3, intended="no"),
        _cand(4, intended="no"),  # teachers disagree -> dropped
        _cand(5, amb=True),  # teachers split -> Ambiguous Input
        _cand(6, amb=True),  # teachers agree confidently -> dropped
        _cand(7, intended="yes", split="test"),
        _cand(8, intended="no", split="test"),
        _cand(9, intended="yes", split="test", ctx=_cand(1)["context"]),  # near-dup of a train artifact
        _cand(10, task="risk-level", intended="high"),
    ]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))
    votes = {1: "yes", 2: "yes", 3: "no", 4: None, 5: None, 6: "no", 7: "yes", 8: "no", 9: "yes", 10: "high"}
    for t, name in (("a", "A/m"), ("b", "B/m"), ("c", "C/m")):
        rows = []
        for c in cands:
            i = int(c["group"][1:])
            v = votes[i]
            if v is None:  # split vote
                v = {"a": "yes", "b": "no", "c": "yes"}[t] if i != 4 else {"a": "yes", "b": "no", "c": "no"}[t]
            probs = {o: (0.9 if o == v else 0.1 / (len(c["options"]) - 1)) for o in c["options"]}
            rows.append({"id": c["id"], "teacher": name, "probs": probs, "answer": v, "mass": 1.0})
        (tmp_path / "answers").mkdir(exist_ok=True)
        (tmp_path / "answers" / f"{t}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    build.main(["--teachers", "a,b,c", "--ambig-max", "0.5"])
    out = {s: [json.loads(x) for x in (tmp_path / "v1" / f"{s}.jsonl").read_text().splitlines()]
           for s in ("train", "val", "test")}
    train_ids = {r["id"] for r in out["train"]}
    assert "g000004-0" not in train_ids and "g000006-0" not in train_ids
    amb = [r for r in out["train"] if r["ambiguous"]]
    assert [r["id"] for r in amb] == ["g000005-0"] and amb[0]["answer"] == "Ambiguous Input"
    assert amb[0]["reason"] and set(amb[0]["teachers"]) == {"A/m", "B/m", "C/m"}
    gate_train = [r for r in out["train"] if r["task"] == "gate" and not r["ambiguous"]]
    assert sum(r["answer"] == "yes" for r in gate_train) == sum(r["answer"] == "no" for r in gate_train)
    assert "g000009-0" not in {r["id"] for r in out["test"]}  # held-out near-dup removed
    assert {r["id"] for r in out["test"]} == {"g000007-0", "g000008-0"}
    assert any(r["task"] == "risk-level" and r["answer"] == "high" for r in out["train"])
    for r in out["train"]:
        assert set(r) >= {"id", "task", "text", "options", "answer", "ambiguous", "teachers", "agree",
                          "kind", "source"}
