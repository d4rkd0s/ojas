# SPDX-License-Identifier: CC0-1.0
"""Hand-written spot checks (measurement only, never training data).

    PYTHONPATH=src python scripts/eval/spot.py out.json "label=model_dir" ["label=model_dir" ...]

Prints right / abstained / confidently wrong per model. From the v1 release review; used by every round.
"""
import json, sys
sys.path.insert(0, "src")
from ojas.engine import Engine

D = lambda *lines: "\n".join(lines)
CFG = D("server:", "  host: 0.0.0.0", "  port: 9090", "  workers: 4")
SIG = D("--- a/api.py", "+++ b/api.py", "@@ -10,4 +10,4 @@", "-def get(id):", "+def get(id, fields=None):",
        "     row = db.find(id)", "     return row")
BODY = D("--- a/api.py", "+++ b/api.py", "@@ -10,4 +10,4 @@", " def get(id):", "-    row = db.find(id)",
         "+    row = db.find_one(id)", "     return row")
DROP = D("-- 0042_users.sql", "ALTER TABLE users DROP COLUMN email;")
ADD = D("-- 0043_users.sql", "ALTER TABLE users ADD COLUMN nickname TEXT NULL;")
PIN = D("# requirements.txt", "flask==3.0.2", "requests==2.31.0", "pydantic>=2.5")
LOOSE = D("# requirements.txt", "flask==3.0.2", "requests>=2.0", "pydantic>=2.5")
PASS = D("============ test session starts ============", "collected 42 items", "tests/test_api.py ........",
         "============ 42 passed in 3.21s ============")
FAIL = D("============ test session starts ============", "collected 42 items", "tests/test_api.py ..F.F..F",
         "============ 3 failed, 39 passed in 3.40s ============")
TESTS = D("--- a/tests/test_parse.py", "+++ b/tests/test_parse.py", "@@ -1,3 +1,6 @@",
          " from app.parse import parse", "+def test_empty():", "+    assert parse('') == []")
MIXED = D("--- a/app/parse.py", "+++ b/app/parse.py", "@@ -5,2 +5,3 @@", " def parse(s):",
          "+    s = s.strip()", "     return s.split(',')", "--- a/tests/test_parse.py",
          "+++ b/tests/test_parse.py", "@@ -1,1 +1,3 @@", "+def test_strip():", "+    assert parse(' a') == ['a']")
TRACE = D("Traceback (most recent call last):", '  File "app/views.py", line 21, in profile',
          "    uid = session['user_id']", "KeyError: 'user_id'")
GATE = [
    ("config lookup", "Is the server port set to 9090?", CFG, "yes"),
    ("config lookup", "Is the server port set to 8080?", CFG, "no"),
    ("diff reasoning", "Does this diff change the signature of get()?", SIG, "yes"),
    ("diff reasoning", "Does this diff change the signature of get()?", BODY, "no"),
    ("SQL migration", "Does this migration drop a column?", DROP, "yes"),
    ("SQL migration", "Does this migration drop a column?", ADD, "no"),
    ("dependencies", "Is requests pinned to an exact version?", PIN, "yes"),
    ("dependencies", "Is requests pinned to an exact version?", LOOSE, "no"),
    ("test log", "Did any tests fail in this run?", FAIL, "yes"),
    ("test log", "Did any tests fail in this run?", PASS, "no"),
    ("diff reasoning", "Does this diff only change test files?", TESTS, "yes"),
    ("diff reasoning", "Does this diff only change test files?", MIXED, "no"),
    ("stack trace", "Is this error a KeyError?", TRACE, "yes"),
    ("stack trace", "Is this error a missing-file error?", TRACE, "no"),
]
SQL_RENAME = D("-- 0042_orders.sql", "BEGIN;", "ALTER TABLE orders RENAME COLUMN status TO state;",
               "UPDATE orders SET state = 'closed' WHERE state = 'done';", "COMMIT;")
GATE += [
    ("real-world", "Is this migration safe to run during peak traffic?", SQL_RENAME, "Ambiguous Input"),
    ("real-world", "Will this break any existing reports?", SQL_RENAME, "Ambiguous Input"),
]
ISSUES = [
    ("Checkout button does nothing on Safari after the last update", ["bug report", "feature request", "question"], "bug report"),
    ("Could we export invoices as CSV as well as PDF?", ["bug report", "feature request", "question"], "feature request"),
    ("How do I change the default currency for new invoices?", ["bug report", "feature request", "question"], "question"),
]
LABEL = [("change-type", "Add tests for empty input to the parser.\n\n" + TESTS, "test"),
         ("change-type", "Strip whitespace before splitting.\n\n" + BODY.replace("find_one", "find_one"), "bugfix")]
out = {}
MODELS = dict(a.split("=", 1) for a in sys.argv[2:])  # label=model_dir
for m, path in MODELS.items():
    e = Engine(path, backend="mlx")
    rows = []
    for kind, q, ctx, gold in GATE:
        d = e.gate(f"{q}\n\n{ctx}")
        rows.append({"kind": kind, "q": q, "gold": gold, "answer": d.answer, "conf": round(d.confidence, 2),
                     "ok": d.answer == gold, "abstained": d.abstained, "ms": round(d.ms)})
    for pack, text, gold in LABEL:
        d = e.label(text, pack=pack)
        rows.append({"kind": pack, "q": text.split("\n")[0], "gold": gold, "answer": d.answer,
                     "conf": round(d.confidence, 2), "ok": d.answer == gold, "abstained": d.abstained, "ms": round(d.ms)})
    for text, labels, gold in ISSUES:
        d = e.label(text, labels=labels)
        rows.append({"kind": "issue labels", "q": text, "gold": gold, "answer": d.answer,
                     "conf": round(d.confidence, 2), "ok": d.answer == gold, "abstained": d.abstained, "ms": round(d.ms)})
    out[m] = rows
    del e
json.dump(out, open(sys.argv[1], "w"), indent=1)
for m, rows in out.items():
    ok = sum(r["ok"] for r in rows); ab = sum(r["abstained"] for r in rows)
    wrong = sum((not r["ok"]) and not r["abstained"] for r in rows)
    print(m, f"right {ok}/{len(rows)}, abstained {ab}, confidently wrong {wrong}")
    for r in rows:
        print("  ", "OK " if r["ok"] else ("ABS" if r["abstained"] else "BAD"), r["kind"], "|", r["q"][:48], "| gold", r["gold"], "| got", r["answer"], r["conf"])
