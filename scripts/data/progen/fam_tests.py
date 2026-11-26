# SPDX-License-Identifier: CC0-1.0
"""Family `tests`: test-run logs (pytest, jest, go test, cargo test; probe: RSpec, Maven/JUnit).

The generator draws an outcome for every test (pass, fail, error, skip, xfail), renders the runner's
real output format, and computes the answer from the outcome list:
- any_fail: yes iff some test failed or errored (an expected failure, pytest "xfailed", is not a failure);
- all_pass: yes iff every test passed (items for this question never contain skips or xfails);
- any_skip: yes iff some test was skipped / ignored / pending (items never contain xfails).
"""

from __future__ import annotations

import random

from .base import Family, Names, case

ERRORS_OK = {"pytest", "junit"}  # runners with a separate "error" outcome


def _outcomes(rng: random.Random, fmt: str, qid: str, want: str, n: int) -> list[str]:
    out = ["pass"] * n
    idx = list(range(n))
    rng.shuffle(idx)

    def put(kind: str, k: int):
        for _ in range(k):
            if idx:
                out[idx.pop()] = kind

    nbad = rng.choice([1, 1, 1, 2, 2, 3, 5])
    if qid == "any_fail":
        if want == "yes":
            if fmt in ERRORS_OK and rng.random() < 0.2:
                put("error", rng.choice([1, 1, 2]))
                if rng.random() < 0.4:
                    put("fail", 1)
            else:
                put("fail", nbad)
        if rng.random() < 0.35:
            put("skip", rng.choice([1, 2, 3]))
        if fmt == "pytest" and want == "no" and rng.random() < 0.15:
            put("xfail", rng.choice([1, 2]))
    elif qid == "all_pass":
        if want == "no":
            if fmt in ERRORS_OK and rng.random() < 0.2:
                put("error", 1)
            else:
                put("fail", nbad)
    else:  # any_skip
        if want == "yes":
            put("skip", rng.choice([1, 1, 2, 3, 4]))
        if rng.random() < 0.35:
            put("fail", rng.choice([1, 2]))
    return out


def _tname(rng: random.Random, names: Names, style: str) -> str:
    w = names.words(rng.choice([2, 3]))
    if rng.random() < 0.12:  # hard negatives: outcome-like words in test names
        w.insert(rng.randrange(1, len(w) + 1), rng.choice(["failure", "fails", "error", "skip", "skipped", "retry"]))
    return case(w, style)


def _groups(rng, names, n, mk_group):
    k = max(1, min(n, rng.choice([1, 2, 3, 4, 5])))
    gs = [mk_group() for _ in range(k)]
    return [gs[min(k - 1, int(i * k / n))] for i in range(n)]


def _assert_msg(rng):
    a, b = rng.randint(1, 500), rng.randint(1, 500)
    while b == a:
        b = rng.randint(1, 500)
    return a, b


# ------------------------------------------------------------------------------------- renderers
def r_pytest(rng, names, outs, size):
    n = len(outs)
    files = _groups(rng, names, n, lambda: f"tests/{rng.choice(['', 'unit/', 'integration/'])}test_{names.noun()}.py")
    tests = ["test_" + _tname(rng, names, "snake") for _ in range(n)]
    proj = names.project()
    lines = ["=" * 29 + " test session starts " + "=" * 30,
             f"platform linux -- Python 3.{rng.choice([10, 11, 12])}.{rng.randint(1, 9)}, pytest-{rng.choice(['7.4.3', '8.0.2', '8.2.1', '8.3.3'])}, pluggy-1.5.0",
             f"rootdir: /home/ci/{proj}", f"collected {n} items", ""]
    verbose = n <= 14 and rng.random() < 0.5
    sym = {"pass": ".", "fail": "F", "error": "E", "skip": "s", "xfail": "x"}
    word = {"pass": "PASSED", "fail": "FAILED", "error": "ERROR", "skip": "SKIPPED", "xfail": "XFAIL"}
    done = 0
    if verbose:
        for f, t, o in zip(files, tests, outs):
            done += 1
            lines.append(f"{f}::{t} {word[o]}".ljust(70) + f" [{100 * done // n:3d}%]")
    else:
        order = list(dict.fromkeys(files))
        for f in order:
            sy = "".join(sym[o] for ff, o in zip(files, outs) if ff == f)
            done += len(sy)
            lines.append(f"{f} {sy}".ljust(70) + f" [{100 * done // n:3d}%]")
    bad = [(f, t, o) for f, t, o in zip(files, tests, outs) if o in ("fail", "error")]
    errs = [b for b in bad if b[2] == "error"]
    fails = [b for b in bad if b[2] == "fail"]
    if errs:
        lines += ["", "=" * 34 + " ERRORS " + "=" * 34]
        for f, t, _ in errs:
            fx = names.noun()
            lines += ["_" * 10 + f" ERROR at setup of {t} " + "_" * 10,
                      f"file /home/ci/{proj}/{f}, line {rng.randint(5, 200)}",
                      f"  def {t}({fx}_client):", f"E       fixture '{fx}_client' not found"]
    if fails:
        lines += ["", "=" * 32 + " FAILURES " + "=" * 32]
        for f, t, _ in fails[:3]:
            a, b = _assert_msg(rng)
            lines += ["_" * 12 + f" {t} " + "_" * 12, "", f"    def {t}():",
                      f">       assert {names.ident('snake')}({rng.randint(1, 9)}) == {b}",
                      f"E       assert {a} == {b}", "", f"{f}:{rng.randint(10, 300)}: AssertionError"]
            if rng.random() < 0.4:
                lines += ["-" * 30 + " Captured log call " + "-" * 30,
                          f"WARNING  {names.noun()}.{names.noun()}:{names.noun()}.py:{rng.randint(10, 99)} "
                          f"retrying {names.noun()} after timeout"]
    if not bad and rng.random() < 0.4:
        lines += ["", "=" * 30 + " warnings summary " + "=" * 30, f"{files[0]}::{tests[0]}",
                  f"  /home/ci/{proj}/src/{names.noun()}.py:{rng.randint(10, 99)}: UserWarning: "
                  f"{names.noun()} lookup failed, using default", "    warnings.warn("]
    skips = [(f, t) for f, t, o in zip(files, tests, outs) if o == "skip"]
    if bad or (skips and rng.random() < 0.5):
        lines += ["=" * 28 + " short test summary info " + "=" * 27]
        for f, t, o in bad:
            lines.append(f"{'FAILED' if o == 'fail' else 'ERROR'} {f}::{t} - " +
                         ("assert" if o == "fail" else "fixture not found"))
        if skips and rng.random() < 0.6:
            lines.append(f"SKIPPED [{len(skips)}] {skips[0][0]}:{rng.randint(5, 99)}: requires {names.noun()} service")
    c = {k: outs.count(k) for k in ("fail", "pass", "skip", "xfail", "error")}
    parts = []
    for k, w in (("fail", "failed"), ("pass", "passed"), ("skip", "skipped"), ("xfail", "xfailed")):
        if c[k]:
            parts.append(f"{c[k]} {w}")
    if c["error"]:
        parts.append(f"{c['error']} error" + ("s" if c["error"] > 1 else ""))
    s = f" {', '.join(parts)} in {rng.uniform(0.2, 40):.2f}s "
    pad = max(2, (80 - len(s)) // 2)
    lines.append("=" * pad + s + "=" * pad)
    return "\n".join(lines)


def r_jest(rng, names, outs, size):
    n = len(outs)
    files = _groups(rng, names, n, lambda: f"src/{names.noun()}/{names.noun()}.{rng.choice(['test', 'spec'])}.{rng.choice(['ts', 'js', 'tsx'])}")
    descs = {f: names.noun().title() if rng.random() < 0.5 else names.ident("camel") for f in files}
    tests = [" ".join(names.words(rng.choice([2, 3]))) + (" when " + names.noun() + " is " + names.adj()
                                                          if rng.random() < 0.3 else "") for _ in range(n)]
    for i in range(n):
        if rng.random() < 0.1:
            tests[i] = rng.choice(["handles failure of ", "reports error for ", "skips empty "]) + names.noun()
    verbose = n <= 16 and rng.random() < 0.5
    lines = []
    for f in dict.fromkeys(files):
        fo = [o for ff, o in zip(files, outs) if ff == f]
        lines.append(f" {'FAIL' if 'fail' in fo else 'PASS'}  {f}" + (f" ({rng.uniform(1, 9):.1f} s)" if rng.random() < 0.4 else ""))
        if verbose:
            lines.append(f"  {descs[f]}")
            for ff, t, o in zip(files, tests, outs):
                if ff == f:
                    lines.append(f"    {'✓' if o == 'pass' else '✕' if o == 'fail' else '○ skipped'} {t}" +
                                 (f" ({rng.randint(1, 80)} ms)" if o != "skip" else ""))
        if "fail" not in fo and rng.random() < 0.25:
            lines += ["  console.warn", f"    {names.noun()} request failed, retrying (attempt 1)", "",
                      f"      at {names.ident('camel')} ({f.replace('.test', '').replace('.spec', '')}:{rng.randint(5, 99)}:{rng.randint(3, 30)})"]
        for ff, t, o in zip(files, tests, outs):
            if ff == f and o == "fail":
                a, b = _assert_msg(rng)
                lines += ["", f"  ● {descs[f]} › {t}", "", "    expect(received).toBe(expected) // Object.is equality",
                          "", f"    Expected: {b}", f"    Received: {a}", "",
                          f"      at Object.<anonymous> ({f}:{rng.randint(5, 200)}:{rng.randint(5, 40)})", ""]
    nf = sum(1 for f in dict.fromkeys(files) if any(o == "fail" for ff, o in zip(files, outs) if ff == f))
    ns = len(dict.fromkeys(files))
    suites = (f"{nf} failed, " if nf else "") + f"{ns - nf} passed, {ns} total"
    c = {k: outs.count(k) for k in ("fail", "skip", "pass")}
    tparts = ([f"{c['fail']} failed"] if c["fail"] else []) + ([f"{c['skip']} skipped"] if c["skip"] else []) + \
        [f"{c['pass']} passed", f"{n} total"]
    lines += ["", f"Test Suites: {suites}", f"Tests:       {', '.join(tparts)}",
              f"Snapshots:   {rng.choice([0, 0, 2, 5])} total", f"Time:        {rng.uniform(1, 30):.3f} s",
              "Ran all test suites."]
    return "\n".join(lines)


def r_gotest(rng, names, outs, size):
    n = len(outs)
    org, proj = names.org(), names.project()
    pkgs = _groups(rng, names, n, lambda: f"github.com/{org}/{proj}/{rng.choice(['internal/', 'pkg/', ''])}{names.noun()}")
    tests = ["Test" + _tname(rng, names, "pascal") for _ in range(n)]
    verbose = n <= 20 or size >= 1.0  # skips are only visible with -v; any_skip items always use it
    lines = []
    for p in dict.fromkeys(pkgs):
        base = p.rsplit("/", 1)[-1]
        pfail = False
        for pp, t, o in zip(pkgs, tests, outs):
            if pp != p:
                continue
            d = f"({rng.uniform(0, 0.5):.2f}s)"
            if verbose:
                lines.append(f"=== RUN   {t}")
            if o == "pass":
                if verbose and rng.random() < 0.12:
                    lines.append(f"    {base}_test.go:{rng.randint(10, 300)}: {names.noun()} dial failed once, retried")
                if verbose:
                    lines.append(f"--- PASS: {t} {d}")
            elif o == "fail":
                pfail = True
                a, b = _assert_msg(rng)
                lines += [f"    {base}_test.go:{rng.randint(10, 300)}: expected {b}, got {a}", f"--- FAIL: {t} {d}"]
            elif o == "skip":
                lines += [f"--- SKIP: {t} {d}", f"    {base}_test.go:{rng.randint(10, 300)}: skipping: needs {names.noun().upper()}_URL"]
        if pfail:
            lines += ["FAIL", f"FAIL\t{p}\t{rng.uniform(0.01, 3):.3f}s"]
        else:
            if verbose:
                lines.append("PASS")
            lines.append(f"ok  \t{p}\t{rng.uniform(0.01, 3):.3f}s")
    if any(o == "fail" for o in outs):
        lines.append("FAIL")
    return "\n".join(lines)


def r_cargo(rng, names, outs, size):
    n = len(outs)
    crate = names.project()
    bins = _groups(rng, names, n, lambda: rng.choice(["src/lib.rs", f"tests/{names.noun()}.rs", "src/main.rs"]))
    tests = [f"{names.noun()}::tests::{_tname(rng, names, 'snake')}" for _ in range(n)]
    lines = [f"   Compiling {crate} v0.{rng.randint(1, 9)}.{rng.randint(0, 9)} (/build/{crate})",
             f"    Finished test [unoptimized + debuginfo] target(s) in {rng.uniform(1, 40):.2f}s"]
    for b in dict.fromkeys(bins):
        idx = [i for i, bb in enumerate(bins) if bb == b]
        kind = "unittests " if b.startswith("src") else ""
        lines += [f"     Running {kind}{b} (target/debug/deps/{crate}-{''.join(rng.choice('0123456789abcdef') for _ in range(16))})",
                  "", f"running {len(idx)} test" + ("s" if len(idx) != 1 else "")]
        for i in idx:
            lines.append(f"test {tests[i]} ... " + {"pass": "ok", "fail": "FAILED", "skip": "ignored"}[outs[i]])
        fl = [i for i in idx if outs[i] == "fail"]
        if fl:
            lines += ["", "failures:", ""]
            for i in fl[:2]:
                a, b2 = _assert_msg(rng)
                lines += [f"---- {tests[i]} stdout ----",
                          f"thread '{tests[i]}' panicked at src/{tests[i].split('::')[0]}.rs:{rng.randint(10, 400)}:{rng.randint(5, 30)}:",
                          "assertion `left == right` failed", f"  left: {a}", f" right: {b2}", ""]
            lines += ["failures:"] + [f"    {tests[i]}" for i in fl] + [""]
        c = {k: sum(outs[i] == k for i in idx) for k in ("pass", "fail", "skip")}
        lines.append(f"test result: {'FAILED' if fl else 'ok'}. {c['pass']} passed; {c['fail']} failed; "
                     f"{c['skip']} ignored; 0 measured; 0 filtered out; finished in {rng.uniform(0, 2):.2f}s")
        lines.append("")
        if fl:
            lines.append(f"error: test failed, to rerun pass `--{'lib' if kind else 'test ' + b.split('/')[-1][:-3]}`")
            break  # cargo stops at the first failing test binary
    return "\n".join(lines).rstrip()


def r_rspec(rng, names, outs, size):
    n = len(outs)
    files = _groups(rng, names, n, lambda: f"spec/{rng.choice(['models', 'services', 'requests'])}/{names.noun()}_spec.rb")
    descs = {f: case([names.noun()], "pascal") + rng.choice(["#", "."]) + names.verb() for f in files}
    tests = [" ".join(names.words(rng.choice([2, 3]))) for _ in range(n)]
    sym = {"pass": ".", "fail": "F", "error": "F", "skip": "*"}
    lines = [f"Randomized with seed {rng.randint(1000, 65000)}", "".join(sym[o] for o in outs), ""]
    pend = [i for i, o in enumerate(outs) if o == "skip"]
    if pend:
        lines += ["Pending: (Failures listed here are expected and do not affect your suite's status)", ""]
        for k, i in enumerate(pend[:3], 1):
            lines += [f"  {k}) {descs[files[i]]} {tests[i]}", "     # Temporarily skipped with xit",
                      f"     # ./{files[i]}:{rng.randint(5, 120)}", ""]
    bad = [i for i, o in enumerate(outs) if o == "fail"]
    if bad:
        lines += ["Failures:", ""]
        for k, i in enumerate(bad[:3], 1):
            a, b = _assert_msg(rng)
            lines += [f"  {k}) {descs[files[i]]} {tests[i]}", f"     Failure/Error: expect(subject.{names.verb()}).to eq({b})", "",
                      f"       expected: {b}", f"            got: {a}", "", f"     # ./{files[i]}:{rng.randint(5, 120)}", ""]
    lines.append(f"Finished in {rng.uniform(0.1, 20):.2f} seconds (files took {rng.uniform(0.5, 5):.2f} seconds to load)")
    summ = f"{n} examples, {len(bad)} failure" + ("s" if len(bad) != 1 else "")
    if pend:
        summ += f", {len(pend)} pending"
    lines.append(summ)
    if bad:
        lines += ["", "Failed examples:", ""] + [f"rspec ./{files[i]}:{rng.randint(5, 120)} # {descs[files[i]]} {tests[i]}" for i in bad]
    return "\n".join(lines)


def r_junit(rng, names, outs, size):
    n = len(outs)
    pkg = f"com.{names.org()}.{names.project()}"
    classes = _groups(rng, names, n, lambda: case([names.noun(), rng.choice(["service", "repository", "mapper"]), "test"], "pascal"))
    tests = [_tname(rng, names, "camel") for _ in range(n)]
    lines = ["[INFO] -------------------------------------------------------", "[INFO]  T E S T S",
             "[INFO] -------------------------------------------------------"]
    tot = {"run": 0, "fail": 0, "error": 0, "skip": 0}
    fails = []
    for c in dict.fromkeys(classes):
        idx = [i for i, cc in enumerate(classes) if cc == c]
        k = {o: sum(outs[i] == o for i in idx) for o in ("fail", "error", "skip")}
        lines.append(f"[INFO] Running {pkg}.{c}")
        lvl = "ERROR" if k["fail"] or k["error"] else "WARNING" if k["skip"] else "INFO"
        tail = " <<< FAILURE!" if lvl == "ERROR" else ""
        lines.append(f"[{lvl}] Tests run: {len(idx)}, Failures: {k['fail']}, Errors: {k['error']}, Skipped: {k['skip']}, "
                     f"Time elapsed: {rng.uniform(0.01, 4):.3f} s{tail} - in {pkg}.{c}")
        for i in idx:
            if outs[i] in ("fail", "error"):
                a, b = _assert_msg(rng)
                lab = "FAILURE" if outs[i] == "fail" else "ERROR"
                lines.append(f"[ERROR] {tests[i]}  Time elapsed: {rng.uniform(0, 1):.3f} s  <<< {lab}!")
                if outs[i] == "fail":
                    lines.append(f"org.opentest4j.AssertionFailedError: expected: <{b}> but was: <{a}>")
                else:
                    lines.append(f"java.lang.NullPointerException: Cannot invoke \"{pkg}.{case([names.noun()], 'pascal')}.get()\" because \"{names.noun()}\" is null")
                lines.append(f"\tat {pkg}.{c}.{tests[i]}({c}.java:{rng.randint(10, 300)})")
                fails.append((c, tests[i], outs[i], a, b))
        tot["run"] += len(idx)
        tot["fail"] += k["fail"]
        tot["error"] += k["error"]
        tot["skip"] += k["skip"]
    lines += ["[INFO] ", "[INFO] Results:", "[INFO] "]
    if any(f[2] == "fail" for f in fails):
        lines.append("[ERROR] Failures: ")
        lines += [f"[ERROR]   {c}.{t}:{rng.randint(10, 300)} expected: <{b}> but was: <{a}>" for c, t, o, a, b in fails if o == "fail"]
    if any(f[2] == "error" for f in fails):
        lines.append("[ERROR] Errors: ")
        lines += [f"[ERROR]   {c}.{t}:{rng.randint(10, 300)} NullPointer" for c, t, o, a, b in fails if o == "error"]
    lvl = "ERROR" if fails else "WARNING" if tot["skip"] else "INFO"
    lines += ["[INFO] ", f"[{lvl}] Tests run: {tot['run']}, Failures: {tot['fail']}, Errors: {tot['error']}, Skipped: {tot['skip']}",
              "[INFO] ", "[INFO] ------------------------------------------------------------------------",
              f"[INFO] BUILD {'FAILURE' if fails else 'SUCCESS'}",
              "[INFO] ------------------------------------------------------------------------"]
    return "\n".join(lines)


RENDER = {"pytest": r_pytest, "jest": r_jest, "gotest": r_gotest, "cargo": r_cargo, "rspec": r_rspec, "junit": r_junit}
MAXN = {"pytest": 120, "jest": 40, "gotest": 22, "cargo": 22, "rspec": 150, "junit": 40}


def make_tests(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    lo = 3 if size < 0.3 else 6
    n = rng.randint(lo, max(lo + 1, int(4 + size * MAXN[fmt] * rng.uniform(0.3, 1.0))))
    outs = _outcomes(rng, fmt, qid, want, n)
    art = RENDER[fmt](rng, names, outs, 1.0 if qid == "any_skip" else size)
    shown = outs
    if fmt == "cargo":  # cargo stops after the first failing binary; count only what was printed
        shown = _cargo_visible(art)
    fail = any(o in ("fail", "error") for o in shown)
    skip = any(o == "skip" for o in shown)
    if qid == "any_fail":
        ans = fail
    elif qid == "all_pass":
        if skip or "xfail" in shown:
            return None
        ans = not fail
    else:
        if "xfail" in shown:
            return None
        ans = skip
    return {}, art, "yes" if ans else "no"


def _cargo_visible(art: str) -> list[str]:
    out = []
    for ln in art.splitlines():
        if ln.startswith("test ") and " ... " in ln:
            out.append({"ok": "pass", "FAILED": "fail", "ignored": "skip"}[ln.rsplit(" ... ", 1)[1]])
    return out


TESTS = Family(
    name="tests",
    formats=["pytest", "jest", "gotest", "cargo"],
    probe_formats=["rspec", "junit"],
    questions={
        "any_fail": {
            "train": ["Did any tests fail?", "Did at least one test fail in this run?",
                      "Does this test run contain a failing test?", "Is there a test failure in this output?",
                      "Did the test run report any failures or errors?"],
            "probe": ["Did one or more tests fail or error in this output?",
                      "Does this run have any failing examples or test cases?"],
        },
        "all_pass": {
            "train": ["Did all tests pass?", "Did every test pass in this run?", "Is this test run fully green?",
                      "Did the whole test suite pass?"],
            "probe": ["Was every single test in this run successful?",
                      "Did the suite finish with zero failures and zero errors?"],
        },
        "any_skip": {
            "train": ["Were any tests skipped?", "Did this run skip any tests?", "Are there skipped tests in this output?",
                      "Was at least one test skipped?"],
            "probe": ["Did any test get skipped or marked pending in this run?",
                      "Is at least one test reported as skipped, ignored or pending?"],
        },
    },
    make=make_tests,
)
