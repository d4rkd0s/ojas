# SPDX-License-Identifier: CC0-1.0
"""Family `tlog` (v1.2): test-run logs in the layouts v1.1 missed.

Train layouts: pytest with `--tb=no` (progress dots, no FAILURES section), `pytest -q`, pytest-xdist,
tox and nox wrapping `pytest -q`, unittest, mocha, vitest and a CI job summary table that always
prints a "0 failed"-style count. Probe-only layouts: RSpec documentation format, the Maven Surefire
"Results" block, Gradle test events.

Every test gets a drawn outcome (pass, fail, error, skip, xfail); the answer is computed from the
outcomes:
- any_fail: yes iff some test failed or errored (pytest "xfailed" is not a failure);
- all_pass: yes iff every test passed (items for this question have no skips or xfails);
- any_error: yes iff some test errored (failures alone do not count);
- named_pass: yes iff the named test passed, no iff it failed; Ambiguous Input when the log prints
  no per-test names, so the named test does not appear at all (such logs always contain a failure);
- env_pass: yes iff the asked Python environment had no failing or erroring test; Ambiguous Input
  when that environment is not in the log.
Test names that contain "failure", "error" or "skip" while passing are deliberate hard negatives.
"""

from __future__ import annotations

import random

from .base import Names, case
from .base12 import Family12

ERR_FMTS = {"pytest_tbno", "pytest_q", "xdist", "tox", "nox", "unittest", "surefire"}
HARD = ["failure", "fails", "failed", "error", "errors", "skip", "skipped", "retry", "flaky", "broken"]
PYV = ["3.9", "3.10", "3.11", "3.12", "3.13"]


# ------------------------------------------------------------------------------------- outcomes
def _put(rng, outs, kind, k, only_pass=True):
    idx = [i for i, o in enumerate(outs) if o == "pass"] if only_pass else list(range(len(outs)))
    rng.shuffle(idx)
    for i in idx[:k]:
        outs[i] = kind


def _bad(rng):
    return rng.choice([1, 1, 1, 2, 2, 3, 4, 6])


def outcomes(rng, fmt, qid, want, n) -> list[str]:
    outs = ["pass"] * n
    errs = fmt in ERR_FMTS
    pyt = fmt in ("pytest_tbno", "pytest_q", "xdist", "tox", "nox")
    if qid == "any_fail":
        if want == "yes":
            if errs and rng.random() < 0.25:
                _put(rng, outs, "error", rng.choice([1, 1, 2]))
                if rng.random() < 0.4:
                    _put(rng, outs, "fail", 1)
            else:
                _put(rng, outs, "fail", _bad(rng))
        if rng.random() < 0.35:
            _put(rng, outs, "skip", rng.choice([1, 2, 3]))
        if pyt and want == "no" and rng.random() < 0.2:
            _put(rng, outs, "xfail", rng.choice([1, 2]))
    elif qid == "all_pass":
        if want == "no":
            if errs and rng.random() < 0.2:
                _put(rng, outs, "error", 1)
            else:
                _put(rng, outs, "fail", _bad(rng))
    elif qid == "any_error":
        if want == "yes":
            _put(rng, outs, "error", rng.choice([1, 1, 2, 3]))
            if rng.random() < 0.5:
                _put(rng, outs, "fail", rng.choice([1, 2]))
        elif rng.random() < 0.75:  # near miss: failures but no errors
            _put(rng, outs, "fail", _bad(rng))
        if rng.random() < 0.3:
            _put(rng, outs, "skip", rng.choice([1, 2]))
    elif qid == "named_pass":
        _put(rng, outs, "fail", _bad(rng))
        if rng.random() < 0.3:
            _put(rng, outs, "skip", 1)
    return outs


# ------------------------------------------------------------------------------------- suite
def tname(rng: random.Random, names: Names, style: str, hard: float = 0.22) -> str:
    w = names.words(rng.choice([2, 3]))
    if rng.random() < hard:
        w.insert(rng.randrange(1, len(w) + 1), rng.choice(HARD))
    return case(w, style)


def suite(rng, names, n, fmt):
    """[(file, test)] for n tests, grouped into 1-5 files."""
    k = max(1, min(n, rng.choice([1, 2, 3, 4, 5])))
    if fmt in ("mocha",):
        files = [f"test/{names.noun()}.spec.{rng.choice(['js', 'ts'])}" for _ in range(k)]
        tests = [" ".join(tname(rng, names, "snake").split("_")) for _ in range(n)]
    elif fmt == "vitest":
        files = [f"src/{names.noun()}/{names.noun()}.test.{rng.choice(['ts', 'tsx'])}" for _ in range(k)]
        tests = [" ".join(tname(rng, names, "snake").split("_")) for _ in range(n)]
    elif fmt in ("rspec_doc",):
        files = [case([names.noun()], "pascal") for _ in range(k)]
        tests = [" ".join(tname(rng, names, "snake").split("_")) for _ in range(n)]
    elif fmt in ("surefire", "gradle"):
        files = [case([names.noun(), rng.choice(["service", "mapper", "repository", "handler"]), "test"], "pascal") for _ in range(k)]
        tests = [tname(rng, names, "camel") for _ in range(n)]
    elif fmt == "ci_summary":
        files = [names.noun() for _ in range(k)]
        tests = [tname(rng, names, "snake") for _ in range(n)]
    else:
        files = [f"tests/{rng.choice(['', 'unit/', 'integration/'])}test_{names.noun()}.py" for _ in range(k)]
        tests = ["test_" + tname(rng, names, "snake") for _ in range(n)]
    seen = set()
    for i, t in enumerate(tests):  # unique names
        while t in seen:
            t = t + "_" + names.noun()
        seen.add(t)
        tests[i] = t
    return [(files[min(k - 1, int(i * k / n))], tests[i]) for i in range(n)]


def _dur(rng):
    return f"{rng.uniform(0.2, 40):.2f}s"


def pytest_summary(outs, rng, pad=True) -> str:
    c = {k: outs.count(k) for k in ("fail", "pass", "skip", "xfail", "error")}
    parts = [f"{c[k]} {w}" for k, w in (("fail", "failed"), ("pass", "passed"), ("skip", "skipped"), ("xfail", "xfailed")) if c[k]]
    if c["error"]:
        parts.append(f"{c['error']} error" + ("s" if c["error"] > 1 else ""))
    s = f"{', '.join(parts)} in {_dur(rng)}"
    if not pad:
        return s
    s = f" {s} "
    p = max(2, (80 - len(s)) // 2)
    return "=" * p + s + "=" * p


SYM = {"pass": ".", "fail": "F", "error": "E", "skip": "s", "xfail": "x"}
WORD = {"pass": "PASSED", "fail": "FAILED", "error": "ERROR", "skip": "SKIPPED", "xfail": "XFAIL"}


def _dots(st, outs, with_files=True):
    n, done, lines = len(outs), 0, []
    order = list(dict.fromkeys(f for f, _ in st))
    for f in order:
        sy = "".join(SYM[o] for (ff, _), o in zip(st, outs) if ff == f)
        done += len(sy)
        lines.append((f"{f} {sy}" if with_files else sy).ljust(70) + f" [{100 * done // n:3d}%]")
    return lines


def _verbose(st, outs):
    n = len(outs)
    return [f"{f}::{t} {WORD[o]}".ljust(70) + f" [{100 * (i + 1) // n:3d}%]" for i, ((f, t), o) in enumerate(zip(st, outs))]


def _header(rng, names, n, proj):
    return ["=" * 29 + " test session starts " + "=" * 30,
            f"platform linux -- Python 3.{rng.choice([10, 11, 12])}.{rng.randint(1, 9)}, pytest-{rng.choice(['7.4.4', '8.1.1', '8.2.2', '8.3.4'])}, pluggy-1.5.0",
            f"rootdir: /home/ci/{proj}", f"collected {n} items", ""]


def _short_summary(st, outs, rng):
    out = []
    for (f, t), o in zip(st, outs):
        if o in ("fail", "error"):
            out.append(f"{'FAILED' if o == 'fail' else 'ERROR'} {f}::{t}" + (" - assert" if o == "fail" else " - fixture not found"))
    return out


def r_pytest_tbno(rng, names, st, outs, show_names):
    proj = names.project()
    lines = _header(rng, names, len(outs), proj) if rng.random() < 0.85 else []
    lines += _verbose(st, outs) if show_names else _dots(st, outs)
    if not any(o in ("fail", "error") for o in outs) and rng.random() < 0.3:
        lines += ["", "=" * 30 + " warnings summary " + "=" * 30,
                  f"  /home/ci/{proj}/src/{names.noun()}.py:{rng.randint(10, 99)}: UserWarning: {names.noun()} lookup failed, using default"]
    if show_names and any(o in ("fail", "error") for o in outs) and rng.random() < 0.5:
        lines += ["=" * 28 + " short test summary info " + "=" * 27] + _short_summary(st, outs, rng)
    lines.append(pytest_summary(outs, rng))
    return "\n".join(lines)


def r_pytest_q(rng, names, st, outs, show_names, pad=False):
    lines = [f"{f}::{t} {WORD[o]}" for (f, t), o in zip(st, outs)] if show_names else _dots(st, outs, with_files=rng.random() < 0.5)
    if show_names and any(o in ("fail", "error") for o in outs) and rng.random() < 0.6:
        lines += ["=" * 28 + " short test summary info " + "=" * 27] + _short_summary(st, outs, rng)
    lines.append(pytest_summary(outs, rng, pad=pad))
    return "\n".join(lines)


def r_xdist(rng, names, st, outs, show_names):
    w = rng.choice([2, 4, 8])
    n = len(outs)
    lines = _header(rng, names, n, names.project())[:3] + [f"created: {w}/{w} workers", f"{w} workers [{n} items]", ""]
    if show_names:
        order = list(range(n))
        rng.shuffle(order)
        for k, i in enumerate(order, 1):
            f, t = st[i]
            lines.append(f"[gw{rng.randrange(w)}] [{100 * k // n:3d}%] {WORD[outs[i]]} {f}::{t}")
    else:
        sy = [SYM[o] for o in outs]
        rng.shuffle(sy)
        for k in range(0, n, 60):
            chunk = "".join(sy[k:k + 60])
            lines.append(chunk.ljust(70) + f" [{100 * min(n, k + 60) // n:3d}%]")
    lines.append(pytest_summary(outs, rng))
    return "\n".join(lines)


def r_unittest(rng, names, st, outs, show_names):
    cls = {f: case([f.rsplit("_", 1)[-1][:-3], "tests"], "pascal") for f, _ in st}
    lines = []
    if show_names:
        for (f, t), o in zip(st, outs):
            mod = f[:-3].replace("/", ".")
            tail = {"pass": "ok", "fail": "FAIL", "error": "ERROR", "skip": f"skipped '{names.noun()} not configured'"}[o]
            lines.append(f"{t} ({mod}.{cls[f]}.{t}) ... {tail}")
    else:
        lines.append("".join({"pass": ".", "fail": "F", "error": "E", "skip": "s"}[o] for o in outs))
    shown = 0
    for (f, t), o in zip(st, outs):
        if o in ("fail", "error") and shown < 2:
            shown += 1
            mod = f[:-3].replace("/", ".")
            lines += ["=" * 70, f"{'FAIL' if o == 'fail' else 'ERROR'}: {t} ({mod}.{cls[f]}.{t})", "-" * 70,
                      "Traceback (most recent call last):",
                      f'  File "/home/ci/{names.project()}/{f}", line {rng.randint(10, 300)}, in {t}']
            if o == "fail":
                a, b = rng.randint(1, 99), rng.randint(100, 200)
                lines += ["    self.assertEqual(result, expected)", f"AssertionError: {a} != {b}"]
            else:
                lines += [f"    client = {names.noun()}_client()", f"ConnectionError: {names.noun()} service unavailable"]
    c = {k: outs.count(k) for k in ("fail", "error", "skip")}
    lines += ["", "-" * 70, f"Ran {len(outs)} test{'s' if len(outs) != 1 else ''} in {rng.uniform(0.01, 9):.3f}s", ""]
    if c["fail"] or c["error"]:
        bits = [f"failures={c['fail']}"] * bool(c["fail"]) + [f"errors={c['error']}"] * bool(c["error"]) + [f"skipped={c['skip']}"] * bool(c["skip"])
        lines.append(f"FAILED ({', '.join(bits)})")
    else:
        lines.append("OK" + (f" (skipped={c['skip']})" if c["skip"] else ""))
    return "\n".join(lines)


def r_mocha(rng, names, st, outs, show_names):
    lines = [""]
    k = 0
    fails = []
    for f in dict.fromkeys(ff for ff, _ in st):
        suite_name = case([f.split("/")[-1].split(".")[0]], "pascal")
        lines.append(f"  {suite_name}")
        for (ff, t), o in zip(st, outs):
            if ff != f:
                continue
            if o == "pass":
                lines.append(f"    {rng.choice(['✓', '✔'])} {t}" + (f" ({rng.randint(1, 90)}ms)" if rng.random() < 0.4 else ""))
            elif o == "fail":
                k += 1
                fails.append((suite_name, t, f))
                lines.append(f"    {k}) {t}")
            else:
                lines.append(f"    - {t}")
        lines.append("")
    c = {x: outs.count(x) for x in ("pass", "fail", "skip")}
    lines.append(f"  {c['pass']} passing ({rng.randint(20, 900)}ms)")
    if c["skip"]:
        lines.append(f"  {c['skip']} pending")
    if c["fail"]:
        lines.append(f"  {c['fail']} failing")
        lines.append("")
        for i, (s, t, f) in enumerate(fails[:2], 1):
            a, b = rng.randint(1, 99), rng.randint(100, 200)
            lines += [f"  {i}) {s}", f"       {t}:", f"     AssertionError: expected {a} to equal {b}",
                      f"      at Context.<anonymous> ({f}:{rng.randint(5, 200)}:{rng.randint(3, 30)})", ""]
    return "\n".join(lines).rstrip()


def r_vitest(rng, names, st, outs, show_names):
    lines = []
    nfiles = {"fail": 0, "pass": 0, "skip": 0}
    for f in dict.fromkeys(ff for ff, _ in st):
        fo = [(t, o) for (ff, t), o in zip(st, outs) if ff == f]
        nf = sum(o == "fail" for _, o in fo)
        ns = sum(o == "skip" for _, o in fo)
        if nf:
            nfiles["fail"] += 1
            lines.append(f" ❯ {f} ({len(fo)} tests | {nf} failed) {rng.randint(5, 400)}ms")
            for t, o in fo:
                if o == "fail":
                    lines += [f"   × {t} {rng.randint(1, 40)}ms", f"     → expected {rng.randint(1, 99)} to be {rng.randint(100, 200)}"]
        elif ns == len(fo):
            nfiles["skip"] += 1
            lines.append(f" ↓ {f} ({len(fo)} tests | {ns} skipped)")
        else:
            nfiles["pass"] += 1
            lines.append(f" ✓ {f} ({len(fo)} tests" + (f" | {ns} skipped" if ns else "") + f") {rng.randint(5, 400)}ms")
    c = {x: outs.count(x) for x in ("pass", "fail", "skip")}
    fparts = [f"{nfiles['fail']} failed"] * bool(nfiles["fail"]) + [f"{nfiles['pass']} passed"] * bool(nfiles["pass"]) + \
        [f"{nfiles['skip']} skipped"] * bool(nfiles["skip"])
    tparts = [f"{c['fail']} failed"] * bool(c["fail"]) + [f"{c['pass']} passed"] * bool(c["pass"]) + [f"{c['skip']} skipped"] * bool(c["skip"])
    lines += ["", f" Test Files  {' | '.join(fparts)} ({sum(nfiles.values())})",
              f"      Tests  {' | '.join(tparts)} ({len(outs)})",
              f"   Start at  {rng.randint(8, 19):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
              f"   Duration  {rng.uniform(0.3, 20):.2f}s"]
    return "\n".join(lines)


def r_ci_summary(rng, names, st, outs, show_names):
    lines = [rng.choice(["## Test results", "### Test Report", "Test summary"]), "",
             "| Suite | Passed | Failed | Skipped | Time |", "|---|---|---|---|---|"]
    for f in dict.fromkeys(ff for ff, _ in st):
        fo = [o for (ff, _), o in zip(st, outs) if ff == f]
        lines.append(f"| {f} | {fo.count('pass')} | {fo.count('fail')} | {fo.count('skip')} | {rng.uniform(0.1, 30):.1f}s |")
    c = {x: outs.count(x) for x in ("pass", "fail", "skip")}
    lines += ["", rng.choice(["Total: {p} passed, {f} failed, {s} skipped", "**{p} passed, {f} failed and {s} skipped**",
                               "Overall: {p} passed / {f} failed / {s} skipped"]).format(p=c["pass"], f=c["fail"], s=c["skip"])]
    fl = [(f, t) for (f, t), o in zip(st, outs) if o == "fail"]
    if fl:
        lines += ["", "Failed tests:"] + [f"- {f} > {t}" for f, t in fl[:4]]
    return "\n".join(lines)


def r_rspec_doc(rng, names, st, outs, show_names):
    lines = [f"Randomized with seed {rng.randint(1000, 65000)}", ""]
    k = 0
    fails = []
    for f in dict.fromkeys(ff for ff, _ in st):
        lines += [f, f"  #{names.verb()}"]
        for (ff, t), o in zip(st, outs):
            if ff != f:
                continue
            if o == "fail":
                k += 1
                fails.append((f, t))
                lines.append(f"    {t} (FAILED - {k})")
            elif o == "skip":
                lines.append(f"    {t} (PENDING: Temporarily skipped with xit)")
            else:
                lines.append(f"    {t}")
        lines.append("")
    if fails:
        lines += ["Failures:", ""]
        for i, (f, t) in enumerate(fails[:2], 1):
            a, b = rng.randint(1, 99), rng.randint(100, 200)
            lines += [f"  {i}) {f} {t}", f"     Failure/Error: expect(result).to eq({b})", f"       expected: {b}", f"            got: {a}", ""]
    c = {x: outs.count(x) for x in ("fail", "skip")}
    lines.append(f"Finished in {rng.uniform(0.1, 20):.2f} seconds (files took {rng.uniform(0.5, 5):.2f} seconds to load)")
    s = f"{len(outs)} examples, {c['fail']} failure{'s' if c['fail'] != 1 else ''}"
    if c["skip"]:
        s += f", {c['skip']} pending"
    lines.append(s)
    return "\n".join(lines)


def r_surefire(rng, names, st, outs, show_names):
    pkg = f"com.{names.org()}.{names.project()}"
    lines = []
    for f in dict.fromkeys(ff for ff, _ in st):
        fo = [o for (ff, _), o in zip(st, outs) if ff == f]
        bad = fo.count("fail") + fo.count("error")
        lines.append(f"[{'ERROR' if bad else 'INFO'}] Tests run: {len(fo)}, Failures: {fo.count('fail')}, Errors: {fo.count('error')}, "
                     f"Skipped: {fo.count('skip')}, Time elapsed: {rng.uniform(0.01, 4):.3f} s{' <<< FAILURE!' if bad else ''} -- in {pkg}.{f}")
    lines += ["[INFO] ", "[INFO] Results:", "[INFO] "]
    fl = [(f, t) for (f, t), o in zip(st, outs) if o == "fail"]
    er = [(f, t) for (f, t), o in zip(st, outs) if o == "error"]
    if fl:
        lines += ["[ERROR] Failures: "] + [f"[ERROR]   {f}.{t}:{rng.randint(10, 300)} expected: <{rng.randint(100, 200)}> but was: <{rng.randint(1, 99)}>" for f, t in fl[:4]]
    if er:
        lines += ["[ERROR] Errors: "] + [f"[ERROR]   {f}.{t}:{rng.randint(10, 300)} » IllegalState {names.noun()} pool closed" for f, t in er[:4]]
    c = {x: outs.count(x) for x in ("fail", "error", "skip")}
    bad = c["fail"] + c["error"]
    lines += ["[INFO] ", f"[{'ERROR' if bad else 'WARNING' if c['skip'] else 'INFO'}] Tests run: {len(outs)}, Failures: {c['fail']}, "
                         f"Errors: {c['error']}, Skipped: {c['skip']}", "[INFO] ",
              "[INFO] " + "-" * 72, f"[INFO] BUILD {'FAILURE' if bad else 'SUCCESS'}", "[INFO] " + "-" * 72]
    return "\n".join(lines)


def r_gradle(rng, names, st, outs, show_names):
    lines = ["> Task :compileJava UP-TO-DATE", "> Task :compileTestJava", "> Task :test", ""]
    for (f, t), o in zip(st, outs):
        lines.append(f"{f} > {t}() {WORD[o] if o != 'skip' else 'SKIPPED'}")
        if o == "fail":
            lines.append(f"    org.opentest4j.AssertionFailedError at {f}.java:{rng.randint(10, 300)}")
    c = {x: outs.count(x) for x in ("fail", "skip")}
    if c["fail"]:
        s = f"{len(outs)} tests completed, {c['fail']} failed" + (f", {c['skip']} skipped" if c["skip"] else "")
        lines += ["", s, "", "> Task :test FAILED", "", "FAILURE: Build failed with an exception.", "",
                  f"BUILD FAILED in {rng.randint(3, 90)}s"]
    else:
        lines += ["", f"BUILD SUCCESSFUL in {rng.randint(3, 90)}s", f"{rng.randint(3, 9)} actionable tasks: {rng.randint(1, 3)} executed, {rng.randint(1, 5)} up-to-date"]
    return "\n".join(lines)


RENDER = {"pytest_tbno": r_pytest_tbno, "pytest_q": r_pytest_q, "xdist": r_xdist, "unittest": r_unittest,
          "mocha": r_mocha, "vitest": r_vitest, "ci_summary": r_ci_summary, "rspec_doc": r_rspec_doc,
          "surefire": r_surefire, "gradle": r_gradle}
MAXN = {"pytest_tbno": 110, "pytest_q": 110, "xdist": 160, "unittest": 40, "mocha": 22, "vitest": 30,
        "ci_summary": 60, "rspec_doc": 18, "surefire": 60, "gradle": 18, "tox": 40, "nox": 40}
VERBOSE_MAX = 14


# ------------------------------------------------------------------------------------- tox / nox
def r_envs(fmt, rng, names, envs, size):
    """envs: [(python version, suite, outcomes)] -> tox 4 / tox 3 / nox log."""
    proj = names.project()
    lines = []
    tox4 = rng.random() < 0.7
    res = []
    for v, st, outs in envs:
        bad = any(o in ("fail", "error") for o in outs)
        body = r_pytest_q(rng, names, st, outs, show_names=False)
        e = "py" + v.replace(".", "")
        if fmt == "tox":
            if tox4:
                lines += [f"{e}: install_deps> python -I -m pip install pytest", f"{e}: commands[0]> pytest -q", body,
                          f"{e}: exit {1 if bad else 0} ({rng.uniform(1, 30):.2f} seconds) /home/ci/{proj}> pytest -q pid={rng.randint(1000, 60000)}"]
            else:
                lines += [f"{e} installed: pytest==8.2.2,pluggy==1.5.0", f"{e} run-test: commands[0] | pytest -q", body]
            res.append((e, bad))
        else:
            s = f"tests-{v}"
            lines += [f"nox > Running session {s}", f"nox > Creating virtual environment (virtualenv) using python{v} in .nox/tests-{v.replace('.', '-')}",
                      "nox > python -m pip install -e '.[test]'", "nox > pytest -q", body]
            if bad:
                lines += ["nox > Command pytest -q failed with exit code 1", f"nox > Session {s} failed."]
            else:
                lines.append(f"nox > Session {s} was successful in {rng.randint(3, 90)} seconds.")
            res.append((s, bad))
    if fmt == "tox":
        if tox4:
            for e, bad in res:
                su, cm = rng.uniform(1, 9), rng.uniform(1, 50)
                lines.append(f"  {e}: {'FAIL code 1' if bad else 'OK'} ({su + cm:.2f}=setup[{su:.2f}]+cmd[{cm:.2f}] seconds)")
            lines.append(f"  {'evaluation failed :(' if any(b for _, b in res) else 'congratulations :)'} ({rng.uniform(5, 120):.2f} seconds)")
        else:
            lines.append("_" * 20 + " summary " + "_" * 20)
            for e, bad in res:
                lines.append(f"ERROR:   {e}: commands failed" if bad else f"  {e}: commands succeeded")
            if not any(b for _, b in res):
                lines.append("  congratulations :)")
    elif len(res) > 1:
        lines.append("nox > Ran multiple sessions:")
        for s, bad in res:
            lines.append(f"nox > * {s}: {'failed' if bad else 'success'}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- makers
def _n(rng, fmt, size, verbose):
    hi = VERBOSE_MAX if verbose else MAXN[fmt]
    lo = 3 if size < 0.3 else 5
    return rng.randint(lo, max(lo + 1, int(4 + size * hi * rng.uniform(0.3, 1.0))))


def _fail_named_pass(rng, names, st, outs, style):
    """Hard negative for any_fail=no: a passing test whose name says failure/error."""
    i = rng.randrange(len(st))
    if outs[i] == "pass":
        f, t = st[i]
        w = rng.choice(["handles_failure", "reports_error", "retries_after_failure", "logs_failed_login", "error_message"])
        st[i] = (f, ("test_" if t.startswith("test_") else "") + (w if style == "snake" else case(w.split("_"), "camel")) + "_" + names.noun())


def _envs(rng, names, fmt, qid, want, size, ask=None):
    k = rng.choice([1, 2, 2, 3])
    vs = rng.sample(PYV, k)
    if ask is not None and ask not in vs:
        vs[rng.randrange(k)] = ask
    vs.sort(key=PYV.index)
    n = _n(rng, fmt, size * 0.6, False)
    st = suite(rng, names, n, "pytest_q")
    envs = []
    j = rng.randrange(k)
    for i, v in enumerate(vs):
        if qid == "env_pass":
            if v == ask:
                o = outcomes(rng, fmt, "all_pass", want, n)
                if want == "yes" and rng.random() < 0.3:
                    _put(rng, o, "skip", 1)
            else:
                o = outcomes(rng, fmt, "any_fail", rng.choice(["yes", "no"]), n)
        elif qid == "any_fail":
            o = outcomes(rng, fmt, qid, want if i == j else ("no" if want == "no" else rng.choice(["yes", "no"])), n)
        elif qid == "all_pass":
            o = outcomes(rng, fmt, qid, want if i == j else ("yes" if want == "yes" else rng.choice(["yes", "no"])), n)
        else:  # any_error
            o = outcomes(rng, fmt, qid, want if i == j else ("no" if want == "no" else rng.choice(["yes", "no"])), n)
        envs.append((v, st, o))
    return envs


def _answer(qid, outs):
    if qid == "any_fail":
        return any(o in ("fail", "error") for o in outs)
    if qid == "all_pass":
        return all(o == "pass" for o in outs)
    if qid == "any_error":
        return "error" in outs
    raise ValueError(qid)


def make_tlog(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    if fmt in ("tox", "nox"):
        if qid == "env_pass":
            ask = rng.choice(PYV)
            envs = _envs(rng, names, fmt, qid, want, size, ask=ask)
            art = r_envs(fmt, rng, names, envs, size)
            outs = [o for v, _, o in envs if v == ask][0]
            ans = not any(o in ("fail", "error") for o in outs)
            return {"V": ask}, art, "yes" if ans else "no"
        envs = _envs(rng, names, fmt, qid, want, size)
        allo = [o for _, _, os_ in envs for o in os_]
        if qid == "all_pass" and any(o in ("skip", "xfail") for o in allo):
            return None
        art = r_envs(fmt, rng, names, envs, size)
        return {}, art, "yes" if _answer(qid, allo) else "no"
    if qid == "named_pass":
        n = _n(rng, fmt, size, True)
        st = suite(rng, names, n, fmt)
        outs = outcomes(rng, fmt, qid, want, n)
        cand = [i for i, o in enumerate(outs) if o == ("pass" if want == "yes" else "fail")]
        if not cand:
            return None
        i = rng.choice(cand)
        art = RENDER[fmt](rng, names, st, outs, True)
        return {"T": st[i][1]}, art, want
    verbose = fmt in ("pytest_tbno", "pytest_q", "xdist", "unittest") and rng.random() < 0.4
    n = _n(rng, fmt, size, verbose or fmt in ("rspec_doc", "gradle", "mocha"))
    st = suite(rng, names, n, fmt)
    outs = outcomes(rng, fmt, qid, want, n)
    if fmt not in ERR_FMTS:
        outs = ["fail" if o == "error" else o for o in outs]
    if fmt not in ("pytest_tbno", "pytest_q", "xdist"):
        outs = ["pass" if o == "xfail" else o for o in outs]
    if qid == "all_pass" and any(o in ("skip", "xfail") for o in outs):
        return None
    if qid == "any_fail" and want == "no" and rng.random() < 0.6:
        _fail_named_pass(rng, names, st, outs, "camel" if fmt in ("surefire", "gradle") else "snake")
    art = RENDER[fmt](rng, names, st, outs, verbose)
    return {}, art, "yes" if _answer(qid, outs) else "no"


def pair_tlog(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    """(slots, ambiguous artifact, answerable twin, twin answer)."""
    if qid == "named_pass":
        if fmt not in ("pytest_tbno", "pytest_q", "xdist"):
            return None
        n = _n(rng, fmt, size, True)
        st = suite(rng, names, n, fmt)
        outs = outcomes(rng, fmt, qid, want, n)
        cand = [i for i, o in enumerate(outs) if o == ("pass" if want == "yes" else "fail")]
        if not cand:
            return None
        t = st[rng.choice(cand)][1]
        sub = random.Random(rng.random())
        amb = RENDER[fmt](random.Random(sub.random()), names, st, outs, False)
        twin = RENDER[fmt](random.Random(sub.random()), names, st, outs, True)
        if t in amb:
            return None
        return {"T": t}, amb, twin, want
    if qid == "env_pass":
        ask = rng.choice(PYV)
        envs = _envs(rng, names, fmt, qid, want, size, ask=ask)
        others = [v for v in PYV if v not in {e[0] for e in envs}]
        if not others:
            return None
        # ambiguous half: the asked environment is replaced by one the question does not ask about
        repl = rng.choice(others)
        amb_envs = sorted([(repl if v == ask else v, s, o) for v, s, o in envs], key=lambda e: PYV.index(e[0]))
        seed = rng.random()
        amb = r_envs(fmt, random.Random(seed), names, amb_envs, size)
        twin = r_envs(fmt, random.Random(seed), names, envs, size)
        outs = [o for v, _, o in envs if v == ask][0]
        ans = "no" if any(o in ("fail", "error") for o in outs) else "yes"
        return {"V": ask}, amb, twin, ans
    return None


TLOG = Family12(
    name="tlog",
    formats=["pytest_tbno", "pytest_q", "xdist", "tox", "nox", "unittest", "mocha", "vitest", "ci_summary"],
    probe_formats=["rspec_doc", "surefire", "gradle"],
    questions={
        "any_fail": {
            "train": ["Did any tests fail?", "Did at least one test fail in this run?", "Is there a test failure in this output?",
                      "Did this test run report any failures or errors?", "Are there failing tests in this log?"],
            "probe": ["Did the run end with one or more failing or erroring tests?", "Is any test reported as failed or errored here?"],
        },
        "all_pass": {
            "train": ["Did all tests pass?", "Did every test pass in this run?", "Is this test run fully green?",
                      "Did the whole suite pass with no failures?"],
            "probe": ["Did every test in this log succeed?", "Is the run free of failures and errors?"],
        },
        "any_error": {
            "train": ["Did any test error out (an error, not an assertion failure)?",
                      "Are there any test errors, as opposed to failures, in this run?",
                      "Did any test end with an error rather than a failed assertion?"],
            "probe": ["Is at least one test reported as an error (not a failure)?",
                      "Did this run record any errored tests, not counting plain failures?"],
        },
        "named_pass": {
            "train": ["Did {T} pass?", "Did the test {T} pass in this run?", "Was {T} successful?"],
            "probe": ["Did {T} succeed in this run?", "Is {T} reported as passing?"],
        },
        "env_pass": {
            "train": ["Did the tests pass on Python {V}?", "Was the test run on Python {V} successful?",
                      "Did the Python {V} environment pass its tests?"],
            "probe": ["Did everything pass under Python {V}?", "Is the Python {V} run green?"],
        },
    },
    make=make_tlog,
    qformats={"any_error": ["pytest_tbno", "pytest_q", "xdist", "tox", "nox", "unittest"],
              "named_pass": ["pytest_tbno", "pytest_q", "xdist"], "env_pass": ["tox", "nox"]},
    probe_qformats={"any_error": ["surefire"], "named_pass": [], "env_pass": []},
    pair=pair_tlog,
    amb_qids={"named_pass", "env_pass"},
    amb_share=0.10,
)
