# SPDX-License-Identifier: CC0-1.0
"""Independent label checks for the v1.1 program generators.

Each checker reads only the rendered text (plus the question's slot values) and recomputes the
answer with its own parsing, without importing the generator's label logic. Used by
tests/test_progen_labels.py and tests/test_progen_data.py.
"""

from __future__ import annotations

import configparser
import json
import re

import tomllib
import yaml

# ------------------------------------------------------------------------------------ diff helpers


def sides(diff: str):
    rem, add, bef, aft = [], [], [], []
    for ln in diff.splitlines():
        if ln.startswith(("--- ", "+++ ", "diff --git", "index ", "@@", "new file", "deleted file")):
            continue
        if ln.startswith("-"):
            rem.append(ln[1:]); bef.append(ln[1:])
        elif ln.startswith("+"):
            add.append(ln[1:]); aft.append(ln[1:])
        else:
            t = ln[1:] if ln.startswith(" ") else ln
            bef.append(t); aft.append(t)
    return rem, add, bef, aft


def split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<[({":
            depth += 1
        elif ch in ">])}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


SIG_RE = {
    "py": re.compile(r"^\s*def (\w+)\((.*)\)(?:\s*->\s*(.+?))?:\s*$"),
    "js": re.compile(r"^\s*(export )?(?:async )?function (\w+)\((.*)\)\s*(?::\s*(.+?))?\s*\{\s*$"),
    "go": re.compile(r"^func (\w+)\((.*?)\)\s*(.*?)\s*\{\s*$"),
    "java": re.compile(r"^\s*(public|private) static (.+?) (\w+)\((.*)\) \{\s*$"),
    "rb": re.compile(r"^\s*(private )?def (\w+)(?:\((.*)\))?\s*$"),
}


def parse_sig(line: str, lang: str):
    """-> (name, public, params[(name, type)], defaults, ret) or None."""
    L = "js" if lang in ("js", "ts") else lang
    m = SIG_RE[L].match(line)
    if not m:
        return None
    if L == "py":
        name, ps, ret = m.group(1), m.group(2), m.group(3)
        public = not name.startswith("_")
    elif L == "js":
        public, name, ps, ret = bool(m.group(1)), m.group(2), m.group(3), m.group(4)
    elif L == "go":
        name, ps, ret = m.group(1), m.group(2), m.group(3)
        public = name[0].isupper()
    elif L == "java":
        public, ret, name, ps = m.group(1) == "public", m.group(2), m.group(3), m.group(4)
    else:
        public, name, ps, ret = not m.group(1), m.group(2), m.group(3) or "", None
    params, defaults = [], []
    for p in split_top(ps):
        d = None
        if "=" in p and L != "go":
            p, d = [x.strip() for x in p.split("=", 1)]
        if L == "go":
            n, t = p.split(" ", 1)
        elif L == "java":
            t, n = p.rsplit(" ", 1)
        elif ":" in p:
            n, t = [x.strip() for x in p.split(":", 1)]
        else:
            n, t = p, None
        params.append((n, t))
        defaults.append(d)
    return name, public, tuple(params), tuple(defaults), (ret or "").strip() or None


def sig_lines(lines, lang):
    out = []
    for ln in lines:
        s = parse_sig(ln, lang)
        if s:
            out.append(s)
    return out


def lang_of_path(path: str) -> str:
    return {"py": "py", "js": "js", "ts": "ts", "go": "go", "java": "java", "rb": "rb"}[path.rsplit(".", 1)[-1]]


def per_file(diff: str):
    """[(path, file diff text)]"""
    parts = re.split(r"(?m)^(?=diff --git )", diff)
    out = []
    for p in parts:
        m = re.match(r"diff --git a/(\S+) b/", p)
        if m:
            out.append((m.group(1), p))
    return out


# ------------------------------------------------------------------------------------ families


def check_sig(qid: str, slots: dict, text: str) -> str:
    changed = False
    for path, d in per_file(text):
        lang = lang_of_path(path)
        rem, add, _, _ = sides(d)
        rs, as_ = sig_lines(rem, lang), sig_lines(add, lang)
        if qid == "sig_x":
            X = slots["X"]
            a = sorted(re.sub(r"\s+", "", repr(s)) for s in rs if s[0] == X)
            b = sorted(re.sub(r"\s+", "", repr(s)) for s in as_ if s[0] == X)
            changed |= a != b
        else:
            before = {s[0]: s for s in rs if s[1]}
            after = {s[0]: s for s in as_ if s[1]}
            for n in before.keys() & after.keys():
                changed |= before[n][2] != after[n][2]
    return "yes" if changed else "no"


def check_api(qid: str, slots: dict, text: str) -> str:
    removed = False
    for path, d in per_file(text):
        lang = lang_of_path(path)
        rem, add, _, _ = sides(d)
        before = {s[0] for s in sig_lines(rem, lang) if s[1]}
        after = {s[0] for s in sig_lines(add, lang) if s[1]}
        removed |= bool(before - after)
    return "yes" if removed else "no"


def check_tests(fmt: str, qid: str, text: str) -> str:
    fail = skip = xfail = 0
    if fmt == "pytest":
        last = [ln for ln in text.splitlines() if ln.startswith("=") and " in " in ln][-1]
        get = lambda w: sum(int(x) for x in re.findall(rf"(\d+) {w}\b", last))
        fail, skip, xfail = get("failed") + get("errors?"), get("skipped"), get("xfailed")
    elif fmt == "jest":
        ln = next(ln for ln in text.splitlines() if ln.startswith("Tests:"))
        m = lambda w: int((re.search(rf"(\d+) {w}", ln) or [0, 0])[1])
        fail, skip = m("failed"), m("skipped")
    elif fmt == "gotest":
        fail = len(re.findall(r"(?m)^--- FAIL: ", text)) + len(re.findall(r"(?m)^FAIL\t", text))
        skip = len(re.findall(r"(?m)^--- SKIP: ", text))
    elif fmt == "cargo":
        for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text):
            fail += int(m.group(2)); skip += int(m.group(3))
    elif fmt == "rspec":
        m = re.search(r"(\d+) examples?, (\d+) failures?(?:, (\d+) pending)?", text)
        fail, skip = int(m.group(2)), int(m.group(3) or 0)
    elif fmt == "junit":
        m = [x for x in re.finditer(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)$", text, re.M)][-1]
        fail, skip = int(m.group(2)) + int(m.group(3)), int(m.group(4))
    if qid == "any_fail":
        return "yes" if fail else "no"
    if qid == "all_pass":
        assert not skip and not xfail, "all_pass items must not contain skips"
        return "yes" if not fail else "no"
    assert not xfail
    return "yes" if skip else "no"


def file_kind(p: str) -> str:
    low = p.lower()
    name = low.rsplit("/", 1)[-1]
    top = low.split("/")[0]
    if re.match(r"^(\.github/workflows/|\.circleci/|\.buildkite/)", low) or name in {
            ".gitlab-ci.yml", "jenkinsfile", "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml", ".drone.yml", ".woodpecker.yml"}:
        return "ci"
    if top in {"tests", "test", "spec"} or "/__tests__/" in "/" + low or "/src/test/" in "/" + low or \
            re.search(r"(_test\.go|\.test\.[jt]sx?|\.spec\.[jt]s|_spec\.rb|_test\.rb)$", name) or re.match(r"test_.*\.py$", name):
        return "test"
    if top in {"migrations", "alembic", "prisma"} or "/db/" in "/" + low or "/migrate/" in low or "/migration/" in low or \
            name in {"schema.sql", "structure.sql"} or name.endswith("_repository.py") or low.startswith("internal/store/"):
        return "db"
    if re.search(r"\.(md|rst|adoc)$", name) or top in {"docs", "doc", "guides"}:
        return "docs"
    return "other"


def changed_paths(fmt: str, text: str) -> list[str]:
    if fmt == "diff":
        return re.findall(r"(?m)^diff --git a/(\S+) b/", text)
    if fmt == "stat":
        return [m.group(1) for m in re.finditer(r"(?m)^ (\S+)\s+\|\s+\d+", text)]
    if fmt == "namestatus":
        return re.findall(r"(?m)^[MAD]\t(\S+)$", text)
    if fmt == "porcelain":
        return re.findall(r"(?m)^(?: M|A | D) (\S+)$", text)
    raise ValueError(fmt)


def check_files(fmt: str, qid: str, text: str) -> str:
    kinds = [file_kind(p) for p in changed_paths(fmt, text)]
    assert kinds
    if qid == "only_tests":
        return "yes" if all(k == "test" for k in kinds) else "no"
    target = {"db": "db", "ci": "ci", "docs": "docs"}[qid]
    return "yes" if target in kinds else "no"


def check_sql(fmt: str, qid: str, text: str) -> str:
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith(("--", "#"))]
    body = "\n".join(lines)
    if fmt == "alembic":
        body = body.split("def downgrade")[0]
    drop_col = {"alembic": r"op\.drop_column\(", "rails": r"^\s*remove_column "}.get(fmt, r"DROP COLUMN")
    drop_tab = {"alembic": r"op\.drop_table\(|TRUNCATE TABLE", "rails": r"^\s*drop_table |TRUNCATE TABLE"}.get(fmt, r"DROP TABLE|TRUNCATE TABLE")
    has = lambda p: re.search(p, body, re.M) is not None
    if qid == "drop_col":
        return "yes" if has(drop_col) else "no"
    if qid == "destructive":
        return "yes" if has(drop_col) or has(drop_tab) else "no"
    risky = False
    for ln in lines:
        if fmt in ("postgres", "mysql"):
            risky |= bool(re.search(r"ADD COLUMN .* NOT NULL", ln) and "DEFAULT" not in ln) or "SET NOT NULL" in ln
        elif fmt == "tsql":
            risky |= bool(re.match(r"ALTER TABLE \S+ (ADD \w+|ALTER COLUMN \w+) .*\bNOT NULL;", ln) and "DEFAULT" not in ln)
        elif fmt == "alembic":
            risky |= ("add_column" in ln and "nullable=False" in ln and "server_default" not in ln) or \
                     ("alter_column" in ln and "nullable=False" in ln)
        elif fmt == "rails":
            risky |= ("add_column" in ln and "null: false" in ln and "default:" not in ln) or \
                     bool(re.search(r"change_column_null .*, false$", ln))
    return "yes" if risky else "no"


DEP_LINE = {
    "requirements": re.compile(r"^([A-Za-z0-9_.\-]+)\s*([^#\s]*)"),
    "packagejson": re.compile(r'^\s*"([^"]+)":\s*"([^"]*)",?$'),
    "cargo": re.compile(r'^([A-Za-z0-9_\-]+) = (?:"([^"]+)"|\{ version = "([^"]+)")'),
    "gomod": re.compile(r"^\t(\S+) (v\S+)"),
    "gemfile": re.compile(r"^\s*gem '([^']+)'(?:, '([^']+)')?"),
    "poetry": re.compile(r'^([A-Za-z0-9_\-]+) = "([^"]+)"'),
}
NOT_DEPS = {"name", "version", "private", "test", "build", "edition", "python"}


def dep_map(fmt: str, lines) -> dict:
    out = {}
    for ln in lines:
        if ln.startswith("#"):
            continue
        m = DEP_LINE[fmt].match(ln)
        if m and m.group(1) not in NOT_DEPS:
            out[m.group(1)] = next((g for g in m.groups()[1:] if g is not None), "")
    return out


def exact(fmt: str, spec: str) -> bool:
    if fmt == "requirements":
        return spec.startswith("==")
    if fmt == "cargo":
        return spec.startswith("=") and not spec.startswith("==")
    if fmt in ("packagejson", "poetry", "gemfile"):
        return re.fullmatch(r"\d+\.\d+\.\d+", spec) is not None
    raise ValueError(fmt)


def check_deps(fmt: str, qid: str, slots: dict, text: str) -> str:
    if qid == "pin_exact":
        spec = dep_map(fmt, text.splitlines())[slots["P"]]
        return "yes" if exact(fmt, spec) else "no"
    rem, add, _, _ = sides(text)
    b, a = dep_map(fmt, rem), dep_map(fmt, add)
    # names only in context lines are unchanged; a name in both sides is a version (or comma) change
    if qid == "add_dep":
        return "yes" if set(a) - set(b) else "no"
    if qid == "rm_dep":
        return "yes" if set(b) - set(a) else "no"
    P = slots["P"]
    if P not in b or P not in a:
        return "no"
    major = lambda s: int(re.search(r"\d+", s).group())
    return "yes" if major(a[P]) > major(b[P]) else "no"


def _flat_cfg(fmt: str, text: str) -> dict:
    if fmt == "yaml":
        d = yaml.safe_load(text)
    elif fmt == "json":
        d = json.loads(text)
    elif fmt == "toml":
        d = tomllib.loads(text)
    elif fmt == "ini":
        cp = configparser.ConfigParser()
        cp.read_string(text)
        d = {s: dict(cp[s]) for s in cp.sections()}
    else:  # env / properties: flat keys; keep raw strings
        d = {}
        for ln in text.splitlines():
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                d[k] = v
        return d
    return {f"{s}.{k}": v for s, kv in d.items() for k, v in kv.items()}


def _secs(key: str, v):
    v = str(v).lower()
    if re.fullmatch(r"\d+", v):
        if key.lower().endswith("_ms"):
            return int(v) / 1000
        if key.lower().endswith(("_seconds", "_secs")):
            return int(v)
        return None
    m = re.fullmatch(r"(\d+)(ms|s|m|h)", v)
    return int(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[m.group(2)] if m else None


def check_config(fmt: str, qid: str, slots: dict, text: str) -> str:
    _, _, bef, aft = sides(text)
    b, a = _flat_cfg(fmt, "\n".join(bef)), _flat_cfg(fmt, "\n".join(aft))

    def key_of(slot: str) -> str:
        m = re.fullmatch(r"(\w+) in the \[(\w+)\] section", slot)
        return f"{m.group(2)}.{m.group(1)}" if m else slot

    if qid == "key_changed":
        k = key_of(slots["K"])
        return "yes" if str(b[k]) != str(a[k]) else "no"
    if qid == "flag_on":
        k = key_of(slots["F"])
        return "yes" if str(b[k]).lower() == "false" and str(a[k]).lower() == "true" else "no"
    if qid == "port_changed":
        s = slots["S"]
        k = f"{s}_PORT".upper() if fmt == "env" else f"{s}.port"
        return "yes" if str(b[k]) != str(a[k]) else "no"
    up = False
    for k in b:
        if "timeout" in k.lower():
            x, y = _secs(k, b[k]), _secs(k, a[k])
            up |= x is not None and y is not None and y > x
    return "yes" if up else "no"


LIB_MARKERS = ("site-packages/", "node_modules/", "/go/pkg/mod/", "/bundle/gems/")
JAVA_LIBS = ("org.springframework.", "com.fasterxml.", "org.hibernate.", "org.apache.", "com.zaxxer.")
GO_KINDS = {"nil pointer dereference": "nil pointer dereference", "index out of range": "index out of range",
            "assignment to entry in nil map": "nil map assignment", "integer divide by zero": "integer divide by zero",
            "send on closed channel": "send on closed channel"}


def parse_trace(fmt: str, text: str):
    """-> (error type, frames innermost-first as (path, func, lib))"""
    L = text.splitlines()
    frames = []
    if fmt == "py":
        for i, ln in enumerate(L):
            m = re.match(r'  File "(.+)", line \d+, in (\w+)$', ln)
            if m:
                frames.append((m.group(1), m.group(2), any(x in m.group(1) for x in LIB_MARKERS)))
        last = max(i for i, ln in enumerate(L) if ln.startswith('  File "'))
        etype = L[last + 2].split(":", 1)[0]
        frames.reverse()
    elif fmt == "node":
        i0 = next(i for i, ln in enumerate(L) if i + 1 < len(L) and L[i + 1].startswith("    at ") and not ln.startswith(" "))
        etype = L[i0].split(":", 1)[0]
        for ln in L[i0 + 1:]:
            m = re.match(r"    at (?:(\S+) \()?([^()]+?):(\d+):(\d+)\)?$", ln)
            if not m:
                continue
            if m.group(2).startswith("node:"):
                continue
            frames.append((m.group(2), m.group(1) or "", any(x in m.group(2) for x in LIB_MARKERS)))
    elif fmt == "go":
        msg = next(ln for ln in L if ln.startswith("panic: "))
        etype = next(v for k, v in GO_KINDS.items() if k in msg)
        for i, ln in enumerate(L):
            if ln.startswith("\t/") and i > 0:
                func = re.match(r"(.+)\.(\w+)\(", L[i - 1]).group(2)
                path = ln[1:].split(":")[0]
                frames.append((path, func, "/go/pkg/mod/" in path))
    elif fmt == "java":
        i0 = next(i for i, ln in enumerate(L) if i + 1 < len(L) and L[i + 1].startswith("\tat "))
        etype = L[i0].split(":", 1)[0]
        for ln in L[i0 + 1:]:
            m = re.match(r"\tat ([\w.]+)\.(\w+)\((\w+\.java):\d+\)$", ln)
            if m:
                frames.append((m.group(3), m.group(2), m.group(1).startswith(JAVA_LIBS)))
    elif fmt == "rb":
        first = next(ln for ln in L if re.match(r"^\S+\.rb:\d+:in `", ln))
        m = re.match(r"^(\S+\.rb):\d+:in `(\w+)': .* \(([\w:]+)\)$", first)
        etype = m.group(3)
        frames.append((m.group(1), m.group(2), "/bundle/gems/" in m.group(1)))
        for ln in L:
            m = re.match(r"^\tfrom (\S+\.rb):\d+:in `(\w+)'$", ln)
            if m:
                frames.append((m.group(1), m.group(2), "/bundle/gems/" in m.group(1)))
    return etype, frames


def check_trace(fmt: str, qid: str, slots: dict, text: str) -> str:
    etype, frames = parse_trace(fmt, text)
    if qid == "exc_type":
        return "yes" if etype == slots["E"] else "no"
    if qid == "origin_file":
        p = frames[0][0]
        return "yes" if p == slots["F"] or p.endswith("/" + slots["F"]) else "no"
    if qid == "in_library":
        return "yes" if frames[0][2] else "no"
    return "yes" if any(f[1] == slots["FN"] or f[1].endswith("." + slots["FN"]) for f in frames) else "no"


def check(family: str, fmt: str, qid: str, slots: dict, artifact: str) -> str:
    if family == "sig":
        return check_sig(qid, slots, artifact)
    if family == "api":
        return check_api(qid, slots, artifact)
    if family == "tests":
        return check_tests(fmt, qid, artifact)
    if family == "files":
        return check_files(fmt, qid, artifact)
    if family == "sql":
        return check_sql(fmt, qid, artifact)
    if family == "deps":
        return check_deps(fmt, qid, slots, artifact)
    if family == "config":
        return check_config(fmt, qid, slots, artifact)
    if family == "trace":
        return check_trace(fmt, qid, slots, artifact)
    raise ValueError(family)


# ------------------------------------------------------------------------------------ change-type
# (regex that must appear in added lines, regex that must appear in removed lines or None = added
# pattern must be new, i.e. absent from the removed lines)
SECURITY_FIX = [(r"html\.escape\(", None), (r'%s"', r'f"SELECT'), (r"yaml\.safe_load", r"yaml\.load\("),
                (r"verify=True", r"verify=False"), (r"os\.environ\[", r"sk_live_"), (r"realpath", None),
                (r'\["convert"', r"shell=True"), (r"textContent", r"innerHTML"), (r"\$1'", r"\$\{id\}"), (r"httpOnly: true", None),
                (r"MinVersion", r"InsecureSkipVerify"), (r'exec\.Command\("convert"', r'"sh", "-c"')]
PERF_FIX = [(r"lru_cache", None), (r"\{r\.id for r", r"\[r\.id for r"), (r"_many\(", None), (r"Cache = new Map\(\)", None),
            (r"new Set\(", None), (r"Promise\.all\(", None), (r"make\(\[\]string, 0, len\(", r"\[\]string\{\}"),
            (r"Re = regexp\.MustCompile", None), (r"(?m)^    pattern = re\.compile", r"(?m)^        pattern = re\.compile")]
BUG_FIX = [(r"range\(len\(\w+\)\):", r"- 1\):"), (r"\.\w+ is None:", None), (r"item\.quantity", None), (r"seen=None", r"seen=\[\]"),
           (r"count == 0", None), (r"await load", None), (r"i < \w+\.length", r"i <= \w+\.length"), (r"=== 0", r"length = 0"),
           (r"\tdefer f\.Close\(\)", r"\tdefer f\.Close\(\)"), (r"len\(xs\) == 0", None)]


def _hit(rules, A: str, R: str) -> bool:
    for add_re, rem_re in rules:
        if re.search(add_re, A) and (re.search(rem_re, R) if rem_re else not re.search(add_re, R)):
            return True
    return False


def check_change_type(text: str) -> str:
    """Recompute the change-type label from the diff alone."""
    paths = re.findall(r"(?m)^diff --git a/(\S+) b/", text)
    rem, add, _, _ = sides(text[text.index("diff --git"):])
    kinds = [file_kind(p) for p in paths]
    names = [p.rsplit("/", 1)[-1] for p in paths]
    if all(k == "test" for k in kinds):
        return "test"
    if all(k == "docs" for k in kinds):
        return "docs"
    build_files = {"Dockerfile", "Makefile", "package.json", "package-lock.json", "requirements.txt", "Cargo.toml", "go.mod"}
    if all(k == "ci" or n in build_files for k, n in zip(kinds, names)):
        return "build"
    chore_files = {".gitignore", ".editorconfig", "VERSION", "CODEOWNERS", "LICENSE", ".DS_Store"}
    if all(n in chore_files or n.endswith(".orig") or p.startswith("scratch/") or
           (n == "__init__.py" and all(x.startswith("__version__") for x in rem + add)) for p, n in zip(paths, names)):
        return "chore"
    assert len(paths) == 1, paths
    code_re = re.compile(r"^\s*(#|//|/\*\*|\"\"\")")
    if all(code_re.match(x) for x in rem + add if x.strip()) or \
            (rem and add and all((code_re.match(x) or '"""' in x) for x in rem + add if x.strip())):
        return "docs"
    R, A = "\n".join(rem), "\n".join(add)
    if _hit(SECURITY_FIX, A, R):
        return "security"
    if _hit(PERF_FIX, A, R):
        return "perf"
    if _hit(BUG_FIX, A, R):
        return "bugfix"
    if re.search(r"archive|--\w+\"|_csv\(|List\(", A) and len(add) > len(rem):
        return "feature"
    # refactor: one consistent identifier rename, or a literal replaced by a new named constant
    if is_rename(rem, add) or is_extract_const(rem, add):
        return "refactor"
    return "unknown"


def is_rename(rem, add) -> bool:
    if len(rem) != len(add) or not rem:
        return False
    tr, ta = set(re.findall(r"\b\w+\b", " ".join(rem))), set(re.findall(r"\b\w+\b", " ".join(add)))
    old, new = tr - ta, ta - tr
    if len(old) != 1 or len(new) != 1:
        return False
    o, n = old.pop(), new.pop()
    return [re.sub(rf"\b{o}\b", n, x) for x in rem] == add


def is_extract_const(rem, add) -> bool:
    decl = [re.match(r"^(?:const )?(\w+) = (\d+);?$", x) for x in add]
    decl = [m for m in decl if m]
    if len(decl) != 1:
        return False
    name, lit = decl[0].group(1), decl[0].group(2)
    rest = [x for x in add if x.strip() and not re.match(r"^(?:const )?\w+ = \d+;?$", x)]
    return bool(rem) and [re.sub(rf"\b{lit}\b", name, x) for x in rem if x.strip()] == rest


# ==================================================================================== v1.2 checks
# Independent re-derivations for the v1.2 families (tlog, touch, effect) and the caller-label issue
# items. Like the v1.1 checks above, they read only the rendered text and the question's slots.

AMBIG = "Ambiguous Input"


def _yn(b: bool) -> str:
    return "yes" if b else "no"


# ------------------------------------------------------------------------------------ tlog
PYT_PART = re.compile(r"(\d+) (failed|passed|skipped|xfailed|errors?)")


def _pytest_totals(text: str) -> dict:
    tot = {"failed": 0, "passed": 0, "skipped": 0, "xfailed": 0, "error": 0}
    for ln in text.splitlines():
        core = ln.strip().strip("=").strip()
        m = re.fullmatch(r"(.+) in \d+\.\d+s", core)
        if not m:
            continue
        parts = [p.strip() for p in m.group(1).split(",")]
        if not all(re.fullmatch(r"\d+ (failed|passed|skipped|xfailed|errors?)", p) for p in parts):
            continue
        for k, w in PYT_PART.findall(m.group(1)):
            tot["error" if w.startswith("error") else w] += int(k)
    return tot


def _tlog_counts(fmt: str, text: str) -> tuple[int, int, int, int]:
    """-> (failures, errors, skips, xfails) as the log reports them."""
    if fmt in ("pytest_tbno", "pytest_q", "xdist", "tox", "nox"):
        t = _pytest_totals(text)
        return t["failed"], t["error"], t["skipped"], t["xfailed"]
    if fmt == "unittest":
        last = [ln for ln in text.splitlines() if re.match(r"^(OK|FAILED)\b", ln)][-1]
        g = lambda k: int((re.search(rf"{k}=(\d+)", last) or [0, 0])[1])
        return g("failures"), g("errors"), g("skipped"), 0
    if fmt == "mocha":
        g = lambda w: int((re.search(rf"(?m)^\s+(\d+) {w}\b", text) or [0, 0])[1])
        return g("failing"), 0, g("pending"), 0
    if fmt == "vitest":
        ln = re.search(r"(?m)^\s+Tests\s+(.+) \(\d+\)$", text).group(1)
        g = lambda w: int((re.search(rf"(\d+) {w}", ln) or [0, 0])[1])
        return g("failed"), 0, g("skipped"), 0
    if fmt == "ci_summary":
        m = [x for x in re.finditer(r"(\d+) passed\W+(?:\w+ )?(\d+) failed\W+(?:and )?(\d+) skipped", text)][-1]
        return int(m.group(2)), 0, int(m.group(3)), 0
    if fmt == "rspec_doc":
        m = re.search(r"(\d+) examples?, (\d+) failures?(?:, (\d+) pending)?", text)
        return int(m.group(2)), 0, int(m.group(3) or 0), 0
    if fmt == "surefire":
        m = [x for x in re.finditer(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)$", text, re.MULTILINE)][-1]
        return int(m.group(2)), int(m.group(3)), int(m.group(4)), 0
    if fmt == "gradle":
        ev = re.findall(r"(?m)^\S+ > \S+\(\) (PASSED|FAILED|SKIPPED)$", text)
        return ev.count("FAILED"), 0, ev.count("SKIPPED"), 0
    raise ValueError(fmt)


def check_tlog(fmt: str, qid: str, slots: dict, text: str) -> str:
    if qid == "named_pass":
        t = slots["T"]
        if t not in text:
            return AMBIG
        res = set()
        for ln in text.splitlines():
            if re.search(rf"::{re.escape(t)}(?=\s|$)", ln):
                for w in ("PASSED", "FAILED", "ERROR"):
                    if re.search(rf"\b{w}\b", ln):
                        res.add(w)
        assert res, f"{t} shown without a result"
        return "no" if res & {"FAILED", "ERROR"} else "yes"
    if qid == "env_pass":
        v = slots["V"]
        env = "py" + v.replace(".", "")
        if fmt == "tox":
            ok = re.search(rf"(?m)^\s+{env}: (OK|commands succeeded)\b", text)
            bad = re.search(rf"(?m)^(\s+{env}: FAIL\b|ERROR:\s+{env}: commands failed)", text)
        else:
            ok = re.search(rf"(\* tests-{re.escape(v)}: success|Session tests-{re.escape(v)} was successful)", text)
            bad = re.search(rf"(\* tests-{re.escape(v)}: failed|Session tests-{re.escape(v)} failed)", text)
        if not ok and not bad:
            return AMBIG
        assert not (ok and bad)
        return _yn(bool(ok))
    f, e, s, x = _tlog_counts(fmt, text)
    if qid == "any_fail":
        return _yn(f + e > 0)
    if qid == "all_pass":
        assert not s and not x, "all_pass items must not contain skips"
        return _yn(f + e == 0)
    if qid == "any_error":
        return _yn(e > 0)
    raise ValueError(qid)


# ------------------------------------------------------------------------------------ touch
LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "go.sum", "pipfile.lock",
             "uv.lock", "gemfile.lock", "composer.lock"}


def touch_kind(p: str) -> str:
    low = p.lower()
    parts = low.split("/")
    name, dirs = parts[-1], set(parts[:-1])
    if name in LOCKFILES:
        return "lock"
    if dirs & {"vendor", "third_party", "node_modules", "generated", "__generated__", "dist"} or \
            re.search(r"(_pb2(_grpc)?\.py|\.pb\.go|\.min\.js|\.generated\.ts)$", name) or name.startswith("zz_generated"):
        return "gen"
    if re.match(r"(\.github/(workflows|actions)|\.circleci|\.buildkite)/", low) or name in {
            ".gitlab-ci.yml", "jenkinsfile", "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml", ".drone.yml", ".woodpecker.yml"}:
        return "ci"
    if dirs & {"migrations", "migration"} or "/db/migrate/" in "/" + low or "/alembic/versions/" in "/" + low:
        return "mig"
    if dirs & {"tests", "test", "spec", "__tests__"} or re.search(r"(_test\.(go|rb)|\.test\.[jt]sx?|\.spec\.[jt]s|_spec\.rb)$", name) \
            or re.match(r"test_.*\.py$", name):
        return "test"
    if re.search(r"\.(md|rst|adoc)$", name):
        return "docs"
    if name in {"dockerfile", "makefile", "package.json", "pyproject.toml", "go.mod", "cargo.toml", "tsconfig.json", ".gitignore",
                ".editorconfig", "docker-compose.yml", "codeowners", "setup.cfg", "gemfile", "build.gradle"} or \
            (parts[0] == "config" and re.search(r"\.(ya?ml|json|toml)$", name)):
        return "cfg"
    if re.search(r"\.(py|tsx?|js|go|rs|java|rb|kt)$", name):
        return "src"
    return "other"


def _tree_entries(lines):
    """[(path, (add, del) | None)] from a PR file tree."""
    out, stack = [], []
    for ln in lines:
        m = re.match(r"^((?:│   |    )*)(?:├── |└── )(.+)$", ln)
        if not m:
            continue
        depth = len(m.group(1)) // 4
        name = m.group(2)
        cm = re.search(r" \(\+(\d+) -(\d+)\)$", name)
        if cm:
            name = name[:cm.start()]
        stack = stack[:depth] + [name]
        if not name.endswith("/"):
            out.append(("".join(stack[:-1]) + name, (int(cm.group(1)), int(cm.group(2))) if cm else None))
    return out


def touch_listing(fmt: str, text: str):
    """-> (paths, total changed lines or None when the rendering shows no counts)."""
    if fmt == "diff":
        ps = []
        for a, b in re.findall(r"(?m)^diff --git a/(\S+) b/(\S+)$", text):
            ps += [a] if a == b else [a, b]
        return ps, None
    lines = text.splitlines()
    if fmt == "stat":
        ps = [m.group(1) for m in re.finditer(r"(?m)^ (\S+)\s+\|\s+\d+", text)]
        m = re.search(r"(?m)^ \d+ files? changed, (\d+) insertions?\(\+\), (\d+) deletions?\(-\)$", text)
        return ps, int(m.group(1)) + int(m.group(2))
    if fmt == "nameonly":
        return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("$ ")], None
    if fmt == "namestatus":
        ps = []
        for ln in lines:
            m = re.match(r"^[MAD]\t(\S+)$", ln)
            r = re.match(r"^R\d+\t(\S+)\t(\S+)$", ln)
            if m:
                ps.append(m.group(1))
            elif r:
                ps += [r.group(1), r.group(2)]
        return ps, None
    if fmt == "ghfiles":
        hits = re.findall(r"(?m)^(\S+) \+(\d+) -(\d+)$", text)
        return [p for p, _, _ in hits], sum(int(a) + int(d) for _, a, d in hits)
    if fmt == "tree":
        ent = _tree_entries(lines)
        cnt = [c for _, c in ent]
        return [p for p, _ in ent], (sum(a + d for a, d in cnt) if all(cnt) else None)
    if fmt == "numstat":
        hits = re.findall(r"(?m)^(\d+)\t(\d+)\t(\S+)$", text)
        return [p for _, _, p in hits], sum(int(a) + int(d) for a, d, _ in hits)
    if fmt == "hgstatus":
        return re.findall(r"(?m)^[MAR] (\S+)$", text), None
    raise ValueError(fmt)


def _sniff_listing(text: str) -> str:
    """The rendering of a file listing, read from its shape (ambiguous halves may use another one)."""
    if re.search(r"(?m)^diff --git ", text):
        return "diff"
    if re.search(r"(?m)^ \d+ files? changed, ", text):
        return "stat"
    if re.search(r"(?m)^Showing \d+ changed files? with ", text):
        return "ghfiles"
    if re.search(r"(?m)^(├── |└── )", text):
        return "tree"
    if re.search(r"(?m)^\d+\t\d+\t\S+$", text):
        return "numstat"
    if re.search(r"(?m)^([MAD]|R\d+)\t", text):
        return "namestatus"
    if re.search(r"(?m)^[MAR] \S+$", text):
        return "hgstatus"
    return "nameonly"


def check_touch(fmt: str, qid: str, slots: dict, text: str) -> str:
    rules = None
    if text.startswith("$ cat .github/CODEOWNERS\n"):
        block, text = text.split("\n\n", 1)
        rules = [tuple(ln.split()) for ln in block.splitlines()[1:]]
    paths, total = touch_listing(_sniff_listing(text), text)
    assert paths
    kinds = [touch_kind(p) for p in paths]
    if qid == "big":
        if total is None:
            return AMBIG
        return _yn(total > int(slots["N"]))
    if qid == "owner":
        if rules is None:
            return AMBIG

        def owner(p):
            o = None
            for pat, team in rules:
                if pat == "*" or (pat.startswith("*.") and p.endswith(pat[1:])) or (pat.endswith("/") and ("/" + p).startswith(pat)):
                    o = team
            return o
        return _yn(any(owner(p) == slots["TEAM"] for p in paths))
    if qid == "only_docs":
        return _yn(all(k == "docs" for k in kinds))
    if qid == "only_gen":
        return _yn(all(k == "gen" for k in kinds))
    if qid == "any_prod":
        assert "mig" not in kinds and "gen" not in kinds
        return _yn("src" in kinds)
    return _yn({"ci": "ci", "mig": "mig", "lock": "lock", "any_tests": "test"}[qid] in kinds)


# ------------------------------------------------------------------------------------ effect
def _added(text: str) -> str:
    return "\n".join(ln[1:] for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def check_effect(fmt: str, qid: str, slots: dict, text: str) -> str:
    if qid == "report":
        mig = text.split("\n$ cat reports/")[0]
        body = _added(mig).split("def downgrade")[0]
        m = re.search(r"ALTER TABLE `?(\w+)`? (?:RENAME COLUMN `?(\w+)`? TO|DROP COLUMN `?(\w+)`?)", body) or \
            re.search(r'op\.(?:alter_column|drop_column)\("(\w+)", "(\w+)"()', body) or \
            re.search(r"(?:rename_column|remove_column) :(\w+), :(\w+)()", body)
        table, col = m.group(1), m.group(2) or m.group(3)
        if "\n$ cat reports/" not in text:
            return AMBIG
        rep = text.split("\n$ cat reports/", 1)[1]
        sql = "\n".join(ln for ln in rep.splitlines()[1:] if not ln.strip().startswith("--"))
        src = re.search(r"\bFROM (\w+)", sql).group(1)
        return _yn(src == table and re.search(rf"\b{col}\b", sql) is not None)
    if qid in ("callers", "envvar"):
        if "\n$ git grep " not in text:
            return AMBIG
        hits = text.split("\n$ git grep ", 1)[1].splitlines()[1:]
        name = slots["F"] if qid == "callers" else slots["V"]
        found = False
        for h in hits:
            m = re.match(r"^(\S+?):(\d+):(.*)$", h)
            if not m:
                continue
            path, code = m.group(1), m.group(3).strip()
            if not re.search(r"\.(py|ts|js|go|java)$", path) or code.startswith(("#", "//")):
                continue
            pat = rf"\b{re.escape(name)}\(" if qid == "callers" else rf"\b{re.escape(name)}\b"
            found |= re.search(pat, code) is not None
        return _yn(found)
    if qid == "flag":
        blocks = re.split(r"(?m)^\$ cat ", text)
        prod = [b for b in blocks if b and re.search(r"(^|[/.\-])(prod|production)([.\-]|$)", b.splitlines()[0])]
        if not prod:
            return AMBIG
        assert len(prod) == 1
        f = slots["F"]
        m = re.search(rf'(?m)^\s*"?{re.escape(f)}"?\s*[:=]\s*(\w+),?\s*$', prod[0])
        return _yn(m.group(1) in ("true", "1"))
    if qid == "peak":
        sql = text.split("\n\n")[0]
        blocking = []
        for ln in sql.splitlines():
            m = re.match(r"CREATE INDEX (?!CONCURRENTLY)\w+ ON (\w+)", ln) or re.match(r"ALTER TABLE (\w+) ALTER COLUMN \w+ TYPE ", ln) or \
                re.match(r"ALTER TABLE (\w+) ADD CONSTRAINT \w+ FOREIGN KEY .*\)\s*;$", ln) or re.match(r"VACUUM FULL (\w+)", ln)
            if m and "NOT VALID" not in ln:
                blocking.append(m.group(1))
        if not blocking:
            return "yes"
        big = {}
        for t, n, unit in re.findall(r"(?m)^ public \| (\w+)\s+\| table \| \w+\s+\|\s+(\d+) (GB|MB|kB)", text):
            big[t] = unit == "GB" and int(n) >= 5
            assert unit == "GB" or (unit == "MB" and int(n) <= 50) or unit == "kB"
        for t, n in re.findall(r"(?m)^ (\w+)\s+\|\s+(\d+)$", text):
            big[t] = int(n) >= 2_000_000
        for t, n in re.findall(r"(?m)^- (\w+): ([\d,]+) rows$", text):
            big[t] = int(n.replace(",", "")) >= 2_000_000
        if any(big.get(t) for t in blocking):
            return "no"
        if any(t not in big for t in blocking):
            return AMBIG
        return "yes"
    raise ValueError(qid)


def check12(family: str, fmt: str, qid: str, slots: dict, artifact: str) -> str:
    if family == "tlog":
        return check_tlog(fmt, qid, slots, artifact)
    if family == "touch":
        return check_touch(fmt, qid, slots, artifact)
    if family == "effect":
        return check_effect(fmt, qid, slots, artifact)
    raise ValueError(family)


# ------------------------------------------------------------------------------------ issue labels
ISSUE_CUES = [  # checked in this order; the first intent with a cue wins
    ("docs", r"\b(docs?|documentation|guide|readme|tutorial|typo|reference page)\b"),
    ("bug", (r"(does nothing|do nothing|crash|error|regression|broken|blank page|returns 500|steps to reproduce|repro:|"
             r"expected:|what happened|stopped responding|freeze|fails in|can't |since upgrading|supposed to)")),
    ("feature", (r"(could we add|it would be nice|please add|please support|support for|^feature:|^title: feature:|^## feature:|"
                 r"bulk option|proposal|wish:|request:|i'd love|suggestion|would you consider|would use this)")),
    ("question", (r"(how do i|is it possible|recommended way|question about|can i |where in the|where do i|which setting|"
                  r"best practice|any tips|is there an example)")),
]
LABEL_WORDS = {"bug": r"bug|defect|broken|problem|regression", "feature": r"feature|enhancement|idea|capability",
               "question": r"question|support|help", "docs": r"doc"}


def issue_intent(text: str) -> str | None:
    low = text.lower()
    for intent, pat in ISSUE_CUES:
        if re.search(pat, low, re.MULTILINE):
            return intent
    return None


def check_issue(text: str, options: list[str]) -> str:
    intent = issue_intent(text)
    if intent is None:
        return AMBIG
    hits = [o for o in options if re.search(LABEL_WORDS[intent], o.lower())]
    assert len(hits) == 1, (intent, options)
    return hits[0]
