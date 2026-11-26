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
