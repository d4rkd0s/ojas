# SPDX-License-Identifier: CC0-1.0
"""Family `trace`: stack traces with surrounding log lines (Python, Node.js, Go; probe: Java, Ruby).

The generator builds a call stack (outermost to innermost frame, each marked application or
third-party library), an error type and message, renders the runtime's real format, and computes:
- exc_type: yes iff the trace's final error is of the named type (a type named only in an earlier,
  handled log line is a hard negative);
- origin_file: yes iff the innermost frame is in the named file (items always raise in app code;
  a file that is only an outer frame is a hard negative);
- in_library: yes iff the innermost frame is in a third-party package (site-packages, node_modules,
  Go module cache, Maven/Ruby gems); standard library and runtime frames are never innermost;
- passes_func: yes iff some frame's function has the named name (near-miss names and names that only
  appear in log lines are hard negatives).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .base import Family, Names, case

EXC = {
    "py": {"KeyError": "'{w}'", "ValueError": "invalid literal for int() with base 10: '{w}'",
           "TypeError": "unsupported operand type(s) for +: 'int' and 'NoneType'",
           "AttributeError": "'NoneType' object has no attribute '{w}'", "IndexError": "list index out of range",
           "ZeroDivisionError": "division by zero", "FileNotFoundError": "[Errno 2] No such file or directory: '/data/{w}.csv'",
           "TimeoutError": "timed out", "PermissionError": "[Errno 13] Permission denied: '/var/run/{w}.sock'",
           "RuntimeError": "{w} is not initialised", "ConnectionRefusedError": "[Errno 111] Connection refused"},
    "node": {"TypeError": "Cannot read properties of undefined (reading '{w}')", "RangeError": "Invalid array length",
             "ReferenceError": "{w} is not defined", "SyntaxError": "Unexpected token < in JSON at position 0",
             "Error": "connect ECONNREFUSED 127.0.0.1:5432", "ValidationError": "\"{w}\" is required"},
    "go": {"nil pointer dereference": "runtime error: invalid memory address or nil pointer dereference",
           "index out of range": "runtime error: index out of range [{n}] with length {n2}",
           "nil map assignment": "assignment to entry in nil map", "integer divide by zero": "runtime error: integer divide by zero",
           "send on closed channel": "send on closed channel"},
    "java": {"java.lang.NullPointerException": "Cannot invoke \"{W}.getId()\" because \"{w}\" is null",
             "java.lang.IllegalArgumentException": "{w} must not be empty",
             "java.lang.IllegalStateException": "{w} already closed", "java.lang.NumberFormatException": "For input string: \"{w}\"",
             "java.sql.SQLException": "Connection is not available, request timed out after 30000ms",
             "java.lang.ArrayIndexOutOfBoundsException": "Index {n} out of bounds for length {n2}"},
    "rb": {"NoMethodError": "undefined method `{w}' for nil:NilClass", "ArgumentError": "wrong number of arguments (given 2, expected 1)",
           "KeyError": "key not found: :{w}", "ZeroDivisionError": "divided by 0", "NameError": "uninitialized constant {W}",
           "ActiveRecord::RecordNotFound": "Couldn't find {W} with 'id'=42"},
}
LIBS = {
    "py": ["requests", "sqlalchemy", "django", "flask", "celery", "urllib3", "redis", "botocore", "pydantic", "jinja2"],
    "node": ["express", "axios", "pg", "mongoose", "ioredis", "knex", "sequelize", "body-parser"],
    "go": ["github.com/go-chi/chi/v5@v5.0.10", "github.com/jackc/pgx/v5@v5.5.1", "github.com/redis/go-redis/v9@v9.3.0",
           "google.golang.org/grpc@v1.60.1", "github.com/gin-gonic/gin@v1.9.1"],
    "java": ["org.springframework.web.servlet", "com.fasterxml.jackson.databind", "org.hibernate.engine", "org.apache.commons.lang3",
             "com.zaxxer.hikari.pool"],
    "rb": ["actionpack-7.1.2", "activerecord-7.1.2", "rack-3.0.8", "sidekiq-7.2.0", "puma-6.4.0"],
}
STYLE = {"py": "snake", "node": "camel", "go": "pascal", "java": "camel", "rb": "snake"}


@dataclass
class Frame:
    path: str        # as printed
    rel: str         # app-relative path used in questions ("" for library frames)
    line: int
    func: str
    lib: bool
    lib_name: str = ""


def _app_frame(rng, n: Names, lang: str, root: str, proj: str, org: str) -> Frame:
    noun, fn = n.noun(), n.ident(STYLE[lang])
    line = rng.randint(12, 480)
    if lang == "py":
        rel = f"{proj}/{rng.choice(['api', 'services', 'tasks', 'models', 'core'])}/{noun}.py"
        return Frame(f"{root}/{rel}", rel, line, fn, False)
    if lang == "node":
        rel = f"src/{rng.choice(['routes', 'services', 'lib', 'handlers'])}/{noun}.{rng.choice(['js', 'ts'])}"
        return Frame(f"{root}/{rel}", rel, line, fn, False)
    if lang == "go":
        pkg = n.noun()
        rel = f"internal/{pkg}/{noun}.go"
        typ = case([n.noun()], "pascal")
        return Frame(f"{root}/{rel}", rel, line, fn, False, lib_name=f"github.com/{org}/{proj}/internal/{pkg}.(*{typ})")
    if lang == "java":
        cls = case([noun, rng.choice(["service", "controller", "repository", "mapper"])], "pascal")
        pkg = f"com.{org}.{proj}.{rng.choice(['web', 'service', 'domain', 'data'])}"
        return Frame(f"{cls}.java", f"{cls}.java", line, fn, False, lib_name=f"{pkg}.{cls}")
    if lang == "rb":
        rel = f"app/{rng.choice(['services', 'controllers', 'models', 'jobs'])}/{noun}_{rng.choice(['service', 'controller', 'job', 'record'])}.rb"
        return Frame(rel, rel, line, fn, False)
    raise ValueError(lang)


def _lib_frame(rng, n: Names, lang: str) -> Frame:
    lib = rng.choice(LIBS[lang])
    line = rng.randint(20, 2400)
    w = rng.choice(["request", "execute", "dispatch", "handle", "send", "query", "connect", "render", "call", "invoke"])
    if lang == "py":
        mod = rng.choice(["sessions", "base", "engine", "core", "app", "connection", "client", "pool", "main"])
        return Frame(f"/usr/local/lib/python3.11/site-packages/{lib}/{mod}.py", "", line, w + rng.choice(["", "_one", "_request", "_all"]), True, lib)
    if lang == "node":
        return Frame(f"/app/node_modules/{lib}/lib/{rng.choice(['router', 'client', 'index', 'query', 'connection'])}.js", "", line,
                     rng.choice(["Layer.handle", "Client.query", "Query.run", "Pool.connect", "Router.dispatch", "next"]), True, lib)
    if lang == "go":
        name, ver = lib.split("@")
        return Frame(f"/go/pkg/mod/{lib}/{rng.choice(['mux', 'conn', 'client', 'server', 'tree'])}.go", "", line,
                     case([w], "pascal") + rng.choice(["", "Context", "Ex"]), True, f"{name}.(*{rng.choice(['Mux', 'Conn', 'Client', 'Server', 'Engine'])})")
    if lang == "java":
        cls = rng.choice(["DispatcherServlet", "ObjectMapper", "SessionImpl", "HikariPool", "StringUtils", "FrameworkServlet"])
        return Frame(f"{cls}.java", "", line, w + rng.choice(["", "Internal", "Value"]), True, f"{lib}.{cls}")
    if lang == "rb":
        sub = rng.choice(["action_controller/metal", "active_record", "rack", "sidekiq", "puma"])
        return Frame(f"/usr/local/bundle/gems/{lib}/lib/{sub}/{rng.choice(['base', 'callbacks', 'processor', 'request'])}.rb", "", line,
                     w + rng.choice(["", "_action", "_with_retry"]), True, lib)
    raise ValueError(lang)


def render(lang: str, frames: list[Frame], etype: str, msg: str, rng: random.Random, n: Names, pre: list[str], post: list[str]) -> str:
    out = list(pre)
    if lang == "py":
        out.append("Traceback (most recent call last):")
        for i, f in enumerate(frames):
            nxt = frames[i + 1].func.split(".")[-1] if i + 1 < len(frames) else None
            w = n.noun()
            raise_line = {"KeyError": f"value = payload[{w!r}]", "ValueError": f"return int({w})",
                          "TypeError": f"total = {w}.amount + extra", "AttributeError": f"return {w}.{n.noun()}.strip()",
                          "IndexError": f"result = rows[{rng.randint(1, 9)}]", "ZeroDivisionError": f"return total / {w}_count",
                          "FileNotFoundError": "with open(path) as fh:", "TimeoutError": "data = sock.recv(4096)",
                          "PermissionError": "conn.connect(SOCKET_PATH)", "RuntimeError": "raise RuntimeError(f\"{name} is not initialised\")",
                          "ConnectionRefusedError": "conn = socket.create_connection((HOST, PORT))"}.get(etype, f"return {w}()")
            code = f"return {nxt}({n.noun()})" if nxt else raise_line
            out += [f'  File "{f.path}", line {f.line}, in {f.func}', f"    {code}"]
        out.append(f"{etype}: {msg}")
    elif lang == "node":
        out.append(f"{etype}: {msg}")
        for f in reversed(frames):
            col = rng.randint(3, 40)
            out.append(f"    at {f.func} ({f.path}:{f.line}:{col})")
        if rng.random() < 0.5:
            out.append("    at process.processTicksAndRejections (node:internal/process/task_queues:95:5)")
    elif lang == "go":
        out += [f"panic: {msg}"]
        if "nil pointer" in msg:
            out.append(f"[signal SIGSEGV: segmentation violation code=0x1 addr=0x{rng.randint(0, 64):x} pc=0x{rng.randint(10**6, 10**7):x}]")
        out += ["", f"goroutine {rng.randint(1, 400)} [running]:"]
        for f in reversed(frames):
            out.append(f"{f.lib_name}.{f.func}(0xc000{rng.randint(10**5, 10**6 - 1)}, {{0x0, 0x0}})")
            out.append(f"\t{f.path}:{f.line} +0x{rng.randint(16, 900):x}")
        out.append("exit status 2")
    elif lang == "java":
        out.append(f"{etype}: {msg}")
        for f in reversed(frames):
            out.append(f"\tat {f.lib_name}.{f.func}({f.path}:{f.line})")
        out.append(f"\t... {rng.randint(20, 90)} common frames omitted")
    elif lang == "rb":
        inner = frames[-1]
        out.append(f"{inner.path}:{inner.line}:in `{inner.func}': {msg} ({etype})")
        for f in reversed(frames[:-1]):
            out.append(f"\tfrom {f.path}:{f.line}:in `{f.func}'")
    return "\n".join(out + post)


def _log_lines(rng, n: Names, lang: str, k: int, mention: str | None) -> list[str]:
    ts = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    lines = []
    for i in range(k):
        t = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        msg = rng.choice([f"GET /api/{n.noun()}s/{rng.randint(1, 9999)} 200 {rng.randint(2, 300)}ms",
                          f"worker {rng.randint(1, 8)} picked job {n.noun()}-{rng.randint(100, 999)}",
                          f"cache miss for {n.noun()}:{rng.randint(1, 999)}", f"connected to {n.noun()}.internal:{rng.randint(1000, 9999)}"])
        lvl = "INFO"
        if mention and i == k - 1:
            lvl, msg = "WARNING", mention
        if lang == "py":
            lines.append(f"{ts} {t},{rng.randint(100, 999)} {lvl} [{n.noun()}] {msg}")
        elif lang == "java":
            lines.append(f"{ts} {t}.{rng.randint(100, 999)} {lvl if lvl != 'WARNING' else 'WARN'} {rng.randint(1000, 9999)} --- [nio-8080-exec-{rng.randint(1, 9)}] c.{n.noun()}.{case([n.noun()], 'pascal')} : {msg}")
        else:
            lines.append(f"{ts}T{t}Z {lvl.lower() if lang == 'node' else lvl} {msg}")
    return lines


def make_trace(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    lang = fmt
    proj, org = names.project(), names.org()
    root = rng.choice(["/srv/app", "/app", f"/opt/{proj}", f"/home/deploy/{proj}"]) if lang in ("py", "node", "go") else ""
    if lang == "go":
        root = rng.choice(["/app", f"/build/{proj}", f"/src/{proj}"])
    nfr = rng.randint(2, 3 + int(size * 8))
    frames: list[Frame] = []
    for i in range(nfr):
        frames.append(_lib_frame(rng, names, lang) if rng.random() < 0.35 else _app_frame(rng, names, lang, root, proj, org))
    frames[0] = _app_frame(rng, names, lang, root, proj, org)  # outermost is the app's entry point
    if qid in ("origin_file", "exc_type", "passes_func") or (qid == "in_library" and want == "no"):
        frames[-1] = _app_frame(rng, names, lang, root, proj, org)
        if qid == "in_library" and not any(f.lib for f in frames):
            frames.insert(rng.randrange(1, len(frames)), _lib_frame(rng, names, lang))
    if qid == "in_library" and want == "yes":
        frames.append(_lib_frame(rng, names, lang))
    if lang == "node":
        for f in frames:
            f.path = f.path.replace("/app/node_modules", f"{root}/node_modules")
    # distinct function names
    seen = set()
    for f in frames:
        while f.func in seen:
            f.func = names.ident(STYLE[lang]) if not f.lib else f.func + "Inner"
        seen.add(f.func)
    types = list(EXC[lang])
    etype = rng.choice(types)
    w = names.noun()
    msg = EXC[lang][etype].format(w=w, W=case([w], "pascal"), n=rng.randint(3, 9), n2=rng.randint(0, 3))
    slots = {}
    mention = None
    if qid == "exc_type":
        asked = etype if want == "yes" else rng.choice([t for t in types if t != etype])
        slots["E"] = asked
        if want == "no" and rng.random() < 0.4 and lang != "go":
            mention = f"retrying after {asked} (attempt 1/3)"
        ans = asked == etype
    elif qid == "origin_file":
        app = [f for f in frames[:-1] if not f.lib and f.rel != frames[-1].rel]
        if want == "yes":
            slots["F"] = frames[-1].rel
        elif app and rng.random() < 0.7:
            slots["F"] = rng.choice(app).rel
        else:
            other = _app_frame(rng, names, lang, root, proj, org).rel
            if any(f.rel == other for f in frames):
                return None
            slots["F"] = other
        ans = frames[-1].rel == slots["F"]
    elif qid == "in_library":
        ans = frames[-1].lib
    else:
        fnames = [f.func for f in frames]
        if want == "yes":
            slots["FN"] = rng.choice([f.func for f in frames if not f.lib] or fnames)
        else:
            cand = names.ident(STYLE[lang])
            base = rng.choice([f for f in frames if not f.lib]).func
            parts = base.split("_") if "_" in base else None
            if rng.random() < 0.4 and parts and len(parts) >= 2:
                cand = "_".join(parts[::-1])  # near miss: same words, other order
            elif rng.random() < 0.4:
                cand = base + ("s" if not base.endswith("s") else "_all")
            if cand in fnames:
                return None
            slots["FN"] = cand
            if rng.random() < 0.3:
                mention = f"scheduled {cand} for {names.noun()}"
        ans = slots["FN"] in fnames
    pre = _log_lines(rng, names, lang, rng.randint(0, 1 + int(size * 4)) + (1 if mention else 0), mention)
    post = _log_lines(rng, names, lang, rng.randint(0, 1), None) if rng.random() < 0.3 else []
    art = render(lang, frames, etype, msg, rng, names, pre, post)
    return slots, art, "yes" if ans else "no"


TRACE = Family(
    name="trace",
    formats=["py", "node", "go"],
    probe_formats=["java", "rb"],
    questions={
        "exc_type": {
            "train": ["Is the error in this stack trace a {E}?", "Does this traceback end in a {E}?",
                      "Is {E} the error reported by this stack trace?", "Is this crash a {E}?"],
            "probe": ["Judging by the stack trace, is the failure a {E}?", "Is the reported exception type {E}?"],
        },
        "origin_file": {
            "train": ["Was the exception raised in {F}?", "Did the error originate in {F}?",
                      "Is {F} the file where the error was thrown?", "Is the innermost frame of this trace in {F}?"],
            "probe": ["Does the deepest frame of this trace point at {F}?", "Was {F} the file executing when the error was thrown?"],
        },
        "in_library": {
            "train": ["Did the error originate in a third-party library rather than in the application's own code?",
                      "Is the innermost frame of this trace inside a third-party package?",
                      "Was the exception thrown from library code rather than app code?"],
            "probe": ["Does the failing frame belong to a dependency instead of the project's own source?",
                      "Is the code that threw the error part of an external package?"],
        },
        "passes_func": {
            "train": ["Does the stack trace pass through {FN}?", "Is {FN} one of the frames in this trace?",
                      "Was {FN} on the call stack when the error happened?"],
            "probe": ["Does {FN} appear as a frame anywhere in this stack?", "Was the function {FN} executing somewhere in this call chain?"],
        },
    },
    make=make_trace,
)
