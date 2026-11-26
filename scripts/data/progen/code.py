# SPDX-License-Identifier: CC0-1.0
"""A tiny structured model of source files (functions with params, return type, body) rendered as
Python, JavaScript, TypeScript, Go (train side) and Ruby, Java (probe only).

Labels in the signature and public-API families are computed by comparing these structures before
and after an edit, never by reading the rendered text.
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field
from string import Template

from .base import Names, case

STYLE = {"py": "snake", "rb": "snake", "js": "camel", "ts": "camel", "go": "camel", "java": "camel"}
EXT = {"py": ".py", "js": ".js", "ts": ".ts", "go": ".go", "rb": ".rb", "java": ".java"}
LANG_NAME = {"py": "Python", "js": "JavaScript", "ts": "TypeScript", "go": "Go", "rb": "Ruby", "java": "Java"}

PTYPES = {
    "py": ["str", "int", "bool", "float", "dict", "list[str]", "Optional[str]", "bytes"],
    "ts": ["string", "number", "boolean", "string[]", "Record<string, unknown>", "Date"],
    "go": ["string", "int", "bool", "float64", "[]string", "time.Duration", "map[string]string", "int64"],
    "java": ["String", "int", "boolean", "long", "List<String>", "Map<String, Object>", "double"],
}
DEFAULTS = {
    "py": ["None", "0", "10", "True", "False", "'json'", "30", "100", "()"],
    "js": ["null", "0", "10", "true", "false", "'json'", "30", "100", "{}"],
    "ts": ["null", "0", "10", "true", "false", "'json'", "30", "100"],
    "rb": ["nil", "0", "10", "true", "false", "'json'", "30", "100", "{}"],
}
HAS_DEFAULTS = {"py", "js", "ts", "rb"}
HAS_TYPES = {"ts", "go", "java"}  # py types are optional (annotated modules)

PARAM_WORDS = {
    "A": ("id user_id limit offset timeout retries verbose force dry_run page size payload options key value "
          "path fmt strict callback items query since until flags mode encoding scale depth batch_size "
          "tenant_id order_id locale region token cursor max_age").split(),
    "B": ("lat lon depth_m sample_rate batch_no crop_kind voyage_id tide_level hull_no grain_weight "
          "cask_id brew_temp hive_count bloom_day wind_speed ore_grade").split(),
}

# Statement templates per language. "\t" = one nested indent level. Slots: {a} {b} {v} {w} {f} {n} {s}.
STMTS = {
    "py": ["${v} = ${f}(${a})", "if ${v} is None:\n\treturn None", "${w} = [x for x in ${v} if x]",
           "log.debug(\"${s} %s\", ${a})", "${v} = ${v} or ${n}", "if len(${w}) > ${n}:\n\t${w} = ${w}[:${n}]",
           "${w} = ${f}(${b}, limit=${n})", "for x in ${w}:\n\t${v}.append(x)", "${v} = sorted(${w}, key=str)",
           "if not ${b}:\n\traise ValueError(\"${s} is required\")", "${w} = {k: v for k, v in ${v}.items()}"],
    "js": ["const ${v} = ${f}(${a});", "if (!${v}) {\n\treturn null;\n}", "const ${w} = ${v}.filter(Boolean);",
           "log.debug('${s}', ${a});", "if (${w}.length > ${n}) {\n\t${w}.length = ${n};\n}",
           "const ${w} = await ${f}(${b}, { limit: ${n} });", "for (const x of ${w}) {\n\t${v}.push(x);\n}",
           "if (${b} == null) {\n\tthrow new Error('${s} is required');\n}", "const ${v} = { ...${w} };"],
    "go": ["${v}, err := ${f}(${a})", "if err != nil {\n\treturn ${zero}fmt.Errorf(\"${s}: %w\", err)\n}",
           "${w} := make([]string, 0, ${n})", "log.Printf(\"${s} %v\", ${a})",
           "if len(${w}) > ${n} {\n\t${w} = ${w}[:${n}]\n}", "for _, x := range ${w} {\n\t${v} = append(${v}, x)\n}",
           "${w} = append(${w}, ${b}...)", "if ${b} == nil {\n\treturn ${zero}errors.New(\"${s} is required\")\n}"],
    "rb": ["${v} = ${f}(${a})", "return nil if ${v}.nil?", "${w} = ${v}.compact", "logger.debug(\"${s} #{${a}}\")",
           "${w} = ${w}.first(${n}) if ${w}.size > ${n}", "${w}.each do |x|\n\t${v} << x\nend",
           "raise ArgumentError, '${s} is required' if ${b}.nil?", "${v} = ${w}.sort_by(&:to_s)"],
    "java": ["var ${v} = ${f}(${a});", "if (${v} == null) {\n\treturn ${zero_j};\n}", "var ${w} = new ArrayList<String>();",
             "log.debug(\"${s} {}\", ${a});", "if (${w}.size() > ${n}) {\n\t${w} = ${w}.subList(0, ${n});\n}",
             "for (var x : ${w}) {\n\t${v}.add(x);\n}",
             "if (${b} == null) {\n\tthrow new IllegalArgumentException(\"${s} is required\");\n}"],
}
STMTS["ts"] = STMTS["js"]
INDENT = {"py": "    ", "js": "  ", "ts": "  ", "go": "\t", "rb": "  ", "java": "    "}
RETS = {
    "py": ["dict", "list", "None", "bool", "int", "str", "{T}", "Optional[{T}]", "list[{T}]"],
    "ts": ["Promise<{T}>", "boolean", "number", "string", "void", "{T}[]", "Promise<void>", "{T} | null"],
    "go": ["error", "(*{T}, error)", "([]{T}, error)", "bool", "int", "string", "(int, error)"],
    "java": ["{T}", "List<{T}>", "void", "boolean", "int", "Optional<{T}>", "long"],
}


@dataclass
class Param:
    name: str
    type: str | None = None
    default: str | None = None


@dataclass
class Func:
    name: str
    params: list[Param]
    ret: str | None
    body: list[str]
    public: bool
    doc: str | None = None
    comments: dict[int, str] = field(default_factory=dict)  # body index -> comment line before it

    def sig(self) -> tuple:
        return (self.name, tuple((p.name, p.type, p.default) for p in self.params), self.ret)

    def param_sig(self) -> tuple:
        """Parameter names, order, count and types (defaults excluded)."""
        return tuple((p.name, p.type) for p in self.params)


class Gen:
    """Generates functions and modules for one language with one name pool."""

    def __init__(self, lang: str, names: Names, rng: random.Random, annotate: bool | None = None):
        self.lang, self.names, self.rng = lang, names, rng
        self.annotate = (rng.random() < 0.6) if annotate is None and lang == "py" else bool(annotate)
        self.used: set[str] = set()
        self.type_name = names.noun_ident("pascal")

    # names --------------------------------------------------------------------------------
    def fname(self, public: bool = True, k: int | None = None) -> str:
        for _ in range(100):
            n = self.names.ident(STYLE[self.lang], k)
            if self.lang == "go":
                n = n[0].upper() + n[1:] if public else n[0].lower() + n[1:]
            elif self.lang == "py" and not public:
                n = "_" + n
            if n not in self.used:
                self.used.add(n)
                return n
        raise RuntimeError("name pool exhausted")

    def pname(self, avoid: set[str]) -> str:
        for _ in range(100):
            if self.rng.random() < 0.6:
                w = self.rng.choice(PARAM_WORDS[self.names.pool]).split("_")
            else:
                w = [self.names.noun()] + ([self.rng.choice(["id", "name", "count", "list", "opts", "at"])]
                                           if self.rng.random() < 0.6 else [])
            n = case(w, STYLE[self.lang])
            if n not in avoid and n not in ("x", "err", "log"):
                return n
        raise RuntimeError("param pool exhausted")

    def ptype(self) -> str | None:
        if self.lang in HAS_TYPES or (self.lang == "py" and self.annotate):
            return self.rng.choice(PTYPES[self.lang])
        return None

    def ret(self) -> str | None:
        if self.lang in RETS and (self.lang != "py" or self.annotate):
            return self.rng.choice(RETS[self.lang]).replace("{T}", self.type_name)
        return None

    def default(self) -> str | None:
        return self.rng.choice(DEFAULTS[self.lang]) if self.lang in HAS_DEFAULTS else None

    # functions ----------------------------------------------------------------------------
    def params(self, n: int) -> list[Param]:
        ps: list[Param] = []
        if self.lang == "go" and self.rng.random() < 0.5:
            ps.append(Param("ctx", "context.Context"))
        while len(ps) < n:
            name = self.pname({p.name for p in ps})
            d = None
            if self.lang in HAS_DEFAULTS and ps and self.rng.random() < 0.35 and len(ps) == n - 1:
                d = self.default()
            ps.append(Param(name, self.ptype(), d))
        return ps

    def stmt(self, f: Func, avoid_line: str | None = None) -> str:
        go_err = self.lang == "go" and f.ret is not None and (f.ret == "error" or f.ret.startswith("("))
        for _ in range(50):
            t = self.rng.choice(STMTS[self.lang])
            if self.lang == "go" and "${zero}" in t and not go_err:
                continue
            a = f.params[-1].name if f.params else "self" if self.lang == "py" else "this"
            b = f.params[0].name if f.params else a
            if f.params and f.params[0].name == "ctx" and len(f.params) > 1:
                b = f.params[1].name
            zero = ""
            if self.lang == "go" and f.ret and f.ret.startswith("("):
                zero = "nil, " if "*" in f.ret or "[]" in f.ret else "0, "
            zero_j = "" if f.ret == "void" else " null"
            s = Template(t).safe_substitute(
                a=a, b=b, v=self.local_v, w=self.local_w, f=self.helper, n=self.rng.choice(
                    [2, 3, 5, 8, 10, 16, 20, 25, 50, 64, 100, 128, 500]), s=" ".join(self.names.words(2)),
                zero=zero, zero_j="${zero_j}")
            s = s.replace("return ${zero_j};", f"return{zero_j};")
            if s != avoid_line:
                return s
        return s

    def ret_stmt(self, f: Func) -> str | None:
        r = f.ret
        L = self.lang
        if L == "py":
            return f"return {self.local_v}"
        if L in ("js", "ts"):
            return None if r in ("void", "Promise<void>") else f"return {self.local_v};"
        if L == "go":
            if r is None:
                return None
            if r == "error":
                return "return nil"
            if r.startswith("("):
                return f"return {self.local_v}, nil"
            return f"return {self.local_v}"
        if L == "java":
            return None if r == "void" else f"return {self.local_v};"
        if L == "rb":
            return self.local_v
        return None

    def func(self, public: bool = True, nparams: int | None = None) -> Func:
        self.local_v = case([self.names.noun()], STYLE[self.lang])
        self.local_w = case([self.names.adj(), self.names.noun()], STYLE[self.lang])
        self.helper = self.fname(public=self.rng.random() < 0.5)
        n = nparams if nparams is not None else self.rng.choice([1, 2, 2, 3, 3, 4])
        ps = self.params(n)
        f = Func(self.fname(public), ps, self.ret(), [], public)
        if self.lang == "go" and f.ret is None and self.rng.random() < 0.7:
            f.ret = "error"
        for _ in range(self.rng.choice([1, 2, 2, 3, 4])):
            f.body.append(self.stmt(f))
        r = self.ret_stmt(f)
        if r:
            f.body.append(r)
        if self.rng.random() < 0.45:
            f.doc = self.doc_text(f)
        return f

    def doc_text(self, f: Func) -> str:
        w = self.names.words(3)
        return self.rng.choice([
            f"{w[0].title()} the {w[1]} {w[2]} for the caller.",
            f"Return the {w[2]} after the {w[0]} step.",
            f"{w[0].title()}s {w[2]} records; see {self.helper}.",
            f"Helper used by the {w[1]} {w[2]} flow.",
        ])

    def comment_text(self) -> str:
        w = self.names.words(3)
        return self.rng.choice([f"keep {w[1]} {w[2]} in sync", f"TODO: {w[0]} {w[2]} lazily",
                                f"{w[2]} may be empty here", f"see {w[0]}_{w[2]} for details",
                                f"NOTE: order matters for {w[2]}"])

    # rendering ----------------------------------------------------------------------------
    def sig_line(self, f: Func) -> str:
        L = self.lang
        def pstr(p: Param) -> str:
            if L == "py":
                s = p.name + (f": {p.type}" if p.type else "")
                if p.default is not None:
                    s += f" = {p.default}" if p.type else f"={p.default}"
                return s
            if L in ("js", "rb"):
                return p.name + (f" = {p.default}" if p.default is not None else "")
            if L == "ts":
                return p.name + (f": {p.type}" if p.type else "") + (f" = {p.default}" if p.default is not None else "")
            if L == "go":
                return f"{p.name} {p.type}"
            if L == "java":
                return f"{p.type} {p.name}"
            raise ValueError(L)
        ps = ", ".join(pstr(p) for p in f.params)
        if L == "py":
            return f"def {f.name}({ps})" + (f" -> {f.ret}" if f.ret else "") + ":"
        if L == "js":
            return ("export " if f.public else "") + f"function {f.name}({ps}) {{"
        if L == "ts":
            asy = "async " if f.ret and f.ret.startswith("Promise") else ""
            return ("export " if f.public else "") + f"{asy}function {f.name}({ps})" + (f": {f.ret}" if f.ret else "") + " {"
        if L == "go":
            return f"func {f.name}({ps})" + (f" {f.ret}" if f.ret else "") + " {"
        if L == "java":
            return ("public" if f.public else "private") + f" static {f.ret or 'void'} {f.name}({ps}) {{"
        if L == "rb":
            return ("private " if not f.public else "") + f"def {f.name}" + (f"({ps})" if ps else "")
        raise ValueError(L)

    def render_func(self, f: Func, base_indent: str = "") -> list[str]:
        L, ind = self.lang, INDENT[self.lang]
        out = []
        if f.doc and L != "py":
            if L in ("js", "ts", "java"):
                out.append(base_indent + f"/** {f.doc} */")
            elif L == "go":
                out.append(base_indent + f"// {f.name} {f.doc[0].lower()}{f.doc[1:]}")
            elif L == "rb":
                out.append(base_indent + f"# {f.doc}")
        out.append(base_indent + self.sig_line(f))
        if f.doc and L == "py":
            out.append(base_indent + ind + f'"""{f.doc}"""')
        cm = "#" if L in ("py", "rb") else "//"
        for i, st in enumerate(f.body):
            if i in f.comments:
                out.append(base_indent + ind + f"{cm} {f.comments[i]}")
            for ln in st.split("\n"):
                depth = len(ln) - len(ln.lstrip("\t"))
                out.append(base_indent + ind + ind * depth + ln.lstrip("\t"))
        if L in ("js", "ts", "go", "java"):
            out.append(base_indent + "}")
        elif L == "rb":
            out.append(base_indent + "end")
        return out

    def header(self, mod: str) -> tuple[list[str], list[str], str]:
        """(header lines, footer lines, function indent)."""
        L, n = self.lang, self.names
        if L == "py":
            hd = ["import logging"]
            if self.annotate:
                hd.append("from typing import Optional")
            hd += [f"from .{n.noun()} import {n.ident('snake')}", "", "log = logging.getLogger(__name__)", ""]
            return hd, [], ""
        if L in ("js", "ts"):
            return ([f"import {{ {n.ident('camel')} }} from './{n.noun()}.js';", "",
                     f"const log = createLogger('{mod}');", ""], [], "")
        if L == "go":
            return ([f"package {n.noun()}", "", "import (", '\t"context"', '\t"errors"', '\t"fmt"', '\t"log"',
                     ")", ""], [], "")
        if L == "java":
            self.class_name = case([n.noun(), self.rng.choice(['service', 'repository', 'controller', 'util'])],
                                   'pascal')
            self.java_pkg = f"com.{n.org()}.{n.project()}"
            return ([f"package {self.java_pkg};", "", "import java.util.*;", "",
                     f"public class {self.class_name} {{", ""], ["}"], "    ")
        if L == "rb":
            self.class_name = case([n.noun(), 'service'], 'pascal')
            return ([f"class {self.class_name}", ""], ["end"], "  ")
        raise ValueError(L)


@dataclass
class Module:
    gen: Gen
    funcs: list[Func]
    head: list[str]
    foot: list[str]
    indent: str

    def render(self) -> str:
        lines = list(self.head)
        for i, f in enumerate(self.funcs):
            if i:
                lines.append("")
                if self.gen.lang == "py":
                    lines.append("")
            lines += self.gen.render_func(f, self.indent)
        if self.foot:
            lines += [""] + self.foot
        return "\n".join(lines) + "\n"

    def copy(self) -> Module:
        return Module(self.gen, copy.deepcopy(self.funcs), self.head, self.foot, self.indent)

    def find(self, name: str) -> Func:
        return next(f for f in self.funcs if f.name == name)


def make_module(gen: Gen, nfuncs: int, n_private: int = 0, mod: str = "service") -> Module:
    hd, ft, ind = gen.header(mod)
    funcs = []
    priv = set(gen.rng.sample(range(nfuncs), min(n_private, nfuncs)))
    for i in range(nfuncs):
        funcs.append(gen.func(public=i not in priv))
    return Module(gen, funcs, hd, ft, ind)


# edits (each returns True when it changed something) -----------------------------------------
def edit_body(gen: Gen, f: Func) -> None:
    """Change the body only: replace or insert a statement, or tweak a number."""
    rng = gen.rng
    gen.local_v = gen.local_v if hasattr(gen, "local_v") else "x"
    before = list(f.body)
    for _ in range(20):
        mode = rng.choice(["replace", "insert", "number"])
        idx = rng.randrange(max(1, len(f.body) - 1)) if f.body else 0
        if mode == "number":
            for i, st in enumerate(f.body):
                m = re.search(r"\b(\d+)\b", st)
                if m:
                    new = str(int(m.group(1)) + rng.choice([1, 2, 5, 10, -1]))
                    if new != m.group(1) and int(new) > 0:
                        f.body[i] = st[:m.start()] + new + st[m.end():]
                        break
        elif mode == "replace" and f.body:
            f.body[idx] = gen.stmt(f, avoid_line=f.body[idx])
        else:
            f.body.insert(idx, gen.stmt(f))
        if f.body != before:
            return
    f.body.insert(0, gen.stmt(f))


def rename_local(gen: Gen, f: Func) -> bool:
    text = "\n".join(f.body)
    words = set(re.findall(r"\b[a-z][A-Za-z_]{2,}\b", text)) - {p.name for p in f.params}
    cands = [w for w in words if w in (getattr(gen, "local_v", ""), getattr(gen, "local_w", ""))]
    cands = [w for w in cands if re.search(rf"\b{w}\b", text)]
    if not cands:
        return False
    old = gen.rng.choice(sorted(cands))
    new = old + gen.rng.choice(["_list", "s", "_map", "_out", "_items", "_val"]) if gen.lang in ("py", "rb") \
        else old + gen.rng.choice(["List", "Map", "Out", "Items", "Val"])
    f.body = [re.sub(rf"\b{old}\b", new, s) for s in f.body]
    return True


def edit_comment(gen: Gen, f: Func) -> None:
    rng = gen.rng
    if f.doc and rng.random() < 0.5:
        f.doc = gen.doc_text(f) if rng.random() < 0.5 else f.doc.rstrip(".") + " " + rng.choice(
            ["(cached).", "and log it.", "in order.", "once per request."])
        return
    idx = rng.randrange(len(f.body)) if f.body else 0
    f.comments[idx] = gen.comment_text()


def sig_edit(gen: Gen, f: Func, kind: str) -> bool:
    """Apply one signature edit of `kind` to f. Returns False if not applicable."""
    rng, L = gen.rng, gen.lang
    ps = f.params
    if kind == "add_param":
        p = Param(gen.pname({q.name for q in ps}), gen.ptype(), None)
        if L in HAS_DEFAULTS and (rng.random() < 0.6 or (ps and ps[-1].default is not None)):
            p.default = gen.default()
        ps.append(p)
        return True
    if kind == "remove_param":
        if not ps or (L == "go" and len(ps) == 1 and ps[0].name == "ctx"):
            return False
        cand = [i for i, p in enumerate(ps) if p.name != "ctx"]
        ps.pop(rng.choice(cand))
        return True
    if kind == "rename_param":
        cand = [p for p in ps if p.name != "ctx"]
        if not cand:
            return False
        rng.choice(cand).name = gen.pname({q.name for q in ps})
        return True
    if kind == "reorder_params":
        cand = [i for i, p in enumerate(ps) if p.default is None and p.name != "ctx"]
        if len(cand) < 2:
            return False
        i, j = rng.sample(cand, 2)
        ps[i], ps[j] = ps[j], ps[i]
        return True
    if kind == "change_default":
        cand = [p for p in ps if p.default is not None]
        if L not in HAS_DEFAULTS:
            return False
        if not cand:
            if not ps:
                return False
            ps[-1].default = gen.default()  # gives the last parameter a default
            return True
        p = rng.choice(cand)
        old = p.default
        for _ in range(10):
            p.default = gen.default()
            if p.default != old:
                return True
        return False
    if kind == "change_ret":
        if L not in RETS or (L == "py" and not gen.annotate):
            return False
        old = f.ret
        for _ in range(10):
            f.ret = rng.choice(RETS[L]).replace("{T}", gen.type_name)
            if f.ret != old:
                r = gen.ret_stmt(f)
                f.body = [s for s in f.body if not s.startswith("return ") or "\n" in s]
                f.body = [s for s in f.body if s != gen.local_v]
                if r:
                    f.body.append(r)
                return True
        return False
    if kind == "change_type":
        cand = [p for p in ps if p.type is not None and p.name != "ctx"]
        if not cand:
            return False
        p = rng.choice(cand)
        old = p.type
        for _ in range(10):
            p.type = rng.choice(PTYPES[L])
            if p.type != old:
                return True
        return False
    raise ValueError(kind)


SIG_KINDS = ["add_param", "remove_param", "rename_param", "reorder_params", "change_default", "change_ret",
             "change_type"]
PARAM_KINDS = ["add_param", "remove_param", "rename_param", "reorder_params", "change_type"]


# paths -----------------------------------------------------------------------------------------
ROOTS = {False: ["src", "app", "internal", "services", "server"], True: ["lib", "pkg", "modules", "core"]}


def src_path(lang: str, names: Names, probe: bool, gen: Gen | None = None) -> str:
    rng = names.rng
    if lang == "java" and gen is not None and hasattr(gen, "class_name"):
        return f"src/main/java/{gen.java_pkg.replace('.', '/')}/{gen.class_name}.java"
    if lang == "rb" and gen is not None and hasattr(gen, "class_name"):
        stem = gen.class_name[:-len("Service")].lower()
        return rng.choice([f"app/services/{stem}_service.rb", f"lib/{names.project()}/{stem}_service.rb"])
    if lang == "java":
        return (f"src/main/java/com/{names.org()}/{names.project()}/"
                f"{case([names.noun(), rng.choice(['service', 'repository', 'controller', 'util'])], 'pascal')}.java")
    if lang == "rb":
        return rng.choice([f"app/models/{names.noun()}.rb", f"app/services/{names.noun()}_service.rb",
                           f"lib/{names.project()}/{names.noun()}.rb"])
    root = rng.choice(ROOTS[probe])
    if lang == "go":
        return f"{root}/{names.noun()}/{names.noun()}.go"
    mod = names.noun() if rng.random() < 0.6 else case([names.adj(), names.noun()], "snake" if lang == "py" else "camel")
    sub = names.project() if lang == "py" else names.noun()
    return f"{root}/{sub}/{mod}{EXT[lang]}"


def module_diff(path: str, before: Module, after: Module, rng: random.Random) -> str:
    from .base import file_diff
    return file_diff(path, before.render(), after.render(), rng, context=rng.choice([2, 3, 3, 3, 3, 4, 5]))
