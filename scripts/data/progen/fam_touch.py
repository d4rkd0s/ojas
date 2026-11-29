# SPDX-License-Identifier: CC0-1.0
"""Family `touch` (v1.2): which kinds of files a change touches, in more renderings and with more
questions than v1.1's `files` family.

Train renderings: full diff, `git diff --stat`, `git diff --name-only`, `git diff --name-status`
(with renames), a GitHub "Files changed" list, a PR file tree. Probe-only: `git diff --numstat`,
`hg status`. Paths include monorepo prefixes (packages/, apps/, services/) and generated or vendored
directories.

Each file is drawn from a category (src, test, docs, ci, mig, lock, gen, cfg) and the answer is
computed from the categories (rules in `kind`):
- only_docs: yes iff every file is documentation (.md, .rst, .adoc);
- ci / mig / lock / any_tests: yes iff some file is CI configuration / a migration / a lockfile / a test;
- any_prod: yes iff some file is hand-written application source (items never contain migrations or
  generated/vendored files, whose status as production code is a matter of convention);
- only_gen: yes iff every file is generated or vendored;
- big: yes iff additions plus deletions exceed N; Ambiguous Input when the rendering shows no line
  counts (name-only, name-status, hg status);
- owner: yes iff some changed file's CODEOWNERS owner (last matching rule) is the asked team;
  Ambiguous Input when CODEOWNERS is not shown (team names never echo path words).
Hard negatives: package.json next to a lockfile question, `src/x/migrate_flags.py`, `lockfile_parser.go`,
`vendor_client.py`, `generated_ids.ts`, `.github/CODEOWNERS`, Dockerfile.
"""

from __future__ import annotations

import random

from .base import Names, case, file_diff, short_sha
from .base12 import Family12
from .fam_files import content_pair

CATS = ["src", "test", "docs", "ci", "mig", "lock", "gen", "cfg"]
LOCKS = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "go.sum", "pipfile.lock",
         "uv.lock", "gemfile.lock", "composer.lock"}
GEN_DIRS = {"vendor", "third_party", "node_modules", "generated", "__generated__", "dist"}
GEN_SUFFIX = ("_pb2.py", "_pb2_grpc.py", ".pb.go", ".min.js", ".generated.ts")
CI_FILES = {".gitlab-ci.yml", "jenkinsfile", "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml",
            ".drone.yml", ".woodpecker.yml"}
CFG_FILES = {"dockerfile", "makefile", "package.json", "pyproject.toml", "go.mod", "cargo.toml", "tsconfig.json",
             ".gitignore", ".editorconfig", "docker-compose.yml", "codeowners", "setup.cfg", "gemfile", "build.gradle"}
CODE_EXT = {"py", "ts", "tsx", "js", "go", "rs", "java", "rb", "kt"}
TEAMS = {"A": "falcon otter maple cobalt granite juniper lynx quill".split(),
         "B": "heron birch onyx saffron quartz wren".split()}
MONO = {"A": ["packages", "apps", "services"], "B": ["modules", "components"]}


def kind(path: str) -> str:
    """Reference classifier used by the generator (tests/progen_checks.py re-implements it)."""
    p = path.lower()
    segs = p.split("/")
    base = segs[-1]
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    if base in LOCKS:
        return "lock"
    if any(s in GEN_DIRS for s in segs[:-1]) or base.endswith(GEN_SUFFIX) or base.startswith("zz_generated"):
        return "gen"
    if p.startswith((".github/workflows/", ".github/actions/", ".circleci/", ".buildkite/")) or base in CI_FILES:
        return "ci"
    if "migrations" in segs[:-1] or "migration" in segs[:-1] or "db/migrate/" in p or "alembic/versions/" in p:
        return "mig"
    if any(s in ("tests", "test", "spec", "__tests__") for s in segs[:-1]) or base.endswith(
            ("_test.go", ".test.ts", ".test.tsx", ".test.js", ".spec.js", ".spec.ts", "_spec.rb", "_test.rb")) or \
            (base.startswith("test_") and base.endswith(".py")):
        return "test"
    if ext in ("md", "rst", "adoc"):
        return "docs"
    if base in CFG_FILES or (segs[0] == "config" and ext in ("yaml", "yml", "json", "toml")):
        return "cfg"
    if ext in CODE_EXT:
        return "src"
    return "other"


def _mono(rng, n: Names, probe: bool) -> str:
    return f"{rng.choice(MONO[n.pool])}/{n.noun()}/" if rng.random() < 0.35 else ""


def path_of(cat: str, rng: random.Random, n: Names, probe: bool, hard: bool = False) -> str:
    noun, verb, proj = n.noun(), n.verb(), n.project()
    pre = _mono(rng, n, probe)
    if cat == "src":
        lang = rng.choice(["py", "ts", "go", "js", "tsx", "rs"] if not probe else ["py", "ts", "go", "kt", "java", "rb"])
        root = rng.choice(["src", "app", "internal", "services"] if not probe else ["lib", "pkg", "core"])
        if hard:
            stem = rng.choice(["latest_" + noun, "contest", "attestation", "feedback", "testimonial", "docstring_" + noun,
                               "readme_render", "migrate_flags", "lockfile_parser", "vendor_client", "generated_ids",
                               "ci_report", "dist_" + noun, "lockstep"])
        else:
            stem = case([verb, noun] if rng.random() < 0.4 else [noun], "snake" if lang in ("py", "go", "rs", "rb") else "camel")
        return f"{pre}{root}/{proj}/{stem}.{lang}"
    if cat == "test":
        if probe:
            return pre + rng.choice([f"spec/models/{noun}_spec.rb", f"src/test/java/com/{n.org()}/{case([noun, 'test'], 'pascal')}.java",
                                     f"test/{noun}_test.rb", f"src/test/kotlin/{case([noun, 'test'], 'pascal')}.kt"])
        return pre + rng.choice([f"tests/test_{noun}.py", f"tests/unit/test_{verb}_{noun}.py", f"src/{noun}/{noun}.test.ts",
                                 f"src/__tests__/{noun}.spec.js", f"internal/{noun}/{noun}_test.go", f"tests/fixtures/{noun}.json",
                                 f"src/components/{case([noun], 'pascal')}.test.tsx"])
    if cat == "docs":
        if probe:
            return pre + rng.choice([f"doc/{noun}.md", f"guides/{verb}-{noun}.adoc", "HISTORY.md", f"doc/{noun}.rst"])
        return pre + rng.choice(["README.md", f"docs/{noun}.md", "CHANGELOG.md", "CONTRIBUTING.md", f"docs/guide/{verb}_{noun}.rst",
                                 f"docs/adr/{rng.randint(1, 40):04d}-{verb}-{noun}.md"])
    if cat == "ci":
        if probe:
            return rng.choice([".travis.yml", "bitbucket-pipelines.yml", ".drone.yml", ".woodpecker.yml"])
        return rng.choice([f".github/workflows/{rng.choice(['ci', 'test', 'release', 'lint', noun])}.yml", ".gitlab-ci.yml",
                           ".circleci/config.yml", "Jenkinsfile", "azure-pipelines.yml", ".buildkite/pipeline.yml",
                           f".github/actions/setup-{noun}/action.yml"])
    if cat == "mig":
        num = rng.randint(1, 240)
        if probe:
            return pre + rng.choice([f"db/migrate/2025{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(100000, 235959)}_add_{noun}.rb",
                                     f"src/main/resources/db/migration/V{num}__create_{noun}.sql"])
        return pre + rng.choice([f"migrations/{num:04d}_{verb}_{noun}.py", f"db/migrations/{num:03d}_{noun}.sql",
                                 f"alembic/versions/{short_sha(rng)}{short_sha(rng)[:5]}_{verb}_{noun}.py",
                                 f"src/{proj}/migrations/{num:04d}_{noun}.py",
                                 f"prisma/migrations/2025{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}_{noun}/migration.sql"])
    if cat == "lock":
        if probe:
            return pre + rng.choice(["Gemfile.lock", "composer.lock", "uv.lock"])
        return pre + rng.choice(["package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock", "go.sum", "Pipfile.lock"])
    if cat == "gen":
        if probe:
            return rng.choice([f"pkg/apis/{noun}/v1/zz_generated.deepcopy.go", f"build/generated/{noun}/{case([noun], 'pascal')}.java",
                               f"third_party/{n.org()}/{noun}/{noun}.c"])
        return pre + rng.choice([f"vendor/github.com/{n.org()}/{noun}/{noun}.go", f"src/{proj}/gen/{noun}_pb2.py",
                                 f"api/{noun}/{noun}.pb.go", f"dist/{proj}.min.js", f"src/__generated__/{noun}.graphql.ts",
                                 f"third_party/{noun}/{noun}.py", f"src/generated/{noun}Client.ts"])
    if cat == "cfg":
        return pre + rng.choice(["Dockerfile", "Makefile", "package.json", "pyproject.toml", "go.mod", "Cargo.toml", "tsconfig.json",
                                 ".gitignore", "docker-compose.yml", f"config/{noun}.yaml", ".editorconfig"] +
                                ([".github/CODEOWNERS"] if not pre else []))
    raise ValueError(cat)


# ---------------------------------------------------------------------------- contents for full diffs
def content12(path: str, rng: random.Random, n: Names) -> tuple[str, str]:
    base = path.rsplit("/", 1)[-1]
    low = base.lower()
    ext = low.rsplit(".", 1)[-1] if "." in low else low
    k = kind(path)
    if k == "lock":
        pkg = n.noun()
        a, b = f"1.{rng.randint(0, 9)}.{rng.randint(0, 9)}", f"1.{rng.randint(10, 19)}.{rng.randint(0, 9)}"
        if low == "go.sum":
            t = "github.com/{o}/{p} v{v} h1:{h}=\n"
            return (t.format(o=n.org(), p=pkg, v=a, h=short_sha(rng) * 3),
                    t.format(o=n.org(), p=pkg, v=b, h=short_sha(rng) * 3))
        if low.endswith(".json"):
            t = '{{\n  "packages": {{\n    "node_modules/{p}": {{\n      "version": "{v}"\n    }}\n  }}\n}}\n'
        elif low == "yarn.lock":
            t = '"{p}@^1.0.0":\n  version "{v}"\n  resolved "https://registry.yarnpkg.com/{p}/-/{p}-{v}.tgz"\n'
        elif low == "pnpm-lock.yaml":
            t = "packages:\n  /{p}@{v}:\n    resolution: {{integrity: sha512-abc}}\n"
        else:
            t = '[[package]]\nname = "{p}"\nversion = "{v}"\n'
        return t.format(p=pkg, v=a), t.format(p=pkg, v=b)
    if k == "gen" and ext in ("py", "go", "ts", "js", "java", "c"):
        mark = "// Code generated by protoc-gen-go. DO NOT EDIT." if ext == "go" else \
            "# Generated by the protocol buffer compiler.  DO NOT EDIT!" if ext == "py" else "/* Generated file. Do not edit. */"
        f = n.ident("snake")
        b = f"{mark}\n\n{f} = {rng.randint(1, 99)}\n{n.ident('snake')} = {rng.randint(1, 99)}\n"
        return b, b.replace(f"{f} = ", f"{f} = 1")
    if ext in ("tsx", "rs", "java", "rb", "kt"):
        f = n.ident("snake" if ext in ("rs", "rb") else "camel")
        tmpl = {"tsx": "export function {f}() {{\n  return <div>{s}</div>;\n}}\n", "rs": "pub fn {f}() -> u32 {{\n    {v}\n}}\n",
                "java": "class {c} {{\n    int {f}() {{ return {v}; }}\n}}\n", "rb": "def {f}\n  {v}\nend\n",
                "kt": "fun {f}(): Int {{\n    return {v}\n}}\n"}[ext]
        c = case([n.noun()], "pascal")
        v = rng.randint(1, 99)
        return tmpl.format(f=f, s=n.noun(), v=v, c=c), tmpl.format(f=f, s=n.noun() + " " + n.noun(), v=v + 1, c=c)
    return content_pair(path, rng, n)


# ---------------------------------------------------------------------------- rendering
def render(fmt: str, files: list[dict], rng: random.Random, n: Names, counts: bool = True) -> str:
    """files: [{"path", "st" (M/A/D/R), "old" (for R), "add", "del"}]."""
    if fmt == "diff":
        parts = []
        for f in files:
            b, a = content12(f["path"], rng, n)
            parts.append(file_diff(f["path"], b, a, rng, context=2, new=f["st"] == "A", deleted=f["st"] == "D"))
        return "\n".join(parts)
    if fmt == "stat":
        w = max(len(f["path"]) for f in files)
        lines = []
        for f in files:
            bar = "+" * min(f["add"], 30) + "-" * min(f["del"], 30)
            lines.append(f" {f['path'].ljust(w)} | {f['add'] + f['del']:4d} {bar}")
        ins, dels = sum(f["add"] for f in files), sum(f["del"] for f in files)
        lines.append(f" {len(files)} file{'s' if len(files) > 1 else ''} changed, {ins} insertion{'s' if ins != 1 else ''}(+), "
                     f"{dels} deletion{'s' if dels != 1 else ''}(-)")
        return "\n".join(lines)
    if fmt == "nameonly":
        head = [rng.choice(["$ git diff --name-only main...HEAD", "$ git diff --name-only origin/main", "$ gh pr diff --name-only"])] \
            if rng.random() < 0.6 else []
        return "\n".join(head + [f["path"] for f in files])
    if fmt == "namestatus":
        head = ["$ git diff --name-status main...HEAD"] if rng.random() < 0.5 else []
        out = []
        for f in files:
            if f["st"] == "R":
                out.append(f"R{rng.randint(75, 99):03d}\t{f['old']}\t{f['path']}")
            else:
                out.append(f"{f['st']}\t{f['path']}")
        return "\n".join(head + out)
    if fmt == "ghfiles":
        ins, dels = sum(f["add"] for f in files), sum(f["del"] for f in files)
        lines = [f"Showing {len(files)} changed file{'s' if len(files) > 1 else ''} with {ins} addition{'s' if ins != 1 else ''} "
                 f"and {dels} deletion{'s' if dels != 1 else ''}.", ""]
        lines += [f"{f['path']} +{f['add']} -{f['del']}" for f in files]
        return "\n".join(lines)
    if fmt == "tree":
        tree: dict = {}
        for f in files:
            node = tree
            parts = f["path"].split("/")
            for d in parts[:-1]:
                node = node.setdefault(d + "/", {})
            node[parts[-1]] = f
        lines = [rng.choice(["Files changed", "Changed files", f"{len(files)} files changed"])]

        def walk(node, prefix):
            items = list(node.items())
            for i, (name, sub) in enumerate(items):
                last = i == len(items) - 1
                con = "└── " if last else "├── "
                if isinstance(sub, dict) and name.endswith("/"):
                    lines.append(prefix + con + name)
                    walk(sub, prefix + ("    " if last else "│   "))
                else:
                    lines.append(prefix + con + name + (f" (+{sub['add']} -{sub['del']})" if counts else ""))
        walk(tree, "")
        return "\n".join(lines)
    if fmt == "numstat":
        return "\n".join(f"{f['add']}\t{f['del']}\t{f['path']}" for f in files)
    if fmt == "hgstatus":
        return "\n".join(f"{ {'M': 'M', 'A': 'A', 'D': 'R', 'R': 'M'}[f['st']] } {f['path']}" for f in files)
    raise ValueError(fmt)


COUNTED = {"stat", "ghfiles", "tree", "numstat"}


# ---------------------------------------------------------------------------- makers
def _cats(rng, qid, want, k):
    if qid == "only_docs" or qid == "only_gen":
        t = "docs" if qid == "only_docs" else "gen"
        if want == "yes":
            return [t] * k
        others = [c for c in CATS if c != t and c != "mig"]
        return [t] * max(0, k - 1) + [rng.choice(others)] if rng.random() < 0.7 else \
            [rng.choice([t] + others) for _ in range(k - 1)] + [rng.choice(others)]
    if qid == "any_prod":
        pool = ["test", "docs", "ci", "cfg", "lock"]
        cats = [rng.choice(pool + ["test", "test"]) for _ in range(k)]
        if want == "yes":
            cats[rng.randrange(k)] = "src"
        return cats
    if qid in ("big", "owner"):
        return [rng.choice(["src", "src", "test", "docs", "cfg", "ci", "mig"]) for _ in range(k)]
    target = {"ci": "ci", "mig": "mig", "lock": "lock", "any_tests": "test"}[qid]
    others = [c for c in CATS if c != target]
    cats = [rng.choice(others) for _ in range(k)]
    if want == "yes":
        cats[rng.randrange(k)] = target
    return cats


def _files(rng, names, probe, cats, fmt, qid):
    out, seen = [], set()
    for c in cats:
        for _ in range(25):
            p = path_of(c, rng, names, probe, hard=c == "src" and rng.random() < 0.4)
            if p not in seen and kind(p) == c and not (qid == "owner" and p.endswith("CODEOWNERS")):
                break
        else:
            return None
        seen.add(p)
        st = rng.choice("MMMMMAAD") if c not in ("cfg", "lock", "ci") else "M"
        f = {"path": p, "st": st, "add": 0, "del": 0, "old": None}
        if fmt == "namestatus" and qid != "owner" and c in ("src", "test", "docs") and rng.random() < 0.15:
            # rename inside the same category
            for _ in range(10):
                o = path_of(c, rng, names, probe)
                if o not in seen and kind(o) == c and o.rsplit(".", 1)[-1] == p.rsplit(".", 1)[-1]:
                    f["st"], f["old"] = "R", o
                    seen.add(o)
                    break
        out.append(f)
    for f in out:
        hi = 900 if kind(f["path"]) == "lock" else 120
        f["add"] = rng.randint(0, hi) if f["st"] != "D" else 0
        f["del"] = rng.randint(0, hi // 2) if f["st"] != "A" else rng.randint(1, hi // 2) if f["st"] == "D" else 0
        if f["add"] + f["del"] == 0:
            f["add"] = 1
    return out


def _answer(qid, kinds, slots=None, files=None, rules=None):
    if qid == "only_docs":
        return all(k == "docs" for k in kinds)
    if qid == "only_gen":
        return all(k == "gen" for k in kinds)
    if qid == "any_prod":
        return "src" in kinds
    if qid == "big":
        return sum(f["add"] + f["del"] for f in files) > slots["N"]
    if qid == "owner":
        return any(owner_of(f["path"], rules) == slots["TEAM"] for f in files)
    return {"ci": "ci", "mig": "mig", "lock": "lock", "any_tests": "test"}[qid] in kinds


def _scale_counts(rng, files, N, want):
    total = N * (rng.uniform(1.08, 3.0) if want == "yes" else rng.uniform(0.15, 0.93))
    w = [rng.random() + 0.05 for _ in files]
    s = sum(w)
    for f, x in zip(files, w):
        t = max(1, int(total * x / s))
        if f["st"] == "A":
            f["add"], f["del"] = t, 0
        elif f["st"] == "D":
            f["add"], f["del"] = 0, t
        else:
            f["add"] = max(0, int(t * rng.uniform(0.3, 1.0)))
            f["del"] = t - f["add"]


# ---------------------------------------------------------------------------- CODEOWNERS
def owner_of(path: str, rules: list[tuple[str, str]]) -> str | None:
    """GitHub CODEOWNERS: the last matching rule wins. Patterns used: '*', '*.ext', '/dir/'."""
    own = None
    for pat, team in rules:
        if pat == "*" or (pat.startswith("*.") and path.endswith(pat[1:])) or \
                (pat.startswith("/") and pat.endswith("/") and ("/" + path).startswith(pat)):
            own = team
    return own


def make_rules(rng, names, files, ask, want):
    """CODEOWNERS rules over the changed files such that `ask` owns some changed file iff want == yes."""
    org = ask.split("/")[0][1:]
    teams = [f"@{org}/{t}" for t in rng.sample(TEAMS[names.pool], 4)]
    if ask not in teams:
        teams[0] = ask
    others = [t for t in teams if t != ask]
    rules = []
    if rng.random() < 0.5:
        rules.append(("*", rng.choice(teams)))
    dirs = sorted({"/" + "/".join(f["path"].split("/")[:2 if f["path"].count("/") >= 2 else 1]) + "/" for f in files if "/" in f["path"]})
    rng.shuffle(dirs)
    for d in dirs[: rng.randint(1, max(1, len(dirs)))]:
        rules.append((d, rng.choice(teams)))
    if rng.random() < 0.3:
        rules.append(("*.md", rng.choice(teams)))
    if not rules:
        rules.append(("*", rng.choice(others)))
    owned = lambda: any(owner_of(f["path"], rules) == ask for f in files)
    # adjust: append rules (last match wins) until the wanted answer holds
    for _ in range(8):
        if owned() == (want == "yes"):
            return rules
        if want == "yes":
            f = rng.choice(files)
            d = "/" + f["path"].split("/")[0] + "/" if "/" in f["path"] else "*." + f["path"].rsplit(".", 1)[-1]
            rules.append((d, ask))
        else:
            for f in files:
                if owner_of(f["path"], rules) == ask:
                    d = "/" + f["path"].split("/")[0] + "/" if "/" in f["path"] else "*." + f["path"].rsplit(".", 1)[-1]
                    rules.append((d, rng.choice(others)))
    return rules if owned() == (want == "yes") else None


def render_rules(rules):
    w = max(len(p) for p, _ in rules)
    return "$ cat .github/CODEOWNERS\n" + "\n".join(f"{p.ljust(w)}  {t}" for p, t in rules)


def make_touch(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    k = rng.randint(1, 2 + int(size * 2)) if fmt == "diff" else rng.randint(2, 4 + int(size * 10))
    if qid in ("only_docs", "only_gen") and want == "no":
        k = max(k, 2)
    cats = _cats(rng, qid, want, k)
    rng.shuffle(cats)
    files = _files(rng, names, probe, cats, fmt, qid)
    if files is None:
        return None
    slots = {}
    rules = None
    if qid == "big":
        slots["N"] = rng.choice([50, 100, 150, 200, 300, 500, 1000])
        _scale_counts(rng, files, slots["N"], want)
    if qid == "owner":
        slots["TEAM"] = f"@{names.org()}/{rng.choice(TEAMS[names.pool])}"
        rules = make_rules(rng, names, files, slots["TEAM"], want)
        if rules is None:
            return None
    art = render(fmt, files, rng, names)
    if rules is not None:
        art = render_rules(rules) + "\n\n" + art
    ans = _answer(qid, [kind(f["path"]) for f in files] + [kind(f["old"]) for f in files if f["old"]], slots, files, rules)
    return slots, art, "yes" if ans else "no"


def pair_touch(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    k = rng.randint(2, 4 + int(size * 8))
    files = _files(rng, names, probe, _cats(rng, qid, want, k), fmt, qid)
    if files is None:
        return None
    seed = rng.random()
    if qid == "big":
        if fmt not in COUNTED:
            return None
        N = rng.choice([50, 100, 150, 200, 300, 500, 1000])
        _scale_counts(rng, files, N, want)
        twin = render(fmt, files, random.Random(seed), names)
        amb_fmt = "hgstatus" if probe else rng.choice(["nameonly", "namestatus", "tree"])
        amb = render(amb_fmt, files, random.Random(seed), names, counts=False)
        ans = sum(f["add"] + f["del"] for f in files) > N
        return {"N": N}, amb, twin, "yes" if ans else "no"
    if qid == "owner":
        team = f"@{names.org()}/{rng.choice(TEAMS[names.pool])}"
        rules = make_rules(rng, names, files, team, want)
        if rules is None:
            return None
        body = render(fmt, files, random.Random(seed), names)
        ans = any(owner_of(f["path"], rules) == team for f in files)
        return {"TEAM": team}, body, render_rules(rules) + "\n\n" + body, "yes" if ans else "no"
    return None


TOUCH = Family12(
    name="touch",
    formats=["diff", "stat", "nameonly", "namestatus", "ghfiles", "tree"],
    probe_formats=["numstat", "hgstatus"],
    questions={
        "only_docs": {"train": ["Does this change only touch documentation?", "Are all the changed files documentation?",
                                "Is this a docs-only change?"],
                      "probe": ["Is every file in this change a documentation file?", "Are these changes limited to docs?"]},
        "ci": {"train": ["Does this change touch CI configuration?", "Is any CI pipeline file modified here?",
                         "Does this PR change the continuous integration setup?"],
               "probe": ["Are any CI build pipeline definitions edited?", "Does this touch the CI workflows?"]},
        "mig": {"train": ["Does this change include a database migration?", "Are any migration files added or changed?",
                          "Does this PR touch migrations?"],
                "probe": ["Is there a schema migration among these files?", "Does this change set ship a migration?"]},
        "lock": {"train": ["Does this change touch a lockfile?", "Is any dependency lockfile modified?", "Are lockfiles part of this change?"],
                 "probe": ["Does this alter a package lock file?", "Is a dependency lock among the changed files?"]},
        "any_tests": {"train": ["Are any tests changed?", "Does this change touch any test files?", "Does this PR modify or add tests?"],
                      "probe": ["Is any test code part of this change?", "Do these changes include test files?"]},
        "any_prod": {"train": ["Does this change any production code?", "Is any production source file modified?",
                               "Does this PR touch application code outside tests?"],
                     "probe": ["Is any non-test application source changed here?", "Does this change modify hand-written application code?"]},
        "only_gen": {"train": ["Are all the changed files generated or vendored?", "Is this change limited to generated or vendored code?",
                               "Does this change touch only vendored or generated files?"],
                     "probe": ["Is every changed file machine-generated or vendored third-party code?",
                               "Are these edits confined to generated and vendored files?"]},
        "big": {"train": ["Does this change add or remove more than {N} lines in total?", "Is this change larger than {N} changed lines?",
                          "Are more than {N} lines changed in total?"],
                "probe": ["Does the total of added plus removed lines exceed {N}?",
                          "Is the change bigger than {N} lines (additions plus deletions)?"]},
        "owner": {"train": ["Does this change touch any file owned by {TEAM}?", "Is any changed file owned by {TEAM}?",
                            "Does this PR need a review from {TEAM} as code owners?"],
                  "probe": ["Do any of these files fall under {TEAM} in CODEOWNERS?",
                            "Would {TEAM} be requested as a code owner for this change?"]},
    },
    make=make_touch,
    qformats={"big": ["stat", "ghfiles", "tree"], "owner": ["nameonly", "namestatus", "stat", "ghfiles", "tree"]},
    probe_qformats={"big": ["numstat"], "owner": ["numstat", "hgstatus"]},
    pair=pair_touch,
    amb_qids={"big", "owner"},
    amb_share=0.10,
)
