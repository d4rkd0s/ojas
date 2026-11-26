# SPDX-License-Identifier: CC0-1.0
"""Family `files`: which kinds of files a change touches, read from diff headers, `git diff --stat`
or `git show --name-status` (probe adds `git status --porcelain`).

Each file is drawn from a category (src, test, db, ci, docs, other) by a path maker, and the answer is
computed from the categories:
- only_tests: yes iff every changed file is a test file (tests, specs, fixtures, conftest);
- db: yes iff some file is in the database layer (migrations, schema, db/ or repository code);
- ci: yes iff some file is CI pipeline configuration;
- docs: yes iff some file is documentation (Markdown, reStructuredText, AsciiDoc, docs/).
Hard negatives are names that only look like a category (latest.py, feedback.py, circuit.go,
docstring.py, .github/CODEOWNERS, Dockerfile).
"""

from __future__ import annotations

import random

from .base import Family, Names, case, file_diff, short_sha
from .code import Gen, edit_body, make_module

CATS = ["src", "test", "db", "ci", "docs", "other"]


def path_of(cat: str, rng: random.Random, n: Names, probe: bool, hard: bool = False) -> str:
    noun, verb, proj = n.noun(), n.verb(), n.project()
    lang = rng.choice(["py", "ts", "go", "js"])
    if cat == "src":
        root = rng.choice(["lib", "pkg", "core"] if probe else ["src", "app", "internal", "services"])
        if hard:
            stem = rng.choice(["latest_" + noun, "contest", "attestation", "feedback", "dashboard", "sandbox",
                               "circuit", "docstring_" + noun, "readme_render", "testimonial", "dbg_" + noun])
        else:
            stem = case([verb, noun] if rng.random() < 0.4 else [noun], "snake" if lang in ("py", "go") else "camel")
        ext = {"py": ".py", "ts": ".ts", "go": ".go", "js": ".js"}[lang]
        return f"{root}/{proj}/{stem}{ext}"
    if cat == "test":
        if probe:
            return rng.choice([f"spec/models/{noun}_spec.rb", f"spec/requests/{noun}_spec.rb",
                               f"src/test/java/com/{n.org()}/{proj}/{case([noun, 'test'], 'pascal')}.java",
                               f"test/{noun}_test.rb", f"spec/fixtures/{noun}.yml"])
        return rng.choice([f"tests/test_{noun}.py", f"tests/unit/test_{verb}_{noun}.py", "tests/conftest.py",
                           f"src/{noun}/{noun}.test.ts", f"src/__tests__/{noun}.spec.js",
                           f"internal/{noun}/{noun}_test.go", f"tests/fixtures/{noun}.json",
                           f"tests/integration/test_{noun}_api.py"])
    if cat == "db":
        num = rng.randint(1, 240)
        if probe:
            return rng.choice([f"db/migrate/2024{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(100000, 235959)}_add_{noun}_to_{n.noun()}.rb",
                               f"src/main/resources/db/migration/V{num}__create_{noun}.sql",
                               "db/structure.sql"])
        return rng.choice([f"migrations/{num:04d}_{verb}_{noun}.py", f"db/migrations/{num:03d}_{noun}.sql",
                           f"alembic/versions/{short_sha(rng)}{short_sha(rng)[:5]}_{verb}_{noun}.py",
                           f"src/{proj}/db/{noun}_repository.py", f"internal/store/postgres/{noun}.go",
                           "prisma/schema.prisma", "db/schema.sql"])
    if cat == "ci":
        if probe:
            return rng.choice([".travis.yml", "bitbucket-pipelines.yml", ".drone.yml", ".woodpecker.yml"])
        return rng.choice([f".github/workflows/{rng.choice(['ci', 'test', 'release', 'lint', 'deploy', noun])}.yml",
                           ".gitlab-ci.yml", ".circleci/config.yml", "Jenkinsfile", "azure-pipelines.yml",
                           ".buildkite/pipeline.yml"])
    if cat == "docs":
        if probe:
            return rng.choice([f"doc/{noun}.md", f"guides/{noun}.adoc", f"{proj}/README.md", f"doc/{verb}-{noun}.rst"])
        return rng.choice(["README.md", f"docs/{noun}.md", "CHANGELOG.md", "CONTRIBUTING.md",
                           f"docs/guide/{verb}_{noun}.rst", f"docs/api/{noun}.md"])
    if cat == "other":
        return rng.choice(["Dockerfile", "Makefile", "package.json", "pyproject.toml", f"config/{noun}.yaml",
                           "docker-compose.yml", ".gitignore", ".github/CODEOWNERS", ".editorconfig"])
    raise ValueError(cat)


# ---------------------------------------------------------------------------- file contents
def content_pair(path: str, rng: random.Random, n: Names) -> tuple[str, str]:
    """(before, after) contents for a modified file of this path's type."""
    base = path.rsplit("/", 1)[-1]
    ext = base.rsplit(".", 1)[-1] if "." in base else base
    base = base if base != "CODEOWNERS" else "codeowners"
    if ext in ("py", "ts", "js", "go"):
        g = Gen(ext, n, rng)
        m = make_module(g, 1)
        m2 = m.copy()
        edit_body(g, m2.funcs[0])
        return m.render(), m2.render()
    if ext in ("md", "rst", "adoc"):
        title = " ".join(n.words(2)).title()
        lines = [f"# {title}" if ext == "md" else f"= {title}" if ext == "adoc" else f"{title}\n{'=' * len(title)}", ""]
        for _ in range(rng.randint(2, 5)):
            w = n.words(3)
            lines.append(f"Run `make {w[0]}` to {w[0]} the {w[1]} {w[2]} before the {n.noun()} step.")
        after = list(lines)
        i = rng.randrange(2, len(lines))
        after[i] = after[i].replace("before", rng.choice(["after", "during", "instead of"]))
        if after[i] == lines[i]:
            after.insert(i, f"Set `{n.noun().upper()}_URL` first.")
        return "\n".join(lines) + "\n", "\n".join(after) + "\n"
    if base == "codeowners":
        return f"/src/ @{n.org()}/{n.noun()}\n", f"/src/ @{n.org()}/{n.noun()}-team\n"
    if ext in ("yml", "yaml") and category(path) != "ci":
        k1, k2 = n.noun(), n.noun()
        b = f"{k1}:\n  {k2}: {rng.randint(1, 50)}\n  mode: {n.adj()}\n"
        return b, b.replace(f"{k2}: ", f"{k2}: 1")
    if ext in ("yml", "yaml"):
        v1, v2 = rng.choice([("3.11", "3.12"), ("18", "20"), ("1.21", "1.22"), ("ubuntu-22.04", "ubuntu-24.04")])
        lines = [f"name: {n.verb()}", "", "jobs:", f"  {n.verb()}:", f"    image: {rng.choice(['python', 'node', 'golang'])}:{v1}",
                 "    steps:", f"      - run: make {n.verb()}", f"      - run: make {n.verb()}"]
        after = [ln.replace(v1, v2) for ln in lines]
        return "\n".join(lines) + "\n", "\n".join(after) + "\n"
    if ext == "sql":
        t = n.noun()
        b = f"CREATE TABLE {t} (\n    id BIGSERIAL PRIMARY KEY,\n    {n.noun()}_id BIGINT NOT NULL\n);\n"
        return b, b.replace("\n);", f",\n    {n.adj()}_at TIMESTAMPTZ\n);")
    if ext == "json":
        k1, k2 = n.noun(), n.noun()
        return (f'{{\n  "{k1}": {rng.randint(1, 99)},\n  "{k2}": "{n.adj()}"\n}}\n',
                f'{{\n  "{k1}": {rng.randint(100, 199)},\n  "{k2}": "{n.adj()}"\n}}\n')
    if base == "Jenkinsfile":
        b = f"pipeline {{\n  agent any\n  stages {{\n    stage('{n.verb()}') {{\n      steps {{ sh 'make {n.verb()}' }}\n    }}\n  }}\n}}\n"
        return b, b.replace("agent any", f"agent {{ label '{n.noun()}' }}")
    if base == "Dockerfile":
        b = f"FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r requirements.txt\nCMD [\"python\", \"-m\", \"{n.project()}\"]\n"
        return b, b.replace("3.11", "3.12")
    if base == "Makefile":
        b = f"{n.verb()}:\n\tpytest -q\n\n{n.verb()}:\n\truff check .\n"
        return b, b.replace("-q", "-q -x")
    if ext == "rb":
        b = f"class {case([n.noun()], 'pascal')}Spec\n  it '{' '.join(n.words(2))}' do\n    expect({n.noun()}.size).to eq({rng.randint(1, 9)})\n  end\nend\n"
        return b, b.replace("to eq(", "to eq(1 + ")
    if ext == "java":
        b = f"class {case([n.noun()], 'pascal')}Test {{\n    @Test\n    void {n.ident('camel')}() {{\n        assertEquals({rng.randint(1, 9)}, run());\n    }}\n}}\n"
        return b, b.replace("run()", "run(true)")
    if ext == "prisma":
        m = case([n.noun()], "pascal")
        b = f"model {m} {{\n  id    Int    @id @default(autoincrement())\n  name  String\n}}\n"
        return b, b.replace("  name  String\n", f"  name  String\n  {n.adj()}  Boolean @default(false)\n")
    # toml, gitignore, CODEOWNERS, editorconfig, package.json and anything else: key-value lines
    k = n.noun()
    b = f"# {base}\n{k} = {rng.randint(1, 50)}\n{n.noun()} = \"{n.adj()}\"\n"
    return b, b.replace(f"{k} = ", f"{k} = 1")


# ---------------------------------------------------------------------------- rendering
def render(fmt: str, files: list[tuple[str, str]], rng: random.Random, n: Names) -> str:
    """files: list of (path, status) where status is M, A or D."""
    if fmt == "diff":
        parts = []
        for p, st in files:
            b, a = content_pair(p, rng, n)
            parts.append(file_diff(p, b, a, rng, context=3, new=st == "A", deleted=st == "D"))
        return "\n".join(parts)
    if fmt == "stat":
        w = max(len(p) for p, _ in files)
        lines, ins, dels = [], 0, 0
        for p, st in files:
            i = rng.randint(0, 40) if st != "D" else 0
            d = rng.randint(0, 30) if st != "A" else 0
            if i + d == 0:
                i = 1
            ins, dels = ins + i, dels + d
            bar = "+" * min(i, 25) + "-" * min(d, 25)
            lines.append(f" {p.ljust(w)} | {i + d:3d} {bar}")
        lines.append(f" {len(files)} file{'s' if len(files) > 1 else ''} changed, {ins} insertions(+), {dels} deletions(-)")
        return "\n".join(lines)
    if fmt == "namestatus":
        who = n.noun()
        head = [f"commit {short_sha(rng)}{short_sha(rng)}{short_sha(rng)}{short_sha(rng)[:3]}",
                f"Author: {who.title()} Dev <{who}@{n.org()}.dev>",
                f"Date:   {rng.choice(['Mon', 'Tue', 'Wed', 'Thu', 'Fri'])} Mar {rng.randint(1, 28)} {rng.randint(8, 19)}:{rng.randint(10, 59)}:00 2025 +0000",
                "", f"    {n.verb().title()} {' '.join(n.words(2)[1:])} {n.noun()}", ""]
        return "\n".join(head + [f"{st}\t{p}" for p, st in files])
    if fmt == "porcelain":
        return "\n".join({"M": " M", "A": "A ", "D": " D"}[st] + f" {p}" for p, st in files)
    raise ValueError(fmt)


def category(path: str) -> str:
    """Reference classifier used by the generator (the tests re-implement it independently)."""
    p = path.lower()
    segs = p.split("/")
    base = segs[-1]
    if p.startswith((".github/workflows/", ".circleci/", ".buildkite/")) or base in (
            ".gitlab-ci.yml", "jenkinsfile", "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml",
            ".drone.yml", ".woodpecker.yml"):
        return "ci"
    if segs[0] in ("tests", "spec", "test", "__tests__") or "__tests__" in segs or base.endswith(
            ("_test.go", ".test.ts", ".test.js", ".spec.js", ".spec.ts", "_spec.rb", "_test.rb")) or \
            (base.startswith("test_") and base.endswith(".py")) or "/src/test/" in "/" + p:
        return "test"
    if segs[0] in ("migrations", "alembic", "prisma") or "db" in segs[:-1] or "migrate" in segs or \
            "migration" in segs or base in ("schema.sql", "structure.sql") or base.endswith("_repository.py") or \
            p.startswith("internal/store/"):
        return "db"
    if base.endswith((".md", ".rst", ".adoc")) or segs[0] in ("docs", "doc", "guides"):
        return "docs"
    if base in ("dockerfile", "makefile", "package.json", "pyproject.toml", "docker-compose.yml", ".gitignore",
                "codeowners", ".editorconfig") or segs[0] == "config":
        return "other"
    return "src"


def make_files(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    k = rng.randint(1, 2 + int(size * 3)) if fmt == "diff" else rng.randint(2, 5 + int(size * 10))
    target = {"only_tests": "test", "db": "db", "ci": "ci", "docs": "docs"}[qid]
    others = [c for c in CATS if c != target]
    if qid == "only_tests":
        if want == "yes":
            cats = ["test"] * k
        else:
            cats = ["test"] * max(0, k - 1) + [rng.choice(["src", "src", "docs", "other", "db"])]
    else:
        cats = [rng.choice(others) for _ in range(k)]
        if want == "yes":
            cats[rng.randrange(k)] = target
    rng.shuffle(cats)
    paths, seen = [], set()
    for c in cats:
        for _ in range(20):
            p = path_of(c, rng, names, probe, hard=c == "src" and rng.random() < 0.35)
            if p not in seen and category(p) == c:
                break
        else:
            return None
        seen.add(p)
        paths.append(p)
    files = [(p, rng.choice("MMMMMAD") if category(p) not in ("other",) else "M") for p in paths]
    art = render(fmt, files, rng, names)
    got = [category(p) for p, _ in files]
    if qid == "only_tests":
        ans = all(c == "test" for c in got)
    else:
        ans = target in got
    return {}, art, "yes" if ans else "no"


FILES = Family(
    name="files",
    formats=["diff", "stat", "namestatus"],
    probe_formats=["porcelain"],
    questions={
        "only_tests": {
            "train": ["Does this diff only change test files?", "Are all the files changed here test files?",
                      "Is this a tests-only change?", "Does this change touch nothing but tests?"],
            "probe": ["Are these changes confined to test code?", "Is every file in this change a test or test fixture?"],
        },
        "db": {
            "train": ["Does this diff touch the database layer?",
                      "Does this change modify anything in the database layer (migrations, schema or data-access code)?",
                      "Are any database migration, schema or repository files changed?"],
            "probe": ["Do these changes involve the persistence layer (schema, migrations or data access)?",
                      "Is any database-related file part of this change?"],
        },
        "ci": {
            "train": ["Does this diff change CI configuration?", "Is any CI pipeline configuration modified in this change?",
                      "Does this change touch the continuous integration setup?"],
            "probe": ["Is the build pipeline definition for the CI server edited here?", "Do these changes modify the CI setup?"],
        },
        "docs": {
            "train": ["Does this diff modify any documentation?", "Are any documentation files changed here?",
                      "Does this change touch the docs?"],
            "probe": ["Do these changes include any documentation updates?",
                      "Is any README, guide or other documentation file edited?"],
        },
    },
    make=make_files,
)
