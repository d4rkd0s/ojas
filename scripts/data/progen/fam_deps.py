# SPDX-License-Identifier: CC0-1.0
"""Family `deps`: dependency manifests and their diffs (requirements.txt, package.json, go.mod,
Cargo.toml; probe: Gemfile, Poetry pyproject.toml).

A manifest is a list of (name, version spec, group). Answers are computed from the lists:
- pin_exact (single manifest): yes iff the named package's spec selects exactly one version under that
  ecosystem's rules ("==1.2.3" pip, "1.2.3" npm and Poetry, "=1.2.3" Cargo, "'1.2.3'" Gemfile). A bare
  "1.2.3" in Cargo.toml is a caret range, so it is NOT exact (deliberate hard negative);
- major_bump (diff): yes iff the named package's major version goes up (versions >= 1.0 only);
- add_dep / rm_dep (diff): yes iff some package name appears / disappears.
"""

from __future__ import annotations

import random

from .base import Family, Names, file_diff

PKGS = {
    "py": {"A": ("requests flask django numpy pandas sqlalchemy pydantic celery redis boto3 click jinja2 httpx fastapi "
                 "uvicorn pytest black mypy attrs pyyaml").split(),
           "B": ("scipy matplotlib aiohttp tornado marshmallow alembic psycopg2-binary gunicorn lxml pillow rich typer "
                 "structlog tenacity orjson arrow").split()},
    "npm": {"A": "lodash express react axios moment chalk commander dotenv jest typescript webpack eslint prettier uuid yargs zod".split(),
            "B": "vue koa fastify dayjs pino rxjs immer redux mocha rollup vite esbuild nanoid ajv".split()},
    "cargo": {"A": "serde tokio reqwest clap anyhow thiserror rand regex log chrono serde_json env_logger".split(),
              "B": "hyper axum tracing rayon itertools once_cell bytes futures sqlx uuid".split()},
    "go": {"A": ["github.com/gin-gonic/gin", "github.com/spf13/cobra", "github.com/stretchr/testify", "golang.org/x/sync",
                 "github.com/google/uuid", "github.com/sirupsen/logrus", "go.uber.org/zap", "github.com/redis/go-redis/v9",
                 "github.com/jackc/pgx/v5", "google.golang.org/grpc"],
           "B": ["github.com/labstack/echo/v4", "github.com/rs/zerolog", "github.com/spf13/viper", "golang.org/x/text",
                 "github.com/gorilla/mux", "go.etcd.io/bbolt", "github.com/pkg/errors"]},
    "gem": {"A": [], "B": "rails puma sidekiq devise pg rspec-rails nokogiri rack faraday pundit bootsnap rubocop".split()},
}
ECO = {"requirements": "py", "poetry": "py", "packagejson": "npm", "cargo": "cargo", "gomod": "go", "gemfile": "gem"}
FILE = {"requirements": "requirements.txt", "poetry": "pyproject.toml", "packagejson": "package.json",
        "cargo": "Cargo.toml", "gomod": "go.mod", "gemfile": "Gemfile"}
SPECS = {  # spec kinds per format; first is the exact one
    "requirements": ["exact", "ge", "compat", "range", "none"],
    "packagejson": ["exact", "caret", "tilde", "ge"],
    "cargo": ["exact", "bare", "tilde", "range"],
    "gomod": ["exact"],
    "gemfile": ["exact", "pessimistic", "ge", "none"],
    "poetry": ["exact", "caret", "tilde", "range"],
}


def spec_str(fmt: str, kind: str, v: tuple[int, int, int]) -> str:
    M, m, p = v
    full, short = f"{M}.{m}.{p}", f"{M}.{m}"
    if fmt == "requirements":
        return {"exact": f"=={full}", "ge": f">={short}", "compat": f"~={full}", "range": f">={short},<{M + 1}",
                "none": ""}[kind]
    if fmt == "packagejson":
        return {"exact": full, "caret": f"^{full}", "tilde": f"~{full}", "ge": f">={full}"}[kind]
    if fmt == "cargo":
        return {"exact": f"={full}", "bare": full if p else short, "tilde": f"~{short}", "range": f">={short}, <{M + 1}"}[kind]
    if fmt == "gomod":
        return f"v{full}"
    if fmt == "gemfile":
        return {"exact": full, "pessimistic": f"~> {short}", "ge": f">= {short}", "none": ""}[kind]
    if fmt == "poetry":
        return {"exact": full, "caret": f"^{short}", "tilde": f"~{full}", "range": f">={short},<{M + 1}.0"}[kind]
    raise ValueError(fmt)


def render(fmt: str, deps: list[dict], rng: random.Random, n: Names, meta: dict) -> str:
    main = [d for d in deps if d["group"] == "main"]
    dev = [d for d in deps if d["group"] == "dev"]
    if fmt == "requirements":
        out = []
        if meta["header"]:
            out.append("# runtime dependencies")
        for d in deps:
            out.append(d["name"] + spec_str(fmt, d["kind"], d["v"]) + (f"  # {d['note']}" if d.get("note") else ""))
        return "\n".join(out) + "\n"
    if fmt == "packagejson":
        def block(ds):
            return [f'    "{d["name"]}": "{spec_str(fmt, d["kind"], d["v"])}"' + ("," if i < len(ds) - 1 else "") for i, d in enumerate(ds)]
        out = ["{", f'  "name": "{meta["proj"]}",', f'  "version": "{meta["ver"]}",', '  "private": true,',
               '  "scripts": {', '    "test": "jest",', '    "build": "tsc -p ."', "  },"]
        out += ['  "dependencies": {'] + block(main) + (["  },"] if dev else ["  }"])
        if dev:
            out += ['  "devDependencies": {'] + block(dev) + ["  }"]
        return "\n".join(out + ["}"]) + "\n"
    if fmt == "cargo":
        def line(d):
            s = spec_str(fmt, d["kind"], d["v"])
            if d.get("features"):
                return f'{d["name"]} = {{ version = "{s}", features = ["{d["features"]}"] }}'
            return f'{d["name"]} = "{s}"'
        out = ["[package]", f'name = "{meta["proj"]}"', f'version = "{meta["ver"]}"', 'edition = "2021"', "", "[dependencies]"]
        out += [line(d) for d in main]
        if dev:
            out += ["", "[dev-dependencies]"] + [line(d) for d in dev]
        return "\n".join(out) + "\n"
    if fmt == "gomod":
        out = [f"module github.com/{meta['org']}/{meta['proj']}", "", f"go 1.{rng.choice([21, 22, 23])}", "", "require ("]
        for d in deps:
            out.append(f"\t{d['name']} {spec_str(fmt, d['kind'], d['v'])}" + (" // indirect" if d["group"] == "dev" else ""))
        return "\n".join(out + [")"]) + "\n"
    if fmt == "gemfile":
        def line(d, ind=""):
            s = spec_str(fmt, d["kind"], d["v"])
            return f"{ind}gem '{d['name']}'" + (f", '{s}'" if s else "")
        out = ["source 'https://rubygems.org'", "", f"ruby '3.{rng.choice([1, 2, 3])}.{rng.randint(0, 4)}'", ""]
        out += [line(d) for d in main]
        if dev:
            out += ["", "group :development, :test do"] + [line(d, "  ") for d in dev] + ["end"]
        return "\n".join(out) + "\n"
    if fmt == "poetry":
        out = ["[tool.poetry]", f'name = "{meta["proj"]}"', f'version = "{meta["ver"]}"', "",
               "[tool.poetry.dependencies]", 'python = "^3.11"']
        out += [f'{d["name"]} = "{spec_str(fmt, d["kind"], d["v"])}"' for d in main]
        if dev:
            out += ["", "[tool.poetry.group.dev.dependencies]"] + [f'{d["name"]} = "{spec_str(fmt, d["kind"], d["v"])}"' for d in dev]
        return "\n".join(out) + "\n"
    raise ValueError(fmt)


def _ver(rng, allow_zero=True):
    M = rng.choice([0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 10, 12, 18, 22]) if allow_zero else rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 18])
    return (M, rng.randint(0, 30), rng.randint(0, 12))


def make_deps(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    eco = ECO[fmt]
    pool = PKGS[eco][names.pool] or PKGS[eco]["B"]
    k = min(len(pool) - 2, rng.randint(2, 4 + int(size * 9)))
    picked = rng.sample(pool, k + 2)
    spare = picked[k:]
    kinds = SPECS[fmt]
    deps = []
    for nm in picked[:k]:
        d = {"name": nm, "kind": rng.choice(kinds), "v": _ver(rng, allow_zero=qid != "major_bump"),
             "group": "dev" if rng.random() < 0.25 and fmt != "requirements" else "main"}
        if fmt == "cargo" and rng.random() < 0.2:
            d["features"] = rng.choice(["derive", "full", "json", "std"])
        if fmt == "requirements" and rng.random() < 0.1:
            d["note"] = rng.choice(["pinned for CI", "see issue 12", "security"])
        deps.append(d)
    if fmt == "gomod":  # module paths ending in /vN must carry major version N
        for d in deps:
            tail = d["name"].rsplit("/", 1)[-1]
            if tail[:1] == "v" and tail[1:].isdigit():
                d["v"] = (int(tail[1:]),) + d["v"][1:]
            elif d["v"][0] > 1:
                d["v"] = (rng.choice([0, 1]),) + d["v"][1:]
    meta = {"proj": names.project(), "ver": f"{rng.randint(0, 3)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
            "org": names.org(), "header": rng.random() < 0.3}
    target = rng.choice(deps)
    slots = {"P": target["name"]}

    if qid == "pin_exact":
        target["kind"] = "exact" if want == "yes" else rng.choice(kinds[1:])
        if fmt == "cargo" and want == "no" and rng.random() < 0.5:
            target["kind"] = "bare"  # caret by default
        art = render(fmt, deps, rng, names, meta)
        return slots, f"{FILE[fmt]}:\n\n{art}" if rng.random() < 0.5 else art, \
            "yes" if target["kind"] == "exact" else "no"

    after = [dict(d) for d in deps]
    t2 = next(d for d in after if d["name"] == target["name"])

    def bump(d, major: bool):
        M, m, p = d["v"]
        d["v"] = (M + rng.choice([1, 1, 2]), rng.randint(0, 3), 0) if major else (
            (M, m + rng.randint(1, 4), 0) if rng.random() < 0.6 else (M, m, p + rng.randint(1, 3)))

    if qid == "major_bump":
        for d in (target, t2):
            if d["v"][0] == 0:
                d["v"] = (1,) + d["v"][1:]
        if fmt == "gomod":
            return None
        if want == "yes":
            bump(t2, True)
        else:
            sc = rng.choice(["minor", "minor", "other_major", "other_major"])
            if sc == "minor":
                bump(t2, False)
            others = [d for d in after if d is not t2]
            if sc == "other_major" and others:
                o = rng.choice(others)
                if o["v"][0] == 0:
                    o["v"] = (1, 0, 0)
                    next(d for d in deps if d["name"] == o["name"])["v"] = (1, 0, 0)
                bump(o, True)
            elif sc == "other_major":
                bump(t2, False)
        if t2["kind"] == "none":
            t2["kind"] = kinds[0]
            target["kind"] = kinds[0]
        if rng.random() < 0.3:
            for o in rng.sample(after, min(2, len(after))):
                if o is not t2 and o["kind"] != "none":
                    bump(o, False)
    elif qid == "add_dep":
        if want == "yes":
            nd = {"name": spare[0], "kind": rng.choice(kinds), "v": _ver(rng), "group": rng.choice(["main", "main", "dev"]) if fmt != "requirements" else "main"}
            after.insert(rng.randrange(len(after) + 1), nd)
        else:
            sc = rng.choice(["bump", "bump", "remove"])
            if sc == "remove" and len(after) > 2:
                after.remove(t2)
            else:
                bump(t2, rng.random() < 0.4 and fmt != "gomod")
                if t2["kind"] == "none":
                    t2["kind"] = kinds[0]
        if rng.random() < 0.3:
            bump(rng.choice(after), False)
    elif qid == "rm_dep":
        if want == "yes":
            after.remove(t2)
        else:
            sc = rng.choice(["bump", "add", "add"])
            if sc == "add":
                nd = {"name": spare[0], "kind": rng.choice(kinds), "v": _ver(rng), "group": "main"}
                after.insert(rng.randrange(len(after) + 1), nd)
            else:
                bump(t2, rng.random() < 0.4 and fmt != "gomod")
                if t2["kind"] == "none":
                    t2["kind"] = kinds[0]
    before_txt = render(fmt, deps, random.Random(1), names, meta)
    after_txt = render(fmt, after, random.Random(1), names, meta)
    if before_txt == after_txt:
        return None
    art = file_diff(FILE[fmt], before_txt, after_txt, rng, context=rng.choice([2, 3, 3, 5]))
    bn = {d["name"]: d for d in deps}
    an = {d["name"]: d for d in after}
    if qid == "major_bump":
        ans = an[target["name"]]["v"][0] > bn[target["name"]]["v"][0]
    elif qid == "add_dep":
        ans = bool(set(an) - set(bn))
    else:
        ans = bool(set(bn) - set(an))
    return slots, art, "yes" if ans else "no"


DEPS = Family(
    name="deps",
    formats=["requirements", "packagejson", "gomod", "cargo"],
    probe_formats=["gemfile", "poetry"],
    qformats={"pin_exact": ["requirements", "packagejson", "cargo"], "major_bump": ["requirements", "packagejson", "cargo"]},
    questions={
        "pin_exact": {
            "train": ["Is {P} pinned to an exact version?", "Is {P} locked to one exact version in this manifest?",
                      "Does this file pin {P} to a single exact version?", "Is the version of {P} fixed exactly (not a range)?"],
            "probe": ["Would installing from this manifest always pick the same single version of {P}?",
                      "Is {P} constrained to precisely one release here?"],
        },
        "major_bump": {
            "train": ["Does this diff bump {P} to a new major version?", "Is {P} upgraded across a major version here?",
                      "Does this change move {P} to a higher major version?"],
            "probe": ["After this change, does {P} require a newer major release than before?",
                      "Is this a major-version upgrade of {P}?"],
        },
        "add_dep": {
            "train": ["Does this diff add a new dependency?", "Is a new package added to the dependencies here?",
                      "Does this change introduce a dependency that was not there before?"],
            "probe": ["Does the project depend on any additional package after this change?",
                      "Is any library newly required by this change?"],
        },
        "rm_dep": {
            "train": ["Does this diff remove a dependency?", "Is any package removed from the dependencies here?",
                      "Does this change drop a dependency?"],
            "probe": ["Does the project stop depending on some package after this change?",
                      "Is any library no longer required after this change?"],
        },
    },
    make=make_deps,
)
