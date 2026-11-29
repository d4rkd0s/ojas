# SPDX-License-Identifier: CC0-1.0
"""Family `effect` (v1.2): second-order questions about a change, where the answer depends on code
or data that the change does not touch, plus their ambiguous versions.

Every question here has an answerable form (the dependent artifact is shown next to the change, and
the answer is computed from both) and an ambiguous form (the dependent artifact is left out, so the
answer is provably not in the input; label Ambiguous Input):
- report: a migration renames or drops column C of table T. Yes iff the shown report query reads
  T and names C. Hard negative: the report reads a different table that also has a column C.
- callers: a diff renames public function F. A `git grep -n -w F` run after the change is shown.
  Yes iff some hit is a call `F(` in a code file outside comments. Hits in docs, changelogs and
  comments are hard negatives.
- envvar: a config diff removes environment variable V. A `git grep -n PREFIX` run after the change
  is shown. Yes iff a code file still reads exactly V (another variable with the same prefix is a
  hard negative).
- flag: config files per environment. Yes iff the production file sets flag F to true. The staging
  file often disagrees (hard negative). Ambiguous Input when no production file is shown.
- peak: a PostgreSQL migration and table sizes. "Safe at peak traffic" is no iff some blocking
  operation (CREATE INDEX without CONCURRENTLY, ALTER COLUMN ... TYPE, ADD FOREIGN KEY without
  NOT VALID, VACUUM FULL) targets a large table (>= 2,000,000 rows or >= 5 GB); tables shown as
  small are <= 80,000 rows or <= 50 MB, so nothing sits near the line. Ambiguous Input when a
  blocking operation is present and no sizes are shown (with no blocking operation the migration
  is safe whatever the sizes, so those items are always answerable).
"""

from __future__ import annotations

import random

from .base import Names, case, file_diff, plural
from .base12 import Family12
from .code import Gen, make_module, src_path

# ------------------------------------------------------------------------------------------ report
COLSUF = ["id", "at", "status", "total", "count", "code", "amount", "name", "region", "score"]


def _cols(rng, n: Names, k: int) -> list[str]:
    out = []
    while len(out) < k:
        c = case([n.noun(), rng.choice(COLSUF)], "snake") if rng.random() < 0.7 else case([n.adj(), n.noun()], "snake")
        if c not in out:
            out.append(c)
    return out


def _migration(fmt, rng, n, table, col, new, drop, extra):
    """New-file diff of a migration that renames (or drops) table.col; `extra` = harmless ops."""
    num = rng.randint(2, 240)
    if fmt in ("postgres", "mysql"):
        q = "`" if fmt == "mysql" else ""
        ops = [f"ALTER TABLE {q}{table}{q} DROP COLUMN {q}{col}{q};" if drop else
               f"ALTER TABLE {q}{table}{q} RENAME COLUMN {q}{col}{q} TO {q}{new}{q};"]
        for t, c in extra:
            ops.insert(rng.randrange(len(ops) + 1), f"ALTER TABLE {q}{t}{q} ADD COLUMN {q}{c}{q} TEXT;" if rng.random() < 0.6 else
                       f"CREATE INDEX {q}ix_{t}_{c}{q} ON {q}{t}{q} ({q}{c}{q});")
        path = f"db/migrations/{num:03d}_{'drop' if drop else 'rename'}_{table}_{col}.sql"
        body = "\n".join(["BEGIN;", ""] + ops + ["", "COMMIT;"]) + "\n" if fmt == "postgres" else "\n".join(ops) + "\n"
    elif fmt == "alembic":
        ops = [f'    op.drop_column("{table}", "{col}")' if drop else f'    op.alter_column("{table}", "{col}", new_column_name="{new}")']
        for t, c in extra:
            ops.insert(rng.randrange(len(ops) + 1), f'    op.add_column("{t}", sa.Column("{c}", sa.Text(), nullable=True))')
        down = '    raise NotImplementedError("irreversible")' if drop else f'    op.alter_column("{table}", "{new}", new_column_name="{col}")'
        rev = "".join(rng.choice("0123456789abcdef") for _ in range(12))
        path = f"alembic/versions/{rev}_{'drop' if drop else 'rename'}_{col}.py"
        body = "\n".join([f'"""{"drop" if drop else "rename"} {table}.{col}"""', "import sqlalchemy as sa", "from alembic import op", "",
                          f'revision = "{rev}"', f'down_revision = "{"".join(rng.choice("0123456789abcdef") for _ in range(12))}"', "", "",
                          "def upgrade():"] + ops + ["", "", "def downgrade():", down]) + "\n"
    else:  # rails (probe)
        ops = [f"    remove_column :{table}, :{col}" if drop else f"    rename_column :{table}, :{col}, :{new}"]
        for t, c in extra:
            ops.insert(rng.randrange(len(ops) + 1), f"    add_column :{t}, :{c}, :string")
        cls = case(["drop" if drop else "rename", col, "on", table], "pascal")
        path = f"db/migrate/2025{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(100000, 235959)}_{case(['drop' if drop else 'rename', col], 'snake')}.rb"
        body = "\n".join([f"class {cls} < ActiveRecord::Migration[7.1]", "  def change"] + ops + ["  end", "end"]) + "\n"
    return file_diff(path, "", body, rng, new=True)


def _report_sql(rng, n, name, table, cols, use_col, probe):
    wcol = rng.choice(cols)
    sel = rng.sample(cols, min(len(cols), rng.randint(2, 4)))
    if use_col is not None:
        where = rng.random()
        if where < 0.6:
            sel[rng.randrange(len(sel))] = use_col
        elif where < 0.8:
            wcol = use_col
        else:
            sel.append(f"SUM({use_col}) AS {use_col}_sum")
    sel = list(dict.fromkeys(sel))
    lines = [f"-- {name.replace('_', ' ')} report", f"SELECT {', '.join(sel)}", f"FROM {table}",
             f"WHERE {wcol} IS NOT NULL", f"  AND created_at >= now() - interval '{rng.choice([7, 30, 90])} days'"]
    if any(s.startswith("SUM(") for s in sel):
        lines.append(f"GROUP BY {', '.join(s for s in sel if not s.startswith('SUM('))}")
    lines.append(f"ORDER BY {sel[0].split(' AS ')[-1]} DESC;")
    return "\n".join(lines)


def _report_scenario(rng, n, fmt, want, probe):
    table = plural(n.noun())
    cols = _cols(rng, n, rng.randint(4, 7))
    col = rng.choice(cols)
    new = col + "_" + rng.choice(["v2", "old", "legacy", "raw"]) if rng.random() < 0.5 else case([n.adj(), col], "snake")
    drop = rng.random() < 0.4
    others = [plural(n.noun()) for _ in range(2)]
    extra = [(rng.choice([table] + others), _cols(rng, n, 1)[0]) for _ in range(rng.choice([0, 0, 1, 2]))]
    extra = [(t, c) for t, c in extra if c != col and c != new]
    mig = _migration(fmt, rng, n, table, col, new, drop, extra)
    name = case([rng.choice(["weekly", "monthly", "daily", "quarterly"]), n.noun(), rng.choice(["summary", "totals", "revenue", "usage"])], "snake")
    rest = [c for c in cols if c != col]
    if want == "yes":
        sql = _report_sql(rng, n, name, table, rest, col, probe)
    elif rng.random() < 0.4:  # hard negative: same column name, different table
        u = rng.choice([o for o in others if o != table] or [plural(n.noun()) + "_archive"])
        sql = _report_sql(rng, n, name, u, _cols(rng, n, 3), col, probe)
        if u == table:
            return None
    else:
        sql = _report_sql(rng, n, name, table, rest, None, probe)
    if col in sql and want == "no" and f"FROM {table}\n" in sql:
        return None
    return {"R": name.replace("_", " ")}, mig, f"$ cat reports/{name}.sql\n{sql}"


# ------------------------------------------------------------------------------------------ callers
CALL = {
    "py": ["    {v} = {F}({a})", "    return {F}({a}, {b})", "        {F}({a})", "    {v} = [{F}(x) for x in {a}]"],
    "ts": ["  const {v} = await {F}({a});", "  return {F}({a}, {b});", "    {F}({a});"],
    "go": ["\t{v}, err := {pkg}.{F}(ctx, {a})", "\tif err := {pkg}.{F}({a}); err != nil {{", "\treturn {pkg}.{F}({a}, {b})"],
    "java": ["        var {v} = {cls}.{F}({a});", "        return {cls}.{F}({a}, {b});", "            {cls}.{F}({a});"],
}
COMMENT = {"py": "    # {F} was renamed; see the changelog", "ts": "  // previously {F}, kept for reference",
           "go": "\t// {F} is gone; use the new name", "java": "        // {F} was renamed in this release"}
CODE_EXT = {"py": "py", "ts": "ts", "go": "go", "java": "java"}


def _caller_path(rng, n, lang, probe):
    if lang == "java":
        return f"src/main/java/com/{n.org()}/{n.project()}/{case([n.noun(), rng.choice(['controller', 'job', 'handler'])], 'pascal')}.java"
    root = rng.choice(["lib", "pkg", "core"] if probe else ["src", "app", "internal", "services"])
    stem = case([n.noun(), rng.choice(["handler", "job", "view", "worker", "cli"])], "snake" if lang in ("py", "go") else "camel")
    return f"{root}/{n.noun()}/{stem}.{CODE_EXT[lang]}"


def _callers_scenario(rng, n, fmt, want, probe):
    lang = fmt
    g = Gen(lang, n, rng)
    m = make_module(g, rng.randint(1, 3))
    pub = [f for f in m.funcs if f.public]
    if not pub:
        return None
    f = rng.choice(pub)
    F = f.name
    G = g.fname(True)
    after = m.copy()
    after.find(F).name = G
    path = src_path(lang, n, probe, g)
    before_txt, after_txt = m.render(), after.render()
    if F in after_txt:
        return None
    pkg = path.rsplit("/", 2)[-2] if lang == "go" else None
    cls = getattr(g, "class_name", case([n.noun()], "pascal"))
    fill = lambda t: t.format(v=n.noun(), F=F, a=n.noun(), b=n.noun(), pkg=pkg, cls=cls)
    diffs = [file_diff(path, before_txt, after_txt, rng, context=2)]
    hits = []
    # callers updated inside the diff (now call G, so grep for F does not find them)
    for _ in range(rng.choice([0, 1, 1, 2])):
        cp = _caller_path(rng, n, lang, probe)
        line = fill(rng.choice(CALL[lang]))
        ctx = [fill("    log.info(\"{v}\")" if lang == "py" else "  // {v}" if lang == "ts" else "\t// {v}" if lang == "go" else "        // {v}")]
        diffs.append(file_diff(cp, "\n".join(ctx + [line]) + "\n", "\n".join(ctx + [line.replace(F + "(", G + "(")]) + "\n", rng, context=2))
    if want == "yes":
        for _ in range(rng.choice([1, 1, 2, 3])):
            hits.append((_caller_path(rng, n, lang, probe), fill(rng.choice(CALL[lang]))))
    if rng.random() < 0.6:  # hard negatives: mentions that are not calls
        kinds = ["doc", "changelog", "comment"]
        for k in rng.sample(kinds, rng.randint(1, 2)):
            if k == "doc":
                hits.append((f"docs/{n.noun()}.md", f"Call `{F}` with the {n.noun()} id to {n.verb()} it."))
            elif k == "changelog":
                hits.append(("CHANGELOG.md", f"- Renamed `{F}` to `{G}`."))
            else:
                hits.append((_caller_path(rng, n, lang, probe), fill(COMMENT[lang])))
    rng.shuffle(hits)
    grep = [f"$ git grep -n -w {F}"]
    grep += [f"{p}:{rng.randint(3, 400)}:{t}" for p, t in hits] or ["(no matches)"]
    return {"F": F}, "\n".join(diffs), "\n".join(grep)


# ------------------------------------------------------------------------------------------ envvar
SUFFIX = ["HOST", "URL", "PORT", "TIMEOUT", "TOKEN", "REGION", "BUCKET", "POOL_SIZE", "USER", "DSN"]
READ = {"py": ['    {x} = os.environ["{V}"]', '    {x} = os.getenv("{V}", "{d}")', '{X} = os.environ.get("{V}")'],
        "ts": ["  const {x} = process.env.{V};", "const {X} = process.env.{V} ?? '{d}';"],
        "go": ['\t{x} := os.Getenv("{V}")', '\tif v := os.Getenv("{V}"); v != "" {{']}


def _env_config(fmt, rng, n, vars_, drop):
    """(path, before, after) of a config file listing vars_, with `drop` removed after."""
    val = lambda v: {"HOST": "localhost", "URL": f"https://{n.noun()}.internal", "PORT": str(rng.randint(1000, 9999)),
                     "TIMEOUT": f"{rng.randint(1, 60)}s", "TOKEN": "changeme", "REGION": "eu-west-1", "BUCKET": f"{n.noun()}-files",
                     "POOL_SIZE": str(rng.randint(2, 40)), "USER": n.noun(), "DSN": f"postgres://{n.noun()}@db/{n.noun()}"}.get(
        v.split("_", 1)[1] if "_" in v else v, "x")
    vals = {v: val(v) for v in vars_}
    if fmt == "dotenv":
        path = rng.choice([".env.example", ".env.sample", "config/app.env"])
        mk = lambda vs: "\n".join(f"{v}={vals[v]}" for v in vs) + "\n"
    elif fmt == "compose":
        path = "docker-compose.yml"
        svc = n.noun()
        mk = lambda vs: "\n".join([f"services:", f"  {svc}:", f"    image: {n.org()}/{svc}:latest", "    environment:"] +
                                  [f"      - {v}={vals[v]}" for v in vs]) + "\n"
    elif fmt == "k8s":
        path = f"deploy/{n.noun()}-deployment.yaml"
        svc = n.noun()
        mk = lambda vs: "\n".join(["      containers:", f"        - name: {svc}", f"          image: {n.org()}/{svc}:1.4.2", "          env:"] +
                                  [x for v in vs for x in (f"            - name: {v}", f'              value: "{vals[v]}"')]) + "\n"
    else:  # systemd (probe)
        path = f"deploy/{n.noun()}.service"
        mk = lambda vs: "\n".join(["[Service]", f"ExecStart=/usr/local/bin/{n.noun()}"] + [f"Environment={v}={vals[v]}" for v in vs] +
                                  ["Restart=on-failure"]) + "\n"
    before = mk(vars_)
    after = mk([v for v in vars_ if v != drop])
    return path, before, after


def _envvar_scenario(rng, n, fmt, want, probe):
    prefix = n.noun().upper() + "_"
    vs = list(dict.fromkeys(prefix + s for s in rng.sample(SUFFIX, rng.randint(2, 4))))
    V = rng.choice(vs)
    lang = rng.choice(["py", "ts", "go"])
    path, b, a = _env_config(fmt, rng, n, vs, V)
    diff = file_diff(path, b, a, rng, context=3)
    hits = []
    ext = {"py": "py", "ts": "ts", "go": "go"}[lang]
    cpath = lambda: f"{rng.choice(['lib', 'core'] if probe else ['src', 'app', 'internal'])}/{n.noun()}/{case([n.noun(), 'settings' if lang == 'py' else 'config'], 'snake' if lang != 'ts' else 'camel')}.{ext}"
    fill = lambda t, v: t.format(x=n.noun(), X=n.noun().upper(), V=v, d="none")
    if want == "yes":
        hits.append((cpath(), fill(rng.choice(READ[lang]), V)))
    for v in vs:
        if v != V and rng.random() < 0.7:
            hits.append((cpath(), fill(rng.choice(READ[lang]), v)))
    for ln in a.splitlines():  # the config file itself still lists the other variables
        if prefix in ln and rng.random() < 0.5:
            hits.append((path, ln))
    if rng.random() < 0.4:  # hard negative: a mention in docs is not a read
        hits.append(("README.md", f"| `{V}` | {rng.choice(['optional', 'required'])} | {n.noun()} {n.noun()} setting |"))
    rng.shuffle(hits)
    grep = [f"$ git grep -n {prefix}"] + ([f"{p}:{rng.randint(2, 300)}:{t}" for p, t in hits] or ["(no matches)"])
    return {"V": V}, diff, "\n".join(grep)


# ------------------------------------------------------------------------------------------ flag
def _flag_files(fmt, rng, n, F, envs, values, others):
    """envs: env names; values[env] = bool for F; others: [(flag, {env: bool})]."""
    out = []
    for e in envs:
        flags = [(F, values[e])] + [(o, ov[e]) for o, ov in others]
        rng.shuffle(flags)
        b = lambda x: "true" if x else "false"
        if fmt == "yaml":
            path = f"config/{e}.yaml"
            body = "\n".join([f"log_level: {rng.choice(['info', 'debug', 'warn'])}", "features:"] + [f"  {k}: {b(v)}" for k, v in flags])
        elif fmt == "json":
            path = f"config/flags.{e}.json"
            body = "{\n" + ",\n".join(f'  "{k}": {b(v)}' for k, v in flags) + "\n}"
        elif fmt == "dotenv":
            path = f".env.{e}"
            body = "\n".join([f"APP_ENV={e}"] + [f"{k}={rng.choice([b(v), '1' if v else '0'])}" for k, v in flags])
        elif fmt == "properties":
            path = f"src/main/resources/application-{e}.properties"
            body = "\n".join([f"spring.profiles.active={e}"] + [f"{k}={b(v)}" for k, v in flags])
        else:  # toml
            path = f"config/{e}.toml"
            body = "\n".join([f'env = "{e}"', "", "[features]"] + [f"{k} = {b(v)}" for k, v in flags])
        out.append(f"$ cat {path}\n{body}")
    return out


def _flag_name(fmt, n):
    w = [n.adj(), n.noun()] if n.rng.random() < 0.5 else [n.verb(), n.noun()]
    if fmt == "dotenv":
        return "FEATURE_" + case(w, "upper")
    if fmt == "properties":
        return "feature." + case(w, "kebab") + ".enabled"
    return case(w, "snake")


def _flag_scenario(rng, n, fmt, want, probe):
    F = _flag_name(fmt, n)
    prod = rng.choice(["production", "prod"])
    nonprod = rng.sample(["staging", "development", "dev", "qa"], rng.choice([1, 1, 2]))
    envs = nonprod + [prod]
    vals = {e: rng.random() < 0.5 for e in nonprod}
    vals[prod] = want == "yes"
    if rng.random() < 0.5:  # hard negative: staging disagrees with production
        for e in nonprod:
            vals[e] = not vals[prod]
    others = []
    for _ in range(rng.choice([1, 2, 3])):
        o = _flag_name(fmt, n)
        if o != F:
            others.append((o, {e: rng.random() < 0.5 for e in envs}))
    seed = rng.random()
    files = _flag_files(fmt, random.Random(seed), n, F, envs, vals, others)
    order = list(range(len(envs)))
    rng.shuffle(order)
    twin = "\n\n".join(files[i] for i in order)
    amb = "\n\n".join(files[i] for i in order if envs[i] != prod)
    return {"F": F}, amb, twin


# ------------------------------------------------------------------------------------------ peak
def _peak_scenario(rng, n, fmt, want, probe, need_blocking):
    tables = list(dict.fromkeys(plural(n.noun()) for _ in range(rng.randint(2, 4))))
    big = {t: rng.random() < 0.5 for t in tables}
    ops = []  # (sql, table, blocking)
    for _ in range(rng.randint(1, 3)):
        t = rng.choice(tables)
        c = _cols(rng, n, 1)[0]
        kind = rng.choice(["index", "index_c", "type", "fk", "fk_nv", "add", "comment"])
        if kind == "index":
            ops.append((f"CREATE INDEX ix_{t}_{c} ON {t} ({c});", t, True))
        elif kind == "index_c":
            ops.append((f"CREATE INDEX CONCURRENTLY ix_{t}_{c} ON {t} ({c});", t, False))
        elif kind == "type":
            ops.append((f"ALTER TABLE {t} ALTER COLUMN {c} TYPE BIGINT;", t, True))
        elif kind == "fk":
            u = rng.choice(tables)
            ops.append((f"ALTER TABLE {t} ADD CONSTRAINT fk_{t}_{c} FOREIGN KEY ({c}) REFERENCES {u} (id);", t, True))
        elif kind == "fk_nv":
            u = rng.choice(tables)
            ops.append((f"ALTER TABLE {t} ADD CONSTRAINT fk_{t}_{c} FOREIGN KEY ({c}) REFERENCES {u} (id) NOT VALID;", t, False))
        elif kind == "add":
            ops.append((f"ALTER TABLE {t} ADD COLUMN {c} TEXT;", t, False))
        else:
            ops.append((f"COMMENT ON COLUMN {t}.{c} IS '{n.noun()} {n.noun()}';", t, False))
    blocking = [t for _, t, bl in ops if bl]
    if need_blocking and not blocking:
        return None
    # make the answer come out as wanted by choosing which tables are big
    if want == "no":
        if not blocking:
            return None
        big[rng.choice(blocking)] = True
    else:
        for t in blocking:
            big[t] = False
    unsafe = any(big[t] for t in blocking)
    if unsafe != (want == "no"):
        return None
    num = rng.randint(2, 240)
    conc = any("CONCURRENTLY" in s for s, _, _ in ops)
    body = ([] if conc else ["BEGIN;"]) + [s for s, _, _ in ops] + ([] if conc else ["COMMIT;"])
    mig = f"$ cat db/migrations/{num:03d}_{n.verb()}_{n.noun()}.sql\n" + "\n".join(body)
    extra = [plural(n.noun()) for _ in range(rng.choice([0, 1, 2]))]
    shown = list(dict.fromkeys(tables + extra))
    rows = {t: rng.randint(2_000_000, 900_000_000) if big.get(t) else rng.randint(120, 80_000) for t in shown}
    for t in shown:
        if t not in big:
            rows[t] = rng.choice([rng.randint(2_000_000, 900_000_000), rng.randint(120, 80_000)])
    rng.shuffle(shown)
    if fmt == "psql":
        def size(r):
            if r >= 2_000_000:
                return f"{max(5, r // 9_000_000 + 5)} GB"
            return f"{max(1, r // 2000)} MB" if r >= 4000 else f"{max(16, r // 4)} kB"
        lines = ["$ psql -c '\\dt+'", "                     List of relations", " Schema |       Name        | Type  | Owner |  Size   ",
                 "--------+-------------------+-------+-------+---------"]
        lines += [f" public | {t.ljust(17)} | table | app   | {size(rows[t]).rjust(7)} " for t in shown]
        lines.append(f"({len(shown)} rows)")
    elif fmt == "stats":
        lines = ["$ psql -c 'SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY 1'",
                 "      relname      | n_live_tup ", "-------------------+------------"]
        lines += [f" {t.ljust(17)} | {str(rows[t]).rjust(10)}" for t in sorted(shown)]
        lines.append(f"({len(shown)} rows)")
    else:  # note (probe): sizes in the change description
        lines = ["Table sizes (approximate row counts, from last night's snapshot):"] + \
                [f"- {t}: {rows[t]:,} rows" for t in shown]
    return mig, "\n".join(lines), unsafe


# ------------------------------------------------------------------------------------------ makers
def make_effect(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    r = _scenario(rng, names, fmt, qid, want, probe, single=True)
    if r is None:
        return None
    slots, _, twin, ans = r
    return slots, twin, ans


def pair_effect(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    return _scenario(rng, names, fmt, qid, want, probe, single=False)


def _scenario(rng, n, fmt, qid, want, probe, single):
    """-> (slots, ambiguous artifact, answerable artifact, answer of the answerable one)."""
    if qid == "report":
        r = _report_scenario(rng, n, fmt, want, probe)
        if r is None:
            return None
        slots, mig, rep = r
        return slots, mig, mig + "\n\n" + rep, want
    if qid == "callers":
        r = _callers_scenario(rng, n, fmt, want, probe)
        if r is None:
            return None
        slots, diff, grep = r
        return slots, diff, diff + "\n\n" + grep, want
    if qid == "envvar":
        slots, diff, grep = _envvar_scenario(rng, n, fmt, want, probe)
        return slots, diff, diff + "\n\n" + grep, want
    if qid == "flag":
        slots, amb, twin = _flag_scenario(rng, n, fmt, want, probe)
        return slots, amb, twin, want
    if qid == "peak":
        r = _peak_scenario(rng, n, fmt, want, probe, need_blocking=not single)
        if r is None:
            return None
        mig, sizes, unsafe = r
        return {}, mig, mig + "\n\n" + sizes, "no" if unsafe else "yes"
    raise ValueError(qid)


EFFECT = Family12(
    name="effect",
    formats=["postgres", "alembic", "mysql", "py", "ts", "go", "dotenv", "compose", "k8s", "yaml", "json", "psql", "stats"],
    probe_formats=["rails", "java", "systemd", "properties", "toml", "note"],
    questions={
        "report": {"train": ["Will this change break the {R} report?", "Does the {R} report stop working after this migration?",
                             "Will the {R} report query fail once this migration runs?"],
                   "probe": ["Is the {R} report affected by this schema change?", "Would the {R} report error out after this lands?"]},
        "callers": {"train": ["Does any code in this repository still call {F} after this change?",
                              "Will this rename leave a call to the old name {F} somewhere in the repository?",
                              "Is {F} still called anywhere after this diff?"],
                    "probe": ["After this change, does anything in the repository still invoke {F}?",
                              "Are there remaining callers of {F} once this lands?"]},
        "envvar": {"train": ["After this change, does any code still read the {V} variable?",
                             "Is {V} still read somewhere in the code after it is removed here?",
                             "Will some code still look up {V} after this change?"],
                   "probe": ["Does anything in the codebase still depend on {V} once this lands?",
                             "Is there code that keeps reading {V} after this removal?"]},
        "flag": {"train": ["Is the {F} flag enabled in production?", "Is {F} turned on in the production config?",
                           "Will {F} be on in production?"],
                 "probe": ["Does production run with {F} switched on?", "Is {F} active for the production environment?"]},
        "peak": {"train": ["Is this migration safe to run during peak traffic?",
                           "Can this migration run at peak traffic without long table locks?",
                           "Is it safe to apply this migration while traffic is at its peak?"],
                 "probe": ["Would running this migration at the busiest hour be safe?",
                           "Can this be applied during peak load without blocking writes for long?"]},
    },
    make=make_effect,
    qformats={"report": ["postgres", "alembic", "mysql"], "callers": ["py", "ts", "go"], "envvar": ["dotenv", "compose", "k8s"],
              "flag": ["yaml", "json", "dotenv"], "peak": ["psql", "stats"]},
    probe_qformats={"report": ["rails"], "callers": ["java"], "envvar": ["systemd"], "flag": ["properties", "toml"], "peak": ["note"]},
    pair=pair_effect,
    amb_qids={"report", "callers", "envvar", "flag", "peak"},
    amb_share=0.20,
)
