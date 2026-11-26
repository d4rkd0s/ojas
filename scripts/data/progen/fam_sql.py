# SPDX-License-Identifier: CC0-1.0
"""Family `sql`: schema migrations (PostgreSQL, MySQL, Alembic; probe: Rails, T-SQL).

A migration is a list of operations; the answer is computed from the operations:
- destructive: yes iff it drops a column or a table or truncates a table (data is lost);
- drop_col: yes iff it drops a column (DROP INDEX / DROP DEFAULT / DROP NOT NULL / DROP CONSTRAINT do not);
- fail_rows: yes iff it adds a NOT NULL column without a default or sets NOT NULL on an existing column
  (PostgreSQL / Alembic-on-PostgreSQL / Rails / T-SQL semantics; MySQL is not used for this question
  because MySQL fills implicit defaults on ADD COLUMN).
Items for a question only contain operations whose effect on that question is clear-cut (no renames
for "destructive", no DROP TABLE for "drop a column", no UNIQUE index for "fail on existing rows").
Comments that talk about dropping a column later are deliberate hard negatives.
"""

from __future__ import annotations

import random

from .base import Family, Names, case

YES_OPS = {"destructive": ["drop_col", "drop_table", "truncate"], "drop_col": ["drop_col"],
           "fail_rows": ["add_strict", "set_not_null"]}
NO_OPS = {
    "destructive": ["add_null", "add_default", "add_strict", "create_index", "create_table", "set_default", "comment"],
    "drop_col": ["drop_index", "drop_default", "drop_not_null", "drop_constraint", "add_null", "add_default",
                 "add_strict", "create_index", "rename_col", "create_table", "set_not_null", "comment"],
    "fail_rows": ["add_null", "add_default", "create_index", "create_table", "drop_index", "rename_col",
                  "drop_not_null", "drop_default", "set_default", "comment"],
}

TYPES = {  # (type, default literal) per dialect, index-aligned: text, int, bigint, bool, timestamp, numeric
    "postgres": [("TEXT", "''"), ("INTEGER", "0"), ("BIGINT", "0"), ("BOOLEAN", "false"), ("TIMESTAMPTZ", "now()"),
                 ("NUMERIC(12,2)", "0"), ("VARCHAR(64)", "'unknown'")],
    "mysql": [("TEXT", None), ("INT", "0"), ("BIGINT", "0"), ("TINYINT(1)", "0"), ("DATETIME", "CURRENT_TIMESTAMP"),
              ("DECIMAL(12,2)", "0.00"), ("VARCHAR(64)", "'unknown'")],
    "alembic": [("sa.Text()", "''"), ("sa.Integer()", "'0'"), ("sa.BigInteger()", "'0'"), ("sa.Boolean()", "sa.false()"),
                ("sa.DateTime(timezone=True)", "sa.func.now()"), ("sa.Numeric(12, 2)", "'0'"),
                ("sa.String(length=64)", "'unknown'")],
    "rails": [(":text", '""'), (":integer", "0"), (":bigint", "0"), (":boolean", "false"), (":datetime", "-> { \"now()\" }"),
              (":decimal", "0"), (":string", '"unknown"')],
    "tsql": [("NVARCHAR(MAX)", "N''"), ("INT", "0"), ("BIGINT", "0"), ("BIT", "0"), ("DATETIME2", "SYSUTCDATETIME()"),
             ("DECIMAL(12,2)", "0"), ("NVARCHAR(64)", "N'unknown'")],
}


def _op(rng: random.Random, n: Names, kind: str, dialect: str, tables: list[str]) -> dict:
    t = rng.choice(tables)
    col = case([n.adj(), n.noun()] if rng.random() < 0.5 else [n.noun(), rng.choice(["id", "at", "count", "code", "status"])], "snake")
    ti = rng.randrange(len(TYPES[dialect]))
    typ, dflt = TYPES[dialect][ti]
    if kind == "add_default" and dflt is None:
        typ, dflt = TYPES[dialect][1]
    return {"kind": kind, "table": t, "col": col, "type": typ, "default": dflt, "new": col + "_" + rng.choice(["v2", "old", "ref", "raw"]),
            "index": f"ix_{t}_{col}", "constraint": f"fk_{t}_{n.noun()}", "other": n.noun(),
            "concurrently": rng.random() < 0.4}


def render_op(o: dict, d: str, rng: random.Random, n: Names) -> str:
    k, t, c, typ, df = o["kind"], o["table"], o["col"], o["type"], o["default"]
    if k == "comment":
        return rng.choice([f"drop column {c} from {t} in a follow-up once nothing reads it",
                           f"{c} becomes NOT NULL after the backfill job has run",
                           f"keep {t}.{c}; dropping it is tracked separately",
                           f"the old {c} column will be removed in a later release"])
    if d in ("postgres", "mysql"):
        q = "`" if d == "mysql" else ""
        T, C = f"{q}{t}{q}", f"{q}{c}{q}"
        if k == "add_null":
            return f"ALTER TABLE {T} ADD COLUMN {C} {typ}" + (" NULL" if d == "mysql" else "") + ";"
        if k == "add_default":
            return f"ALTER TABLE {T} ADD COLUMN {C} {typ} NOT NULL DEFAULT {df};"
        if k == "add_strict":
            return f"ALTER TABLE {T} ADD COLUMN {C} {typ} NOT NULL;"
        if k == "drop_col":
            return f"ALTER TABLE {T} DROP COLUMN " + ("IF EXISTS " if rng.random() < 0.3 and d == "postgres" else "") + f"{C};"
        if k == "drop_table":
            return "DROP TABLE " + ("IF EXISTS " if rng.random() < 0.5 else "") + f"{T}" + (" CASCADE" if d == "postgres" and rng.random() < 0.3 else "") + ";"
        if k == "truncate":
            return f"TRUNCATE TABLE {T};"
        if k == "rename_col":
            return f"ALTER TABLE {T} RENAME COLUMN {C} TO {q}{o['new']}{q};"
        if k == "create_index":
            cc = "CONCURRENTLY " if o["concurrently"] and d == "postgres" else ""
            return f"CREATE INDEX {cc}{o['index']} ON {T} ({C});"
        if k == "drop_index":
            if d == "mysql":
                return f"DROP INDEX {o['index']} ON {T};"
            return "DROP INDEX " + ("CONCURRENTLY " if o["concurrently"] else "") + f"IF EXISTS {o['index']};"
        if k == "create_table":
            return (f"CREATE TABLE {q}{o['other']}_{t}{q} (\n    id BIGINT PRIMARY KEY,\n    {t}_id BIGINT NOT NULL,\n"
                    f"    {c} {typ}\n);")
        if k == "set_not_null":
            return f"ALTER TABLE {T} MODIFY {C} {typ} NOT NULL;" if d == "mysql" else f"ALTER TABLE {T} ALTER COLUMN {C} SET NOT NULL;"
        if k == "drop_not_null":
            return f"ALTER TABLE {T} MODIFY {C} {typ} NULL;" if d == "mysql" else f"ALTER TABLE {T} ALTER COLUMN {C} DROP NOT NULL;"
        if k == "drop_default":
            return f"ALTER TABLE {T} ALTER COLUMN {C} DROP DEFAULT;"
        if k == "set_default":
            return f"ALTER TABLE {T} ALTER COLUMN {C} SET DEFAULT {df or '0'};"
        if k == "drop_constraint":
            return f"ALTER TABLE {T} DROP FOREIGN KEY {o['constraint']};" if d == "mysql" else f"ALTER TABLE {T} DROP CONSTRAINT {o['constraint']};"
    if d == "alembic":
        if k == "add_null":
            return f"op.add_column('{t}', sa.Column('{c}', {typ}, nullable=True))"
        if k == "add_default":
            return f"op.add_column('{t}', sa.Column('{c}', {typ}, nullable=False, server_default={df}))"
        if k == "add_strict":
            return f"op.add_column('{t}', sa.Column('{c}', {typ}, nullable=False))"
        if k == "drop_col":
            return f"op.drop_column('{t}', '{c}')"
        if k == "drop_table":
            return f"op.drop_table('{t}')"
        if k == "truncate":
            return f"op.execute('TRUNCATE TABLE {t}')"
        if k == "rename_col":
            return f"op.alter_column('{t}', '{c}', new_column_name='{o['new']}')"
        if k == "create_index":
            return f"op.create_index('{o['index']}', '{t}', ['{c}'], unique=False)"
        if k == "drop_index":
            return f"op.drop_index('{o['index']}', table_name='{t}')"
        if k == "create_table":
            return (f"op.create_table(\n    '{o['other']}_{t}',\n    sa.Column('id', sa.BigInteger(), primary_key=True),\n"
                    f"    sa.Column('{c}', {typ}, nullable=True),\n)")
        if k == "set_not_null":
            return f"op.alter_column('{t}', '{c}', existing_type={typ}, nullable=False)"
        if k == "drop_not_null":
            return f"op.alter_column('{t}', '{c}', existing_type={typ}, nullable=True)"
        if k == "drop_default":
            return f"op.alter_column('{t}', '{c}', server_default=None)"
        if k == "set_default":
            return f"op.alter_column('{t}', '{c}', server_default={df})"
        if k == "drop_constraint":
            return f"op.drop_constraint('{o['constraint']}', '{t}', type_='foreignkey')"
    if d == "rails":
        if k == "add_null":
            return f"add_column :{t}, :{c}, {typ}"
        if k == "add_default":
            return f"add_column :{t}, :{c}, {typ}, null: false, default: {df}"
        if k == "add_strict":
            return f"add_column :{t}, :{c}, {typ}, null: false"
        if k == "drop_col":
            return f"remove_column :{t}, :{c}, {typ}"
        if k == "drop_table":
            return f"drop_table :{t}"
        if k == "truncate":
            return f'execute "TRUNCATE TABLE {t}"'
        if k == "rename_col":
            return f"rename_column :{t}, :{c}, :{o['new']}"
        if k == "create_index":
            return f"add_index :{t}, :{c}" + (", algorithm: :concurrently" if o["concurrently"] else "")
        if k == "drop_index":
            return f"remove_index :{t}, :{c}"
        if k == "create_table":
            return f"create_table :{o['other']}_{t} do |t|\n  t.references :{t}, null: false\n  t.{typ[1:]} :{c}\n  t.timestamps\nend"
        if k == "set_not_null":
            return f"change_column_null :{t}, :{c}, false"
        if k == "drop_not_null":
            return f"change_column_null :{t}, :{c}, true"
        if k == "drop_default":
            return f"change_column_default :{t}, :{c}, from: {df}, to: nil"
        if k == "set_default":
            return f"change_column_default :{t}, :{c}, from: nil, to: {df}"
        if k == "drop_constraint":
            return f"remove_foreign_key :{t}, :{o['other']}"
    if d == "tsql":
        T = f"dbo.{t}"
        if k == "add_null":
            return f"ALTER TABLE {T} ADD {c} {typ} NULL;"
        if k == "add_default":
            return f"ALTER TABLE {T} ADD {c} {typ} NOT NULL CONSTRAINT DF_{t}_{c} DEFAULT {df};"
        if k == "add_strict":
            return f"ALTER TABLE {T} ADD {c} {typ} NOT NULL;"
        if k == "drop_col":
            return f"ALTER TABLE {T} DROP COLUMN {c};"
        if k == "drop_table":
            return f"DROP TABLE {T};"
        if k == "truncate":
            return f"TRUNCATE TABLE {T};"
        if k == "rename_col":
            return f"EXEC sp_rename '{T}.{c}', '{o['new']}', 'COLUMN';"
        if k == "create_index":
            return f"CREATE NONCLUSTERED INDEX IX_{t}_{c} ON {T} ({c});"
        if k == "drop_index":
            return f"DROP INDEX IX_{t}_{c} ON {T};"
        if k == "create_table":
            return f"CREATE TABLE dbo.{o['other']}_{t} (\n    id BIGINT NOT NULL PRIMARY KEY,\n    {c} {typ} NULL\n);"
        if k == "set_not_null":
            return f"ALTER TABLE {T} ALTER COLUMN {c} {typ} NOT NULL;"
        if k == "drop_not_null":
            return f"ALTER TABLE {T} ALTER COLUMN {c} {typ} NULL;"
        if k == "drop_default":
            return f"ALTER TABLE {T} DROP CONSTRAINT DF_{t}_{c};"
        if k == "set_default":
            return f"ALTER TABLE {T} ADD CONSTRAINT DF_{t}_{c} DEFAULT {df} FOR {c};"
        if k == "drop_constraint":
            return f"ALTER TABLE {T} DROP CONSTRAINT FK_{t}_{o['other']};"
    raise ValueError((k, d))


def render(d: str, ops: list[dict], rng: random.Random, n: Names) -> str:
    stmts = [(o["kind"] == "comment", render_op(o, d, rng, n)) for o in ops]
    name = "_".join(n.words(3))
    if d in ("postgres", "mysql", "tsql"):
        head = [f"-- Migration: {rng.randint(1, 400):04d}_{name}", f"-- Created: 2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"]
        body = []
        for is_c, s in stmts:
            body.append(f"-- {s}" if is_c else s)
            if d == "tsql" and not is_c:
                body.append("GO")
        tx = d == "postgres" and rng.random() < 0.5 and not any(o.get("concurrently") and o["kind"] in ("create_index", "drop_index") for o in ops)
        if tx:
            body = ["BEGIN;", ""] + body + ["", "COMMIT;"]
        if d == "postgres" and rng.random() < 0.3:
            head.append(f"SET lock_timeout = '{rng.choice([2, 5, 10])}s';")
        return "\n".join(head + [""] + body)
    if d == "alembic":
        rev, down = "".join(rng.choice("0123456789abcdef") for _ in range(12)), "".join(rng.choice("0123456789abcdef") for _ in range(12))
        lines = [f'"""{name.replace("_", " ")}', "", f"Revision ID: {rev}", f"Revises: {down}",
                 f"Create Date: 2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00", '"""',
                 "from alembic import op", "import sqlalchemy as sa", "", f"revision = '{rev}'", f"down_revision = '{down}'", "", "",
                 "def upgrade() -> None:"]
        for is_c, s in stmts:
            for ln in (f"# {s}" if is_c else s).split("\n"):
                lines.append("    " + ln)
        lines += ["", "", "def downgrade() -> None:", "    " + rng.choice(["pass", "raise NotImplementedError('irreversible')"])]
        return "\n".join(lines)
    if d == "rails":
        cls = case(n.words(3), "pascal")
        lines = [f"class {cls} < ActiveRecord::Migration[{rng.choice(['6.1', '7.0', '7.1'])}]"]
        if any(o.get("concurrently") and o["kind"] == "create_index" for o in ops):
            lines.append("  disable_ddl_transaction!")
            lines.append("")
        lines.append("  def change")
        for is_c, s in stmts:
            for ln in (f"# {s}" if is_c else s).split("\n"):
                lines.append("    " + ln)
        lines += ["  end", "end"]
        return "\n".join(lines)
    raise ValueError(d)


def label(qid: str, ops: list[dict]) -> bool:
    ks = [o["kind"] for o in ops]
    if qid == "destructive":
        return any(k in ("drop_col", "drop_table", "truncate") for k in ks)
    if qid == "drop_col":
        return "drop_col" in ks
    return any(k in ("add_strict", "set_not_null") for k in ks)


def make_sql(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    tables = [plural(names.noun()) for _ in range(rng.choice([1, 1, 2, 3]))]
    k = rng.randint(1, 2 + int(size * 5))
    kinds = [rng.choice(NO_OPS[qid]) for _ in range(k)]
    if want == "yes":
        kinds[rng.randrange(k)] = rng.choice(YES_OPS[qid])
    if all(x == "comment" for x in kinds):
        kinds.append(rng.choice([x for x in NO_OPS[qid] if x != "comment"]))
    ops = [_op(rng, names, x, fmt, tables) for x in kinds]
    art = render(fmt, ops, rng, names)
    return {"T": tables[0]}, art, "yes" if label(qid, ops) else "no"


def plural(w: str) -> str:
    from .base import plural as p
    return p(w)


SQL = Family(
    name="sql",
    formats=["postgres", "mysql", "alembic"],
    probe_formats=["rails", "tsql"],
    qformats={"fail_rows": ["postgres", "alembic"]},
    questions={
        "destructive": {
            "train": ["Is this migration destructive?", "Can this migration lose data?",
                      "Does applying this migration delete any stored data?", "Is this a destructive schema change?"],
            "probe": ["Will running this migration permanently remove data?", "Does this schema change throw away existing data?"],
        },
        "drop_col": {
            "train": ["Does this migration drop a column?", "Does it remove a column from any table?",
                      "Is any column dropped by this migration?"],
            "probe": ["Will a column disappear from the schema after this migration?", "Does the migration delete a column?"],
        },
        "fail_rows": {
            "train": ["Can this migration fail on a table with existing rows?",
                      "Could this migration fail if the table already has data?",
                      "Would this migration break on a non-empty table?"],
            "probe": ["If the table is not empty, could applying this migration error out?",
                      "Could this migration error out when the table already contains rows?"],
        },
    },
    make=make_sql,
)
