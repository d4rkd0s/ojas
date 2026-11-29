# Ojas dataset v1.2: the v1.1 weak spots, ambiguity by construction, caller labels

CC0-1.0. Built on a laptop CPU in about 10 seconds. Like v1.1, every new item is written by code and
labelled by code. No model wrote, labelled or judged any new item: not Claude, not GPT, not an open
teacher. The generator code is the only author; its hand-written templates are the only fixed text.

## Why

The v1.1 models (docs/EVAL.md, v1.1 section) still had four measured weaknesses:

1. **Test logs.** "Did any tests fail?" on a pytest log with progress dots only
   (`tests/test_api.py ..F.F..F`, then `3 failed, 39 passed in 3.40s`, no FAILURES section) got
   `no 0.83` from mini and `no 0.99` from nano.
2. **Files touched** was the weakest probe family (mini 52 of 63 right).
3. **No abstention signal from program data.** v1.1 program items were never ambiguous, so the only
   "Ambiguous Input" training signal came from replayed v1 rows.
4. **Caller-supplied labels** for issue text were never trained: "Checkout button does nothing on
   Safari after the last update" with bug/feature/question got `question 0.81`.

v1.2 adds data for each, plus second-order change questions (a change and the code or data that
depends on it), and keeps a stratified replay of v1.1 so nothing it learned is dropped.

## Files

`data/v1.2/` (gitignored; build it with the command below):

| File | Rows | What |
|---|---|---|
| `train.jsonl` | 29,999 | 8,000 new gate items, 2,000 new caller-label items, 19,999 replayed v1.1 train rows |
| `val.jsonl` | 2,371 | 680 new gate items, 160 new caller-label items, all 1,531 v1.1 val rows unchanged |
| `test.jsonl` | 1,400 | v1.2 additions only: 1,140 gate items, 260 caller-label items |
| `probe.jsonl` | 512 | v1.2 generalisation probe; never train on it or tune with it (see below) |
| `stats.json` | | counts, token lengths, ambiguous shares, generation and dedupe counters |

v1's `data/v1/test.jsonl`, v1.1's `data/v1.1/test.jsonl` and `data/v1.1/probe.jsonl` are untouched
and stay separate gold sets. No row of theirs, and no near duplicate of one, appears in any v1.2 file.
The repo copy of the statistics is `scripts/data/progen/stats_v1_2.json`.

```
PYTHONPATH=scripts/data python -m progen.build12 --v1 data/v1 --v11 data/v1.1 --out data/v1.2 \
    --stats-copy scripts/data/progen/stats_v1_2.json
```

The build is deterministic: the default seed 1201 reproduces the four files byte for byte (checked by
rebuilding and comparing sha256). Generator version 1.2.0 (`scripts/data/progen/__init__.py`); the
v1.1 build (`progen.build`) still stamps its rows `@1.1.0` and still reproduces data/v1.1 byte for byte.

### Row schema

Rows use the contract schema (docs/V01_CONTRACT.md): `id, task, text, options, answer, ambiguous,
teachers, agree, kind, source`. New rows set `teachers: {}`, `agree: 1.0`, `label_source: "program"`,
`source: "progen:<family>@1.2.0 CC0"`, `kind: "progen:<family>"` (`"probe:<family>"` in the probe),
`origin: "v1.2-progen"`, plus `family`, `variant` and `tokens` (SmolLM2-135M-Instruct tokens of `text`).
`ambiguous` is true exactly when `answer` is "Ambiguous Input".

Ambiguous gate items and their answerable twins also carry `pair` (the other half's id) and
`pair_role` (`ambiguous` or `answerable`).

Replayed v1.1 rows keep every v1.1 field, with `origin: "v1.1-replay"` and their v1.1 origin in
`origin_v11`. The v1.1 val rows have `origin: "v1.1-val"`.

## New gate families (exact 50/50 yes/no in every split, plus ambiguous pairs)

| Family | Artifact (train formats; probe-only formats) | Questions | How the label is computed |
|---|---|---|---|
| `tlog` | pytest `--tb=no` (dots, no FAILURES section), `pytest -q`, pytest-xdist, tox (tox 4 and tox 3 summaries) and nox wrapping `pytest -q`, unittest, mocha, vitest, a CI summary table that always prints a failed count (often "0 failed"); probe: RSpec documentation format, Maven Surefire "Results" block, Gradle test events | any test failed; all passed; any test errored (not just failed); did test T pass; did the tests pass on Python V | From the drawn outcome of every test. Errors count as failures for "failed" and "all passed"; "errored" counts errors only, so failures without errors are a near miss. pytest `xfailed` is not a failure. "All passed" items have no skips or xfails. Passing tests named like `test_handles_failure` or `test_logs_failed_login` are hard negatives. |
| `touch` | full diff, `git diff --stat`, `--name-only`, `--name-status` (with renames), a GitHub "Files changed" list, a PR file tree; probe: `git diff --numstat`, `hg status`. Paths include monorepo prefixes (`packages/`, `apps/`, `services/`; probe `modules/`, `components/`) and generated or vendored files | only docs; touches CI; touches migrations; touches a lockfile; any tests changed; any production code changed; only generated or vendored; more than N lines changed; any file owned by team X | Each path is drawn from a category and the answer is computed from the categories (rules in `fam_touch.kind`): lockfiles by name; generated/vendored by directory (`vendor/`, `third_party/`, `dist/`, `generated/`, `__generated__/`) or suffix (`_pb2.py`, `.pb.go`, `.min.js`, `.generated.ts`, `zz_generated*`); production code = hand-written source outside tests (items for this question never contain migrations or generated files, whose status is a convention); line counts from the rendering; ownership by GitHub CODEOWNERS rules, last match wins. Hard negatives: `package.json` and `go.mod` for lockfiles, `src/x/migrate_flags.py`, `lockfile_parser.go`, `vendor_client.py`, `generated_ids.ts`, `.github/CODEOWNERS`, `Dockerfile`. |
| `effect` | a change plus what depends on it: a migration plus a report query; a function rename plus `git grep -n -w F`; a config diff removing an environment variable plus `git grep -n PREFIX`; per-environment flag files; a PostgreSQL migration plus table sizes (`\dt+` or `pg_stat_user_tables`). Probe: Rails migrations, Java renames, systemd units, `.properties` and TOML flag files, sizes written in a change note | will this break the R report; does any code still call F; does any code still read V; is flag F enabled in production; is this migration safe at peak traffic | Report: yes iff the report reads the migrated table and names the renamed or dropped column (a report on another table with the same column name is a hard negative). Callers: yes iff a grep hit is a call `F(` in a code file outside comments (mentions in docs, changelogs and comments are hard negatives). Env var: yes iff a code file still reads exactly V (another variable with the same prefix is a hard negative). Flag: the production file's value (the staging file often disagrees). Peak: no iff a blocking operation (CREATE INDEX without CONCURRENTLY, ALTER COLUMN TYPE, ADD FOREIGN KEY without NOT VALID) targets a large table (>= 2,000,000 rows or >= 5 GB); shown small tables are <= 80,000 rows or <= 50 MB, so nothing sits near the line. |

## Ambiguity by construction

A question listed below has a `pair` maker that builds one scenario twice:

- the **ambiguous** half leaves out exactly what the question needs, so the answer is provably not in
  the input; label "Ambiguous Input";
- the **answerable twin** shows it; its yes/no is computed. Twins are 50/50 yes/no.

| Family | Question | Left out in the ambiguous half |
|---|---|---|
| tlog | did test T pass | per-test names: the log prints only progress dots and counts, and always contains at least one failure, so T could be any of them |
| tlog | did the tests pass on Python V | the environment for V: the tox or nox log runs other Python versions only |
| touch | more than N lines changed | line counts: the same files listed with `--name-only`, `--name-status`, a tree without counts or `hg status` |
| touch | any file owned by team X | CODEOWNERS (team names are words that never occur in paths) |
| effect | will this break the R report | the report query |
| effect | does any code still call F / read V | the `git grep` over the repository |
| effect | is F enabled in production | the production config (only staging, development or QA files are shown) |
| effect | is this migration safe at peak traffic | table sizes, and the migration has a blocking operation (without one it is safe at any size, so those items are always answerable) |

For the effect and owner questions the ambiguous half is the twin with lines removed and nothing
added (a test checks this). Both halves share the variant id and question text and always land in
the same split.

Ambiguous shares among the new items: tlog 10 %, touch 10 %, effect 20 %, caller labels 10 %;
**12.8 % of all new train items** (12.9 % val, 12.9 % test, 12.5 % probe; 13.5 % of new gate items).

## Caller-supplied labels (task `label`)

`Engine.label(text, labels=[...])` serves `prompt.build_prompt(text, options, pack=None)`. These rows
use exactly that shape: `task: "label"`, `options` = the caller's labels, `answer` = one of them or
"Ambiguous Input".

- **Text:** issue and ticket text built from fragments of one intent, in three title styles (plain,
  `Title:`, `## `), with optional environment lines and sign-offs.
- **Label follows from construction:** reproduction steps, an error message, a regression after an
  update or observed vs expected behaviour make a **bug** (including bugs phrased as questions, "Why
  does the checkout page do nothing on Safari since the last update?"); "Could we add", "It would be
  nice if", "Please support" make a **feature**; "How do I", "Is it possible to", "What is the
  recommended way" make a **question**; a problem with the docs themselves makes **docs**. Texts that
  state no intent at all ("+1", "Any update on this?", "Duplicate of #812") are "Ambiguous Input".
- **Label sets:** 8 train sets with 3 or 4 labels (bug/feature/question; bug report/feature
  request/support question/documentation; defect/feature request/how-to question; `type: bug` style;
  and others), multi-word labels, option order shuffled per item. Docs issues are drawn only for sets
  that have a docs label. 4 probe-only sets use label wording never seen in training ("problem report /
  new capability / usage help / docs fix", "Bug / Feature / Support", `kind/bug` style, "regression or
  defect / feature idea / user question").
- **Splits:** variants are `issue:<set>:<intent>`, split by hash and stratified per intent, so val and
  test contain set and intent combinations never trained on.

### What the trainer needs for task `label`

`scripts/train/tdata.py` now accepts it (tests in `tests/test_c_train.py`): `"label"` is in `TASKS`,
`pack_of("label")` is None, and the options are the row's own, checked with the engine's
`validate_labels` (2-20 labels, unique ignoring case, no reserved "Ambiguous Input", already stripped)
so the training prompt is the served prompt. Still needed before a v1.2 training run can finish:

1. `scripts/train/tsave.py validate_ojas_json` rejects threshold and temperature keys other than "gate"
   and the listed packs. finalize will produce a "label" key from the val rows, so allow "label" (the
   engine already looks thresholds up under "label").
2. Temperature: `Engine._temperature` returns 1.0 for caller labels, but finalize fits one per task and
   the engine then serves the calibrated threshold ("threshold_calibrated") for "label" on untempered
   scores. Either fit no temperature for "label" (T = 1, so raw and calibrated thresholds agree) or make
   the engine apply `temperature["label"]` to caller labels.
3. Scoring needs no change: trained models write `"scoring": "sum"` to ojas.json, so caller labels are
   served with summed log-probs, as trained, and finalize's engine-vs-training score check passes.
   A model without that key would serve caller labels with "mean" scoring.

## Replay (so v1.1 does not regress)

`train.jsonl` keeps a stratified replay of v1.1 train (19,999 rows):

- all 8 v1.1 gate families, 1,200 each, 600 yes and 600 no (9,600);
- change-type program items, 200 per label (1,800);
- 8,048 of v1.1's v1 replay rows: every ambiguous gate (1,298) and change-type (159) row, 3,110 gate
  yes and 3,110 gate no, every clear change-type row (371);
- all 551 cleaned risk-level rows.

Gate answers over the whole train file: 11,370 yes, 11,370 no, 2,378 ambiguous (9.5 %).

## Counts of new items

| Split | tlog (yes / no / ambiguous) | touch | effect | label (ambiguous) |
|---|---|---|---|---|
| train | 1,080 / 1,080 / 240 | 1,260 / 1,260 / 280 | 1,120 / 1,120 / 560 | 2,000 (200) |
| val | 90 / 90 / 20 | 108 / 108 / 24 | 96 / 96 / 48 | 160 (16) |
| test | 153 / 153 / 34 | 180 / 180 / 40 | 160 / 160 / 80 | 260 (26) |
| probe | 68 / 68 / 16 | 72 / 72 / 16 | 48 / 48 / 24 | 80 (8) |

Train caller-label items: 450 each of bug, feature, question and docs intents, 200 ambiguous.

## Probe v1.2

512 items (432 gate, 80 caller-label), built only from held-out variants with ids `probe:...`:

- **held-out formats:** RSpec documentation output, Surefire summaries, Gradle events, `--numstat`,
  `hg status`, Rails migrations, Java renames, systemd units, `.properties` and TOML flags, sizes in a
  change note: 95 of the 432 gate items (22 %);
- **held-out question paraphrases** (never in train, val or test) on every probe item;
- **held-out label sets** for every caller-label item;
- **a disjoint vocabulary:** the v1.1 pool "B" words plus new probe-only pools (team names, products,
  platforms, actions); tests check the pools do not overlap;
- **longer draws:** size from the upper half, as in v1.1.

Mark: `kind = "probe:<family>"`. Report it next to the v1, v1.1 and v1.1-probe sets. **Never train on
it, never tune thresholds or temperature on it.**

## Leakage guards

- **Exact duplicates** (normalised text) are rejected everywhere, including against v1 test, v1.1 val,
  test and probe, and the replayed rows.
- **Near duplicates** (MinHash, Jaccard >= 0.8 on word 5-shingles, as in v1 and v1.1): a new train item
  may not resemble v1 test, v1.1 val, v1.1 test, v1.1 probe or a new held-out item; a new held-out item
  may not resemble any train row (replay included), any of those earlier sets or another new held-out
  item. The two halves of an ambiguous pair are checked against everything except each other.
- **Result:** 102 exact-duplicate draws and 6 near-duplicate draws were rejected and redrawn
  (`stats.json`, `dedupe_rejects`). The data tests re-scan the built files: no new item is a near
  duplicate of v1 test, v1.1 test or v1.1 probe, and no new held-out item is a near duplicate of a train
  row.
- **Variants:** no new variant id is shared between train and val, test or probe.

## Lengths (SmolLM2-135M-Instruct tokens of `text`, new items)

All text is at most 469 tokens; longer draws are regenerated smaller.

| Split | n | Min | Median | Mean | p95 | Max |
|---|---|---|---|---|---|---|
| train | 10,000 | 2 | 139 | 164.2 | 377 | 469 |
| val | 840 | 7 | 128 | 151.0 | 346 | 466 |
| test | 1,400 | 5 | 143 | 171.7 | 388 | 460 |
| probe | 512 | 4 | 149 | 177.2 | 396 | 469 |

Per family (train medians): tlog 176, touch 125, effect 224, caller labels 47. The short tail is
caller-label text ("+1") and short file lists.

## How labels are verified

- **Generated from structure:** each generator computes its answer from what it built, never from the
  rendered text.
- **Re-checked independently:** `tests/progen_checks.py` (`check12`, `check_issue`) re-derives every
  answer from the rendered text with its own parsers: test-summary regexes per runner, per-environment
  results, a path classifier, parsers for every file-list rendering including the tree, a CODEOWNERS
  matcher, migration, report, grep and config parsers, and issue-intent cues. It decides "Ambiguous
  Input" itself, by finding the needed information absent.
- **Every variant tested:** `tests/test_progen_v12_labels.py` checks 6 items per variant and answer,
  train side and probe side, and every ambiguous pair (ambiguous half, twin and both answers).
- **Every built row tested:** `tests/test_progen_v12_data.py` re-labels all 12,752 new rows and all
  11,400 replayed v1.1 program rows in the built files and found no disagreement.

## Licence and provenance

All generator output is CC0-1.0. The new items contain no output from Claude, GPT or any other model;
labels come from code. Replayed rows keep their v1.1 provenance (docs/DATASET_V1_1.md).

## Limits

- **Synthetic text.** Code bodies are statement soup and issue texts are stitched fragments; they read
  like the real thing but are not real repositories or tickets. The probe tests transfer to unseen
  formats, wording, words and label sets, not to real projects; hand checks are still needed.
- **Conventions are fixed in the rules.** Errors count as failures; xfail does not. "Production code"
  excludes tests, docs, config, CI and lockfiles, and those items never contain migrations or generated
  files. CODEOWNERS uses three pattern kinds (`*`, `*.ext`, `/dir/`). "Safe at peak traffic" is a
  size-and-lock rule with a wide gap between small and large tables; real safety also depends on
  PostgreSQL version and settings. A docs page returning 404 is a docs issue, not a bug.
- **Issue intent is single and clear.** Every non-ambiguous issue has one intent. Real tickets mix them
  ("crashes, and could you also add..."); none of those are in the data.
- **Ambiguous items have a recognisable shape** (no names in the log, no grep, no production file, no
  CODEOWNERS, no counts, a reply with no content). The answerable twins share the question, so the
  model has to look for the information rather than at the question, but real ambiguity is wider than
  these eight shapes.
- **Small held-out label coverage.** Val and test each hold one label set per intent, so caller-label
  test accuracy is measured on few label sets; the probe adds four unseen sets.
- **Risk-level** is still only the replayed, cleaned v1 rows (docs/DATASET_V1_1.md).
