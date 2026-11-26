# Ojas dataset v1.1: program-labelled change reasoning

CC0-1.0. Built 2026-11-26 on a laptop CPU in about 10 seconds. Every new item is written by code and
labelled by code. No model wrote, labelled or judged any new item: not Claude, not GPT, not an open
teacher. The generator code is the only author. Its hand-written templates are the only fixed text,
and every row is put together from them by a seeded random program.

## Why

The v1 models score 91-92 % on the v1 test set, but they answer "no" with high confidence whenever a
"yes" requires reading the change. Three hand checks:

- "Did any tests fail?" on a log with `3 failed, 39 passed` got `no 0.9`.
- "Does this diff change the signature of get()?" for `def get(id):` -> `def get(id, fields=None):` got `no 0.9`.
- "Does this diff only change test files?" on a tests-only diff got `no 0.92`.

The cause is in the v1 data: most v1 "no" items are near-miss value lookups, so the model learned
"no, unless the asked value is plainly visible". v1.1 adds yes/no pairs that look alike, where the
answer only follows from reading the artifact:

- **Hard positives:** one failure among many passes, a default added to a parameter, a test-only
  change spread over several files.
- **Hard negatives:** `DROP DEFAULT` asked as "drop a column", a private helper removed, the same key
  name changed in another config section, a timeout going from `2m` to `90s`.

## Files

`data/v1.1/` (gitignored; build it with the command below):

| File | Rows | What |
|---|---|---|
| `train.jsonl` | 26,053 | 14,000 program gate items, 2,502 program change-type items, 9,000 v1 replay rows, 551 cleaned v1 risk-level rows |
| `val.jsonl` | 1,531 | 704 program gate items, 153 program change-type items, 600 v1 val gate rows, 51 v1 val change-type rows, 23 cleaned v1 val risk-level rows |
| `test.jsonl` | 1,714 | v1.1 additions only: 1,408 program gate items, 306 program change-type items |
| `probe.jsonl` | 608 | generalisation probe; never train on it or tune with it (see below) |
| `stats.json` | | counts, token lengths, risk-level report, generation and dedupe counters |

v1's `data/v1/test.jsonl` is untouched and stays a separate gold set. No v1 test row appears in any
v1.1 file. The repo copy of the statistics is `scripts/data/progen/stats_v1_1.json`.

```
PYTHONPATH=scripts/data python -m progen.build --v1 data/v1 --out data/v1.1 \
    --stats-copy scripts/data/progen/stats_v1_1.json
```

The build is deterministic. The default seed 1101 reproduces the files byte for byte (checked by
rebuilding and comparing sha256).

### Row schema

Rows use the contract schema (docs/V01_CONTRACT.md):
`id, task, text, options, answer, ambiguous, teachers, agree, kind, source`.

Program rows set these fields:

- `teachers: {}`, `agree: 1.0`, `ambiguous: false`;
- `source: "progen:<generator>@1.1.0 CC0"`, `label_source: "program"`;
- `kind: "progen:<family>"`, or `"probe:<family>"` in the probe set.

They also carry `family`, `variant` (the generator variant id), `tokens` (SmolLM2-135M-Instruct
tokens of `text`) and `origin`.

Replayed and cleaned v1 rows keep their v1 fields and add `origin` (`v1-replay`, `v1-val`,
`v1-risk-cleaned`). Cleaned risk-level rows that were rewritten also carry `rewritten` and
`removed_sentences`.

Gate `text` is the question, a blank line, then a multi-line artifact. Change-type `text` is a commit
message (sometimes with a body), a blank line, then a unified diff.

## Gate families (eight, exact 50/50 yes/no in every split)

| Family | Artifact (train formats; probe-only formats) | Questions | How the label is computed |
|---|---|---|---|
| `sig` | unified diff of a source module (Python, JavaScript, TypeScript, Go; probe: Ruby, Java) | "Does this diff change the signature of X?", "Does this diff change any public function's parameters?" | Compare the function structure before and after the edit. Signature = name, parameter names, types, order and defaults, and return type. "Parameters" excludes defaults and the return type. Public means: no leading `_` (Python), `export` (JS/TS), capitalised (Go), `public` (Java), not `private def` (Ruby). |
| `api` | same module diffs | "Does this diff remove or rename a public function?", "Could this diff break code that imports this module?" | Yes iff some public name exists before and not after: removed, renamed, or made private. No-cases: private helper removed or renamed, public function added, comment edits, and body edits (body edits only for the first question). |
| `tests` | pytest, jest, `go test -v`, cargo test (probe: RSpec, Maven/JUnit) | "Did any tests fail?", "Did all tests pass?", "Were any tests skipped?" | Computed from the drawn outcome of every test. Errors count as failures. An expected failure (pytest `xfailed`) does not. All-pass items contain no skips or xfails. Skip items contain no xfails. Cargo stops at the first failing test binary, so only printed results count. |
| `files` | full multi-file diff, `git diff --stat`, `git show --name-status` (probe: `git status --porcelain`) | "Does this diff only change test files?", "...touch the database layer?", "...change CI configuration?", "...modify any documentation?" | Each path is drawn from a category, and the answer is computed from the categories (rules in `fam_files.category`). Hard negatives: `latest_x.py`, `contest.py`, `feedback.py`, `dbg_x.py`, `docstring_x.py`, `.github/CODEOWNERS`, `Dockerfile`. |
| `sql` | PostgreSQL, MySQL, Alembic (probe: Rails, T-SQL) | "Is this migration destructive?", "Does it drop a column?", "Can it fail on a table with existing rows?" | Computed from the operation list. Destructive = drop column, drop table or truncate. "Fail on existing rows" = add NOT NULL without default, or SET NOT NULL. Items only mix operations whose effect on that question is clear-cut. MySQL is not used for the existing-rows question, because MySQL fills implicit defaults. Downgrades are `pass` or raise, so only the upgrade counts. |
| `deps` | requirements.txt, package.json, go.mod, Cargo.toml (probe: Gemfile, Poetry pyproject) | "Is P pinned to an exact version?", "Does this diff bump P to a new major version?", "...add a new dependency?", "...remove a dependency?" | Computed from parsed (name, spec) lists. Exactness follows each ecosystem's rules. A bare `1.2.3` in Cargo.toml is a caret range, so it is not exact. Major bumps use versions >= 1.0 only. |
| `config` | YAML, JSON, TOML, .env (probe: INI, Java .properties) | "Does this diff change the K setting?", "...turn on F?", "...change the port S listens on?", "...increase any timeout?" | Computed by comparing the typed configs. The diff shows the whole file, so section headers are always visible. Durations are normalised (`2m` -> `90s` is a decrease). Retries, intervals and pool sizes are not timeouts. |
| `trace` | Python traceback, Node.js stack, Go panic (probe: Java, Ruby), with log lines around | "Is the error a T?", "Was the exception raised in F?", "Did the error originate in a third-party library?", "Does the stack trace pass through FN?" | Computed from the frame list. Innermost frame = where the error was raised. Library = site-packages, node_modules, Go module cache, gems, or third-party Java packages; standard library and runtime frames are never innermost. Hard negatives: the asked type appears only in an earlier handled-warning log line, the asked file is only an outer frame, a near-miss function name, or the function is named only in a log line. |

Every family varies these:

- identifiers, drawn from verb, adjective and noun pools: thousands of names built from 55 verbs,
  67 nouns and 13 adjectives on the train side;
- languages, file paths and the amount of surrounding context;
- distractor files, functions, statements, log lines and comments;
- artifact length (`size` draws 2-7 functions, 3-120 tests, 1-12 files, 1-7 SQL operations and
  so on);
- question wording: 3-5 paraphrases per question on the train side, plus 2 held-out probe
  paraphrases.

## Change-type items (pack `change-type`, nine labels, balanced)

The label follows from the diff by construction (rules in `scripts/data/progen/changetype.py`):

| Label | How the diff is built |
|---|---|
| docs | only Markdown, reST or AsciiDoc files, or comment/docstring-only edits in source |
| test | only test files |
| build | Dockerfile, Makefile, CI files, dependency manifests or `package-lock.json` |
| refactor | behaviour-identical: a consistent rename of a local or private helper, or a literal extracted into a named constant |
| perf | caching, hoisting a regex out of a loop, set membership instead of a list, batching queries, preallocation, `Promise.all` |
| security | escaping, bound SQL parameters, secrets moved to the environment, TLS verification, `safe_load`, no shell, path checks, cookie flags |
| bugfix | off-by-one, missing None check or `await`, wrong variable, mutable default, `defer` before the error check, division by zero |
| feature | a new endpoint, CLI option, export format or exported function |
| chore | `.gitignore`, `.editorconfig`, a version string, CODEOWNERS, the licence year, stray files |

Commit messages come in five groups:

- **Groups 0-1:** messages specific to the change that never name the label ("Escape invoice name
  before rendering", "Last item was skipped in export_orders").
- **Groups 2-3:** generic messages ("Update ledger", "CORE-3594", "Address review comments").
- **Group 4:** a conventional-commit prefix that names the label ("fix: ...", "perf: ..."). It is
  down-weighted to 9 % of train items.

So in about 90 % of items the message does not name the label, and in about 45 % it says nothing
about the change, so the diff has to be read.

## How labels are verified

- **Generated from structure.** Each generator computes its answer from the structure it built,
  never from the rendered text.
- **Re-checked independently.** `tests/progen_checks.py` re-derives every answer from the rendered
  text alone, with its own parsers: diff signature parsing, test-summary regexes, path classifiers,
  SQL regexes, manifest parsers, YAML/JSON/TOML/INI parsing of the reconstructed files, and
  stack-frame parsers. It never imports the generator's label logic.
- **Every variant tested.** `tests/test_progen_labels.py` runs this for 12 items per variant and
  answer, over every train-side and probe variant, and for every change-type subkind.
- **Every built row tested.** `tests/test_progen_data.py` re-labels every one of the 19,681 program
  rows in the built files (slot values are recovered by inverting the paraphrase template) and found
  no disagreement.

## Splits, probe and leakage guards

- **Variants.** A generator variant id is `family:format:question:paraphrase`
  (change-type: `ct:label:lang:subkind:message-group`).
- **Train/val/test split.** Variants are split by hash into train, val and test, stratified per
  question (about 78 / 8 / 14 %). The v1.1 test set therefore contains format, question and
  paraphrase combinations never seen in training, built from parts the model has seen.
- **Probe set.** 608 items, 76 per family, 38 yes and 38 no. It is built only from held-out
  variants, with ids `probe:family:format:question:hN`:
  - **held-out languages and formats:** Ruby and Java diffs, RSpec and JUnit logs, Rails and T-SQL
    migrations, Gemfile and Poetry, INI and .properties, Java and Ruby traces, `git status`. They
    are 218 of the 608 items (36 %);
  - **held-out question paraphrases:** never used in train, val or test;
  - **a disjoint vocabulary:** pool "B" verbs, nouns, adjectives, orgs, projects, parameter words
    and package names; a test checks the pools do not overlap;
  - **different path roots** (`lib/`, `pkg/`, `modules/`, `core/`) and **longer distractor
    context** (size drawn from the upper half, median 242 tokens vs 196 in train).

  Mark: `kind = "probe:<family>"`. The probe is for reporting next to the v1 test set in
  docs/EVAL.md and in the release bar. **Never train on it, never tune thresholds or temperature on
  it.**
- **Dedupe.**
  - **Exact duplicates** (normalised text) are rejected everywhere.
  - **Near duplicates** (MinHash LSH, Jaccard >= 0.8 on word 5-shingles, the same rule as v1) are
    rejected between train and every held-out split, and among the held-out splits.
  - **Index order:** the train index includes the 9,000 replay rows and the cleaned risk rows. New
    train items are also checked against v1 test.
  - **Result:** 0 rejects were needed in the final build. A post-build scan finds 0 near duplicates
    between train and val/test/probe, 0 against v1 test, 0 among held-out program rows and 0 among
    program train rows. The v1 rows keep v1's shared-artifact groups.
- **Overlap rules.** No variant id is shared between train and val, test or probe (asserted in the
  build and in tests). No v1 test id appears anywhere.

## Risk-level fix

From `data/v1/{train,val}.jsonl` only (`riskfix.py`):

1. Sentences in prose lines that contain a rubric cue are removed. Cues include outage, downtime,
   data loss, "thousands of"/"all users", blast radius, "can be (easily) reverted / rolled back",
   (ir)reversible, "small and isolated", "users will notice", minimal/low/high risk, and similar.
2. A row is dropped when a cue remains inside code or JSON, or when the rewrite removed more than
   45 % of the text or left under 120 characters.

| Split | Before | After | Clean | Rewritten | Dropped |
|---|---|---|---|---|---|
| train | 600 (medium 225, high 146, low 139, ambiguous 90) | 551 (medium 211, high 121, low 129, ambiguous 90) | 316 | 235 | 49 (47 cue inside code/JSON, 2 too little left) |
| val | 25 (low 17, high 5, ambiguous 3) | 23 (low 17, high 3, ambiguous 3) | 7 | 16 | 2 |

Rewritten rows keep their v1 teacher-agreed label. The teachers saw the original text, so treat
risk-level as still experimental. v1's per-split label holes remain: val has no "medium". The v1
test split is not touched, so re-splitting the packs would leak rows the v1 models were trained on
into validation.

## Mixed training set for continued training from v1

`train.jsonl` adds a stratified **replay of 9,000 v1 train rows**:

- **gate:** 8,470 rows. All 1,298 ambiguous gate items are kept, plus 3,586 yes and 3,586 no, so
  the 50/50 balance holds.
- **change-type:** 530 rows. All 159 ambiguous items are kept, and the clear items are proportional
  per label.
- **risk-level:** handled separately; all 551 cleaned rows go in.

The shares of the result:

- **gate:** 10,586 yes, 10,586 no and 1,298 ambiguous. The ambiguous share falls from v1's 7.6 % to
  5.8 %, because program items are never ambiguous.
- **change-type:** 2,502 program items plus 530 replay rows. v1's thin docs (8) and refactor (21)
  classes now have 281 and 287 rows.

`val.jsonl` holds:

- program val: 704 gate and 153 change-type items;
- 600 v1 val gate rows: 54 ambiguous, 273 yes, 273 no;
- all 51 v1 val change-type rows;
- the 23 cleaned v1 val risk-level rows.

## Lengths (SmolLM2-135M-Instruct tokens of `text`)

All text is at most 469 tokens; longer draws are regenerated with less context.

| Split | Program items | Min | Median | Mean | p95 | Max | Share 80-450 |
|---|---|---|---|---|---|---|---|
| train | 16,502 | 21 | 196 | 216.8 | 396 | 469 | 94.6 % |
| val | 857 | 51 | 199 | 225.9 | 414 | 467 | 94.6 % |
| test | 1,714 | 49 | 202 | 222.0 | 405 | 466 | 95.4 % |
| probe | 608 | 35 | 242 | 255.0 | 439 | 468 | 94.4 % |

The short tail comes from short migrations, small manifests (`pin_exact`) and `git status` listings.
Per-family numbers are in `stats.json`.

## Licence and provenance

All generator output is CC0-1.0. The new items contain no output from Claude, GPT or any other model;
labels come from code. Package names in the dependency family are real public package names (facts,
not creative text). The replayed v1 rows keep their v1 provenance (open teachers, CC0; see
docs/DATASET.md).

## Limits

- **Synthetic code.** Bodies are statement soup drawn from templates. They look like code and keep
  identifiers consistent, but they are not programs that run. The questions never depend on body
  semantics, except in change-type, where snippets are hand-written.
- **The probe is still synthetic.** It tests transfer to unseen languages, formats, words and
  wording, not to real repositories. Hand checks on real diffs are still needed.
- **Conventions are fixed in the label rules.** Errors count as test failures and xfail does not.
  A default change counts as a signature change but not as a "parameters" change. Real users may
  disagree at these edges; the rules above say which way each one goes.
- **No ambiguous program items.** The abstain signal comes only from replayed v1 items, so expect
  slightly fewer abstentions after retraining.
- **Change-type is easier than real commits.** Each item has one clear label and the snippet set is
  small (9 perf, 12 security, 10 bugfix and 6 feature snippets), so change-type test accuracy will
  overstate real-world ability.
- **Risk-level labels are the v1 teachers' labels** and were not re-judged after the rewrite.
