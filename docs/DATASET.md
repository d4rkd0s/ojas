# Ojas gate dataset v1 — dataset card

CC0-1.0. Synthetic, made on 2026-11-18 by workstream B of the v0.1 build (docs/V01_CONTRACT.md).
No Claude or GPT output was used anywhere: not to write items, not to label them, not to judge them.

## Purpose
Train and evaluate Ojas, a local decision engine that answers a fully packed technical
software-development question with **yes**, **no**, a **label**, or **Ambiguous Input**.
Three tasks share one file format:

| Task | Options | What the text is |
|---|---|---|
| `gate` | yes, no | a yes/no question plus its context (diff, log, config, issue, migration, CI output, manifest, stack trace...) |
| `change-type` | feature, bugfix, refactor, docs, test, build, chore, perf, security | a commit message and its unified diff |
| `risk-level` | low, medium, high | a proposed change: diff, SQL migration, config or infra change, dependency upgrade, rollout plan |

Every task also has deliberately ambiguous items whose answer is `Ambiguous Input`, so the model
learns to abstain instead of guessing.

## Files
On the box: `~/ojas-data/v1/{train,val,test}.jsonl` and `stats.json`. On the Mac: `data/v1/`
(gitignored). Repo copy of the statistics: `scripts/data/stats_v1.json`.

One JSON object per line:

| Field | Meaning |
|---|---|
| `id` | `<group>-<n>`; items of one group share an artifact |
| `task` | `gate`, `change-type` or `risk-level` |
| `text` | what the caller would send Ojas (question + context, or the change itself) |
| `options` | allowed answers, in a fixed order |
| `answer` | one option, or `Ambiguous Input` |
| `ambiguous` | true when `answer` is `Ambiguous Input` |
| `teachers` | `{teacher model id: its top option}` for every answering teacher |
| `agree` | share of answering teachers whose top option equals `answer` (for ambiguous rows: the share of the largest teacher bloc) |
| `kind` | artifact kind, e.g. `unified diff`, `CI job output` |
| `source` | provenance string (`ojas-synth-v1`, writer model, CC0) |
| `group`, `domain`, `tokens` | generation group, topic area, length in SmolLM2 tokens |
| `teacher_conf` | each teacher's probability for its own top option |
| `reason` | ambiguous rows only: why it is ambiguous (written by the writer, then confirmed by a teacher split) |

`test` is never trained on and never used to tune anything (threshold tuning uses `val`).

## How it was made

Everything ran on the project's EC2 box (Tesla T4 16 GB, fp16) with vLLM 0.31 in its own venv.
Pipeline: `scripts/data/` (driver `pipeline.sh`; steps `gen.py` → `answer.py` → `build.py`;
`card.py` renders the tables below; `overnight.sh` runs every stage unattended; `finalize.sh`
copies the result to the Mac and fills the tables below). Every step is resumable, skips finished
work, and ran as a named systemd user unit (`ojas-overnight`) with a hard `RuntimeMaxSec` and a capped log.

1. **Topic grid** (`grid.py`). 40 software domains (Python/JS/Go/Rust/Java/.NET/C/Ruby/PHP/mobile,
   shell, SQL and NoSQL, Docker, Kubernetes, Terraform/AWS, CI/CD, security, auth, testing,
   REST/GraphQL, gRPC, performance, concurrency, observability, semver, licensing, git, networking,
   data pipelines, ML engineering, queues, caching, frontend tooling, embedded, serverless,
   reliability, accessibility/i18n) × 20 artifact kinds (unified diff, log excerpt, config file,
   issue body, SQL migration, CI output, dependency manifest, stack trace, code snippet, test output,
   API request/spec, Dockerfile/compose, Kubernetes/Helm, Terraform, PR description, licence file,
   terminal session, profiler output, scanner report, scheduler config) × 4 length buckets
   (context of ~80–200, 200–450, 450–900, 900–1800 tokens). Each generation group is fully defined
   by its index, so reruns rebuild the same specs.
2. **Writer** (`gen.py`). One open model writes, per gate group, one artifact and six yes/no
   questions (asked for 2 yes, 4 no; a "no" must be proven by what is shown, never by absence),
   each preceded by a quoted piece of evidence, plus — in 70 % of groups — one deliberately
   ambiguous question of a named type (underspecified, missing context, or contested) with a reason.
   For the packs it writes one commit (message + diff) of a target change type, or one proposed
   change of a target risk level; 15 % are designed ambiguous (two change types mixed equally, or
   risk that depends on facts not shown). Commit messages with conventional prefixes (`feat:`...)
   and changes that name their risk level are discarded so the label cannot be read off a word.
   The writer's intended answer is only a proposal.
3. **Answering teachers** (`answer.py`). Three teachers from three model families answer every
   candidate independently, never seeing the writer's answer, constrained to the options: we read
   the log-probabilities of the first answer token and renormalise over the option tokens (yes/no,
   or letters A–I with each label's description). The full distribution is stored per teacher.
4. **Filter** (`build.py`).
   - A clear item is kept only if **all three teachers' top option equals the writer's intended
     answer** (4 of 4 open models agree).
   - A designed-ambiguous item becomes `Ambiguous Input` only if the **teachers split**: their top
     options differ, or their mean top-option probability is below 0.75. Designed-ambiguous items
     the teachers agree on are dropped, and so are clear items the teachers split on (never relabelled).
   - Exact dedupe on normalised text; near-duplicate artifacts (MinHash over word 5-shingles,
     Jaccard ≥ 0.8) drop the whole later group, with train groups ranked first so a held-out
     duplicate of a train artifact is the one removed.
   - Gate yes/no balanced to exactly 50/50 per split by downsampling the larger class; ambiguous
     items capped at 15 % of each task and split; items over 2,300 SmolLM2 tokens dropped.
5. **Split by cell, not by item.** The split is a hash of the generation cell (domain × artifact
   kind for the gate, domain × target label for packs): ~9 % of cells go to test, ~4.5 % to val.
   Test items therefore come from domain/kind combinations never seen in training, and all
   questions about one artifact stay in one split.

## Teachers

| Role | Model (Hugging Face id) | Family | Licence | Notes |
|---|---|---|---|---|
| Writer (pilot + first 2,179 groups) | `Qwen/Qwen3-8B-AWQ` | Qwen | Apache-2.0 | thinking off; ~210 tok/s on the T4 |
| Writer (all later groups) | `Qwen/Qwen2.5-7B-Instruct-AWQ` | Qwen | Apache-2.0 | ~440 tok/s on the T4 (4 KV heads, 2× the batch in the same KV cache); same prompts |
| Answerer | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` | Qwen | Apache-2.0 | |
| Answerer | `allenai/Olmo-3-7B-Instruct` (run as `kaitchup/Olmo-3-7B-Instruct-gptq-w4a16-g128`) | AllenAI OLMo | Apache-2.0 | 4-bit GPTQ of the official weights |
| Answerer | `ibm-granite/granite-4.0-micro` | IBM Granite | Apache-2.0 | fp16 |

All teachers are open-weight under Apache-2.0, which places no restriction on the outputs; we
release the generated text and labels as CC0-1.0. No Llama, Gemma, Claude or GPT model was used.
Each row records its writer (`source`) and every answering teacher's vote (`teachers`).

STATS_PLACEHOLDER

## Known biases and limits
- **Synthetic artifacts.** Written by 7–8B models: realistic in shape, but some diffs contain
  no-op lines, some logs are repetitive, and names/versions are invented. Nothing here is real code
  from a real project, so there is no PII and no third-party licence text beyond short standard
  licence headers the writer produced.
- **Labels are agreement, not truth.** Four open models agreeing is strong evidence, not proof;
  shared blind spots of 7–8B models survive the filter. Spot checks found the teachers lean "yes"
  on questions about things that are not in the artifact, so the unanimity filter drops many "no"
  items; the kept "no" items skew toward ones the evidence states plainly.
- **Easy-item skew.** Unanimity favours questions every teacher finds easy, often direct lookups
  (versions, values, flags). Hard reasoning items are under-represented; the eval should not be
  read as a measure of deep code understanding.
- **Ambiguity is model-defined.** An item is `Ambiguous Input` when it was written to be ambiguous
  *and* the teachers split. Some kept ambiguous items are answerable by an expert; some dropped
  "agreed" ambiguous items were genuinely ambiguous.
- **Two writers.** Both are Qwen-family; the writer is recorded per row in `source`. A model trained
  on this set may pick up Qwen phrasing in questions.
- **Lengths.** After the first 1,024 groups the xlong bucket (900–1,800 context tokens) was cut
  from 8 % to 4 % of gate groups for throughput, so items above ~1,200 tokens are rare.
- **Sizes** were set by the T4's writer throughput; where a task is below its target in the split
  table, the pipeline resumes (`overnight.sh` with larger `JOBS`) and adds rows without changing
  existing ones.
- **English only**, software-development only, as of November 2026 tool versions as the writer knew them.

## Licence
CC0-1.0 (public domain dedication) for every row, the statistics and the pipeline code. Teacher
models keep their own Apache-2.0 licences; their weights are not part of this dataset.
