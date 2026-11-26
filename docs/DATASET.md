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

<!-- generated by scripts/data/card.py -->
## Split sizes and class balance

| Split | Task | Items | Groups | Answers | Ambiguous |
|---|---|---|---|---|---|
| train | gate | 17,012 | 4,700 | no 7857, yes 7857, Ambiguous Input 1298 | 7.6 % |
| train | change-type | 1,063 | 1,063 | Ambiguous Input 159, chore 155, build 154, test 151, bugfix 124, feature 104, security 97, perf 90, refactor 21, docs 8 | 15.0 % |
| train | risk-level | 600 | 600 | medium 225, high 146, low 139, Ambiguous Input 90 | 15.0 % |
| val | gate | 917 | 250 | yes 417, no 417, Ambiguous Input 83 | 9.0 % |
| val | change-type | 51 | 51 | feature 11, bugfix 10, test 9, Ambiguous Input 7, perf 6, security 6, chore 1, refactor 1 | 13.7 % |
| val | risk-level | 25 | 25 | low 17, high 5, Ambiguous Input 3 | 12.0 % |
| test | gate | 1,695 | 465 | yes 780, no 780, Ambiguous Input 135 | 8.0 % |
| test | change-type | 116 | 116 | build 25, perf 21, Ambiguous Input 17, security 17, feature 15, chore 12, test 4, bugfix 3, docs 1, refactor 1 | 14.7 % |
| test | risk-level | 15 | 15 | high 9, medium 4, Ambiguous Input 2 | 13.3 % |

Total kept: **21,494** of 41,265 candidates.

## Length (SmolLM2 tokens of `text`)

| Tokens | Items |
|---|---|
| <100 | 511 |
| 100-199 | 3,824 |
| 200-399 | 9,580 |
| 400-799 | 6,006 |
| 800-1199 | 1,121 |
| 1200-1599 | 309 |
| 1600-1999 | 98 |
| 2000+ | 45 |

Mean 391.2 tokens.

## Filter and agreement statistics

| Dropped because | Items |
|---|---|
| teachers disagree with each other or the writer | 13,951 |
| designed ambiguous but teachers agreed | 2,166 |
| too long | 35 |
| exact duplicate | 1 |
| near-duplicate artifact (group dropped) | 3 |
| ambiguous above cap | 400 |
| gate yes/no balancing | 3,215 |

| Teacher | Agrees with the writer's intended answer (clear items) |
|---|---|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | 77.0 % |
| allenai/Olmo-3-7B-Instruct | 73.6 % |
| ibm-granite/granite-4.0-micro | 72.8 % |

| Teacher pair | Same top option (all candidates) |
|---|---|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ / allenai/Olmo-3-7B-Instruct | 81.2 % |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ / ibm-granite/granite-4.0-micro | 86.7 % |
| allenai/Olmo-3-7B-Instruct / ibm-granite/granite-4.0-micro | 78.5 % |

| Task / intended answer | Candidates | Kept by the unanimity filter |
|---|---|---|
| change-type / bugfix | 253 | 54.2 % |
| change-type / build | 211 | 84.8 % |
| change-type / chore | 205 | 82.0 % |
| change-type / designed ambiguous | 372 | 75.3 % |
| change-type / docs | 275 | 3.3 % |
| change-type / feature | 239 | 54.4 % |
| change-type / perf | 237 | 49.4 % |
| change-type / refactor | 264 | 8.7 % |
| change-type / security | 239 | 50.2 % |
| change-type / test | 258 | 63.6 % |
| gate / designed ambiguous | 3,554 | 42.7 % |
| gate / no | 17,057 | 53.2 % |
| gate / yes | 15,256 | 80.6 % |
| risk-level / designed ambiguous | 437 | 91.1 % |
| risk-level / high | 789 | 20.3 % |
| risk-level / low | 824 | 18.9 % |
| risk-level / medium | 795 | 28.8 % |

## Sample rows

**g003034-4** (gate, test run output) → `yes`

```text
Is the Express server loaded from /src/app.js?

2023-10-05T14:30:55.123Z [INFO] Starting Node.js application
2023-10-05T14:30:55.124Z [INFO] Loading Express server at /src/app.js
2023-10-05T14:30:55.125Z [INFO] Express version: 4.17.1
2023-10-05T14:30:55.126Z [INFO] NestJS version: 9.0.1
2023-10-05T14:30:55.127Z [INFO] Application listening on port 3000
```
```json
{"id": "g003034-4", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "test run output"}
```

**g001491-3** (gate, pull request description with a short diff) → `no`

```text
We updated the authentication service to use latest version 4.2.0 of the AuthLib package, which includes security fixes. Changes are in `src/AuthService/AuthenticationService.cs`. The configuration now points to `appsettings.json` for the new endpoint URLs. 

The service now enforces a timeout of 5 seconds for API requests, down from the previous 10 seconds. A test was added to verify this change in `src/AuthService.Tests/ServiceTests.cs`.

The version change resolves a compatibility issue with the new .NET Core 3.1 framework version in our CI pipeline. No issues were reported during the merge process.

Additionally, we fixed a bug in the `CreateUser` method where the `UserExists` check was returning false for existing users. The test coverage for this function has been improved to 90%.

Is the configuration pointing to `appsettings_old.json`?
```
```json
{"id": "g001491-3", "task": "gate", "options": ["yes", "no"], "answer": "no", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "no", "allenai/Olmo-3-7B-Instruct": "no", "ibm-granite/granite-4.0-micro": "no"}, "agree": 1.0, "kind": "pull request description with a short diff"}
```

**g003622-3** (gate, source code snippet) → `yes`

```text
const express = require('express');
const app = express();
const port = 3000;

app.use(express.json());
app.post('/upload', (req, res) => {
  try {
    const file = req.files.file;
    if (!file) throw new Error("No file provided");

    if (file.size > 1048576) throw new Error("File size too large");

    // Save file to disk
    file.mv(`./uploads/${file.originalname}`, err => {
      if (err) throw err;
      res.status(200).send("File uploaded successfully");
    });
  } catch (err) {
    res.status(400).send(err.message);
  }
});

const logger = require('./middleware/logger');
app.use(logger);

app.listen(port, () => {
  console.log(`Server running on port ${port}`);
});

Is the file saved to the local uploads directory?
```
```json
{"id": "g003622-3", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "source code snippet"}
```

**g005744-0** (gate, API request and response, or an API spec excerpt) → `yes`

```text
Is the current version of the service 1.2.3?

{
  "command": "update-service",
  "timestamp": "2023-10-05T14:30:00Z",
  "service": "webapp",
  "version": "1.2.3",
  "changes": [
    {
      "module": "api",
      "description": "Add new endpoint /v2/auth"
    },
    {
      "module": "database",
      "description": "Migrate to PostgreSQL version 13 and update schema"
    },
    {
      "module": "file-system",
      "description": "Update configuration files in /etc/webapp/config"
    }
  ],
  "next-version": "1.2.4",
  "status": "in-progress"
}
```
```json
{"id": "g005744-0", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "API request and response, or an API spec excerpt"}
```

**g000391-9** (gate, cron, systemd or scheduler configuration) → `Ambiguous Input`

```text
Is the time limit of 1 hour appropriate for all possible workloads?

#!/bin/bash
#SBATCH --job-name="daily-snapshot"
#SBATCH --output=/var/log/snapshot.out
#SBATCH --error=/var/log/snapshot.err
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --mem=4G

# Take a daily snapshot of the /data directory
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf /backup/snapshot_${DATE}.tar.gz /data
echo "Snapshot completed at $DATE" >> /var/log/snapshot.log
```
```json
{"id": "g000391-9", "task": "gate", "options": ["yes", "no"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "no", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "no"}, "agree": 0.6667, "kind": "cron, systemd or scheduler configuration", "reason": "contested: whether using a fixed time limit is better than a dynamic one depends on the workload and resource constraints"}
```

**g000619-9** (gate, Dockerfile or docker compose file) → `Ambiguous Input`

```text
FROM alpine:3.18
RUN apk add --no-cache git
WORKDIR /opt/license-checker
COPY . .
RUN ./license-checker.sh
CMD ["sh", "-c", "echo 'License compliance check complete at $(date +"%Y-%m-%d")'"]

Is using the alpine:3.18 image considered best practice for production environments?
```
```json
{"id": "g000619-9", "task": "gate", "options": ["yes", "no"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "no", "ibm-granite/granite-4.0-micro": "no"}, "agree": 0.6667, "kind": "Dockerfile or docker compose file", "reason": "contested: Whether using a minimal base image like alpine is considered best practice depends on the specific use case and security requirements"}
```

**c003196-0** (change-type, commit message and unified diff) → `bugfix`

```text
Fixed incorrect volume mounting in docker-compose

diff --git a/docker-compose.yml b/docker-compose.yml
index 9e2db41..f3a8c2e 100644
--- a/docker-compose.yml
+++ b/docker-compose.yml
@@ -4,7 +4,7 @@
 version: '3.8'

 services:
-  db:
+  database:
    image: postgres:13
    volumes:
      - pgdata:/var/lib/postgresql/data
```
```json
{"id": "c003196-0", "task": "change-type", "options": ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"], "answer": "bugfix", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "bugfix", "allenai/Olmo-3-7B-Instruct": "bugfix", "ibm-granite/granite-4.0-micro": "bugfix"}, "agree": 1.0, "kind": "commit message and unified diff"}
```

**c001936-0** (change-type, commit message and unified diff) → `bugfix`

```text
Fix incorrect user authentication redirect URL

diff --git a/app/controllers/sessions_controller.rb b/app/controllers/sessions_controller.rb
index 8f0b3d8..2f3e5b0 100644
--- a/app/controllers/sessions_controller.rb
+++ b/app/controllers/sessions_controller.rb
@@ -17,7 +17,7 @@ class SessionsController < ApplicationController
   def create
     user = User.find_by(email: params[:session][:email].downcase)
     if user && user.authenticate(params[:session][:password])
-      redirect_to user_path(user), notice: "Signed in successfully."
+      redirect_to account_path(user), notice: "Signed in successfully."
     else
       flash.now[:alert] = "Invalid email or password."
       render :new
```
```json
{"id": "c001936-0", "task": "change-type", "options": ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"], "answer": "bugfix", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "bugfix", "allenai/Olmo-3-7B-Instruct": "bugfix", "ibm-granite/granite-4.0-micro": "bugfix"}, "agree": 1.0, "kind": "commit message and unified diff"}
```

**r000243-0** (risk-level, infrastructure change (Terraform or Kubernetes) shown as a diff or plan) → `low`

```text
The following change introduces a new Kubernetes ConfigMap to store default retry configurations for system components, ensuring consistent retry behavior across services without affecting existing configurations.

- Create a new ConfigMap named `retry-configs` in the `default` namespace.
- Add a key-value pair `default-retry-requests: "3"` to define the number of retries for HTTP requests.
- Ensure the ConfigMap is mounted into relevant deployments via a volume mount in the pod spec.
- Update the `volumeMounts` section of the deployment YAML files for affected services (e.g., `api-gateway`, `data-ingester`).
- Ensure the ConfigMap is referenced in the `volumes` section of the deployment YAML.
- No changes to existing services or data storage are required.
- The change does not affect user-facing behavior or data integrity.
- All changes are isolated to the Kubernetes configuration and do not require redeployment of existing services.
```
```json
{"id": "r000243-0", "task": "risk-level", "options": ["low", "medium", "high"], "answer": "low", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "low", "allenai/Olmo-3-7B-Instruct": "low", "ibm-granite/granite-4.0-micro": "low"}, "agree": 1.0, "kind": "infrastructure change (Terraform or Kubernetes) shown as a diff or plan"}
```

**r001553-0** (risk-level, configuration change shown as a diff) → `Ambiguous Input`

```text
diff --git a/AppCode/UI/NotificationManager.swift b/AppCode/UI/NotificationManager.swift
index 1234567..89abcdef 100644
--- a/AppCode/UI/NotificationManager.swift
+++ b/AppCode/UI/NotificationManager.swift
@@ -42,7 +42,7 @@ class NotificationManager {
         if let existingSettings = SettingsManager.shared.getPushNotificationsSettings() {
             let isEnabled = existingSettings.isEnabled
             let badgeCount = existingSettings.badgeCount
-            if isEnabled && badgeCount > 10 {
+            if isEnabled && badgeCount > 20 {
                 self.sendPushNotification(message)
             }
         }
```
```json
{"id": "r001553-0", "task": "risk-level", "options": ["low", "medium", "high"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "medium", "allenai/Olmo-3-7B-Instruct": "high", "ibm-granite/granite-4.0-micro": "medium"}, "agree": 0.6667, "kind": "configuration change shown as a diff", "reason": "mixed: its risk depends on facts that are not shown (traffic, how widely the code is used, whether backups exist), so it could reasonably be judged high or medium"}
```
<!-- end generated -->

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

## Known issues in v1 (independent verification, 2026-11-19)

v1.1 (2026-11-26) addresses the gate, change-type and risk-level issues below with program-labelled
items, a held-out probe set and a risk-level cue strip: see docs/DATASET_V1_1.md.

An independent verifier read 64 rows and checked every split. Schema, splits and leakage pass (0 shared
cells or groups across splits, 0 duplicate texts). Observed label error: gate and change-type about 2 %
(1 of 49), risk-level about 20 % (3 of 15).

- **risk-level is experimental in v1.** The writer planted rubric wording ("outage", "data loss",
  "thousands of users" in many high rows; "easily reverted" in low rows), so a model can learn the cue
  words instead of reading the change. Its val split has no "medium" and its test split no "low" (the
  pack split is by domain x label), so per-class metrics are not meaningful. Fix in v1.1: strip
  self-describing sentences, re-filter, split packs by domain and stratify by label.
- **change-type is imbalanced:** docs 8 and refactor 21 train rows (unanimity kept 3 % and 9 % of those
  candidates); a first-line keyword rule scores about 75 %, so the commit message is a shortcut. Fix in
  v1.1: more docs/refactor items, messages that do not name the change type.
- **Gate items lean easy:** many "no" answers are near-miss value mismatches; expect test accuracy to
  overstate real-world ability. Gate ambiguous share is 7.6-9 % (target 10-15 %).
- **Long inputs:** about 23 % of gate rows exceed the 470-token text cap; the engine keeps the question
  plus the head and tail of the context, so evidence in the middle can be cut.
- Licence-file items share MIT/Apache boilerplate across splits (no question overlap).
