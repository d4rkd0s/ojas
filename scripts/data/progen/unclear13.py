# SPDX-License-Identifier: CC0-1.0
"""Family `unclear13` (v1.3, docs/rounds/v1.3.md): ambiguous twins in the v1 real-world formats.

v1.2.1 answered 109 of the 154 unclear v1-test questions. Most are questions the text cannot settle:
whether a change is safe at peak traffic, whether a job ran last night, whether a team approved it.
The v1.1 program families carry no Ambiguous Input rows at all, so the model rarely sees "the answer
is not in here" outside two v1.2 families.

Each twin keeps a real v1-format context from the training data and asks a question whose answer
depends on something the text cannot show (production state, people, process, the future, files not
shown). The label is Ambiguous Input by construction. The context's own clear question stays in the
data beside it, so the model learns what the artifact does and does not say, not a question style.

Held out first: contexts are split by their `group` id (hash), so no test or probe context is ever
trained on. The test uses the training templates; the probe uses templates never trained on.
Every template is checked by hand to need information outside any artifact it can be paired with.
"""

from __future__ import annotations

import hashlib
import random

AMB = "Ambiguous Input"

# Asked of any artifact. Each needs a fact outside the text: who, when, where it runs, what happened.
GENERIC = [
    "Has this been approved by the security team?",
    "Will this be deployed before the end of the week?",
    "Is this safe to roll out during peak traffic?",
    "Did the author run the full test suite locally first?",
    "Is this change already running in production?",
    "Will customers notice this change?",
    "Is the on-call engineer aware of this?",
    "Has this exact problem happened before on this team?",
    "Is this part of the current sprint's planned work?",
    "Will this pass code review without changes?",
    "Was this caused by last night's deploy?",
    "Is this the only place in the codebase that needs this change?",
    "Does the production environment use the same settings as shown here?",
    "Will this break any existing dashboards or reports?",
    "Is the team that owns this still actively maintaining it?",
    "Has legal reviewed this?",
]

# Format-specific, keyed by words in the v1 `kind`. Same rule: the artifact cannot contain the answer.
BY_KIND = {
    "diff": ["Was this diff written in response to a customer complaint?",
             "Are there other open pull requests that conflict with this diff?",
             "Will this diff be reverted within a month?"],
    "SQL": ["Will this migration finish in under a minute on the production database?",
            "Does the production table already contain rows that would violate this?",
            "Is there a recent backup of this database?"],
    "log": ["Did this error affect paying customers?", "Has this error been reported by users?",
            "Is the service still failing right now?"],
    "trace": ["Is this bug already fixed on the main branch?", "Did this crash affect paying customers?",
              "Is the service still failing right now?"],
    "test": ["Are these tests flaky on other machines?", "Will this run pass if it is retried?",
             "Did the same tests pass on the main branch today?"],
    "CI": ["Will rerunning this job make it pass?", "Did the previous run of this pipeline succeed?",
           "Is the CI runner short on disk space?"],
    "Dockerfile": ["Does the built image pass the company's vulnerability scan?",
                   "Is this image already pushed to the production registry?"],
    "Kubernetes": ["Does the cluster have enough free capacity to schedule these pods?",
                   "Is this manifest already applied to the production cluster?"],
    "Terraform": ["Will this apply finish in under ten minutes?", "Has this plan already been applied?"],
    "cron": ["Did this job run successfully last night?", "Is the host running this schedule in UTC?"],
    "API": ["Is this endpoint used by the mobile app?", "Do any external partners call this API?"],
    "license": ["Has legal approved these licenses for distribution?",
                "Does the company already ship software under these licenses?"],
    "profiler": ["Is this performance acceptable to users?", "Was this measured on production hardware?"],
    "security": ["Has this finding been accepted as a known risk?", "Is the flagged code reachable in production?"],
    "configuration": ["Is this the configuration the production servers actually load?",
                      "Was this setting changed recently?"],
    "dependency": ["Are these the newest versions published upstream?",
                   "Does the production build install exactly these versions?"],
    "issue": ["Has this issue been assigned to someone?", "Will this be fixed in the next release?"],
    "pull request": ["Has this pull request been approved by a maintainer?",
                     "Will this be merged before the release branch is cut?"],
    "source code": ["Is this function called anywhere else in the codebase?", "Is this code covered by tests elsewhere?"],
}

# Never trained on: the probe asks these, on held-out contexts only.
PROBE = [
    "Has the product manager signed off on this?",
    "Will this still be in place a year from now?",
    "Is the person who wrote this still on the team?",
    "Did this go through a staging environment first?",
    "Is this the root cause of the outage reported this morning?",
    "Will this cost more to run next month?",
    "Has anyone complained about this yet?",
    "Was this tested on Windows as well?",
    "Is the database this points at the primary or a replica?",
    "Are there customers relying on the old behavior?",
]


def templates_for(kind: str) -> list[str]:
    extra = [q for key, qs in BY_KIND.items() if key.lower() in kind.lower() for q in qs]
    return GENERIC + extra


def held_out(group: str, share: float = 0.08) -> bool:
    """Deterministic context split: True for the held-out share of groups (test and probe only)."""
    return int(hashlib.sha256(f"unclear13|{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def is_v1_format(row: dict) -> bool:
    kind = row.get("kind") or ""
    return row["task"] == "gate" and not kind.startswith(("progen", "probe")) and bool(row.get("group"))


def twin(row: dict, question: str, context: str, where: str, n: int, split: str, tmpl: str) -> dict:
    text = f"{question}\n\n{context}" if where == "first" else f"{context}\n\n{question}"
    return {
        "id": f"u13-{split}-{n:05d}",
        "task": "gate",
        "text": text,
        "options": ["yes", "no"],
        "answer": AMB,
        "ambiguous": True,
        "teachers": {},
        "agree": 1.0,
        "kind": row["kind"],
        "source": "progen:unclear13@1.3.0 CC0 (context from " + str(row.get("source", "v1")) + ")",
        "label_source": "program",
        "family": "unclear13",
        "variant": f"unclear13:{split}:{tmpl}",
        "group": row["group"],
        "pair": row["id"],
        "pair_role": "ambiguous",
        "origin": "v1.3-progen",
    }


def build(rows: list[dict], split_question, n_train: int, n_test: int, n_probe: int, n_val: int,
          seed: int = 13) -> dict[str, list[dict]]:
    """rows: v1.2.1 train rows. -> {"train", "val", "test", "probe", "held_out_ids"}.

    Train and val twins come from kept groups (one twin per context). Test and probe hold the
    held-out groups: each pair is the original clear row plus its twin (train templates for test,
    PROBE templates for probe). held_out_ids lists the original rows to drop from v1.3 train.
    """
    rng = random.Random(f"{seed}|unclear13")
    by_group: dict[str, dict] = {}
    for r in rows:
        if is_v1_format(r) and r["answer"] != AMB and r["group"] not in by_group:
            by_group[r["group"]] = r
    kept = [r for g, r in sorted(by_group.items()) if not held_out(g)]
    out_groups = {g for g in by_group if held_out(g)}
    held = [r for g, r in sorted(by_group.items()) if g in out_groups]
    rng.shuffle(kept)
    rng.shuffle(held)
    res: dict[str, list] = {"train": [], "val": [], "test": [], "probe": []}

    def make(r, split, pool, n):
        q, ctx, where = split_question(r["text"])
        tmpl = rng.choice(pool)
        return twin(r, tmpl, ctx, where, n, split, hashlib.sha256(tmpl.encode()).hexdigest()[:6])

    for r in kept[:n_train]:
        res["train"].append(make(r, "train", templates_for(r["kind"]), len(res["train"])))
    for r in kept[n_train:n_train + n_val]:
        res["val"].append(make(r, "val", templates_for(r["kind"]), len(res["val"])))
    for i, r in enumerate(held[:n_test + n_probe]):
        split = "test" if i < n_test else "probe"
        pool = templates_for(r["kind"]) if split == "test" else PROBE
        t = make(r, split, pool, len(res[split]))
        clear = dict(r, pair=t["id"], pair_role="answerable")
        res[split] += [clear, t]
    res["held_out_ids"] = sorted(r["id"] for r in rows if is_v1_format(r) and r["group"] in out_groups)
    return res
