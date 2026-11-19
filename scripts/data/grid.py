# SPDX-License-Identifier: CC0-1.0
"""Topic grid and deterministic item specs for the Ojas v0.1 gate dataset (workstream B).

Every generation group is defined only by its index: `gate_spec(i)`, `pack_spec(task, i)` rebuild
the same spec on every run, so generation can resume after a crash or a box power-off. The split
(train/val/test) is decided by the group's *cell* (domain x artifact kind for the gate, domain x
label for packs), so test items come from cells the model never trained on, not paraphrases.
"""

from __future__ import annotations

import hashlib
import random

DOMAINS = [
    "Python web backends (Django, Flask, FastAPI)",
    "JavaScript and TypeScript frontends (React, Vue, Svelte)",
    "Node.js services (Express, NestJS)",
    "Go services and CLIs",
    "Rust crates and services",
    "Java and Kotlin backends (Spring Boot, Gradle, Maven)",
    "C# and .NET services",
    "C and C++ systems code (CMake, POSIX)",
    "Ruby on Rails applications",
    "PHP applications (Laravel, Symfony)",
    "iOS apps in Swift",
    "Android apps in Kotlin",
    "shell scripting and Unix tooling",
    "relational databases (PostgreSQL, MySQL, SQLite)",
    "NoSQL stores and caches (MongoDB, Redis, DynamoDB)",
    "Docker images and docker compose",
    "Kubernetes and Helm",
    "Terraform and AWS infrastructure",
    "CI/CD pipelines (GitHub Actions, GitLab CI, Jenkins)",
    "application security (injection, XSS, secrets, TLS)",
    "authentication and authorization (OAuth2, JWT, sessions, RBAC)",
    "automated testing (unit, integration, flaky tests, mocks)",
    "REST and GraphQL APIs (OpenAPI, versioning, pagination)",
    "gRPC and protobuf services",
    "performance, profiling and memory usage",
    "concurrency, threads and async code",
    "logging, metrics and tracing (Prometheus, OpenTelemetry)",
    "dependency management and semantic versioning",
    "open-source licensing and compliance",
    "git history, branching and merges",
    "networking, HTTP, DNS, nginx and load balancers",
    "data pipelines (pandas, Spark, Airflow, dbt)",
    "machine learning engineering (PyTorch, model serving)",
    "message queues and streaming (Kafka, RabbitMQ, SQS)",
    "caching layers and CDNs",
    "frontend build tooling (npm, Vite, webpack, bundling)",
    "embedded firmware and IoT devices",
    "serverless functions (AWS Lambda, Cloud Functions)",
    "error handling, retries and reliability",
    "accessibility and internationalization",
]

GATE_KINDS = [
    "unified diff",
    "application log excerpt",
    "configuration file",
    "issue or bug report body",
    "SQL migration",
    "CI job output",
    "dependency manifest (package.json, requirements.txt, go.mod, Cargo.toml, pom.xml or similar)",
    "stack trace with surrounding log lines",
    "source code snippet",
    "test run output",
    "API request and response, or an API spec excerpt",
    "Dockerfile or docker compose file",
    "Kubernetes manifest or Helm values",
    "Terraform configuration or terraform plan output",
    "pull request description with a short diff",
    "license file or license headers with a dependency list",
    "terminal session output",
    "profiler or benchmark output",
    "security scanner or linter report",
    "cron, systemd or scheduler configuration",
]

ANGLES = [
    "does it introduce a bug", "is it a breaking change for callers", "is there a security problem",
    "is it backward compatible", "would the tests catch the problem", "would this fail in CI",
    "does the config enable or disable a specific behaviour", "is a stated root cause correct",
    "is the migration reversible", "does it lock or rewrite a large table", "is there a performance regression",
    "are the licences compatible", "is the code thread-safe", "is the operation idempotent",
    "does the error point to a specific cause", "does a version satisfy a constraint",
    "is the output deterministic", "is a resource leaked", "is input validated",
    "does a value fall within a limit", "does the change match its description",
    "is a deprecated API used", "will a request be retried", "is data lost or truncated",
    "is the right environment or region targeted", "does a test actually assert the behaviour",
    "is a secret exposed", "is an index used", "does the timeout or limit apply",
    "is the edge case (empty, null, zero, unicode) handled",
]

AMBIG_TYPES = [
    ("underspecified", "it uses a vague term with no stated threshold or criterion (for example "
     "'fast enough', 'too large', 'clean', 'safe', 'reasonable'), so yes and no are both defensible"),
    ("missing-context", "the answer depends on something that is not shown in the artifact (another "
     "file, the production environment, traffic numbers, team policy, the caller's intent)"),
    ("contested", "experienced engineers would genuinely disagree on the answer; it is a judgement "
     "call with real trade-offs on both sides"),
]

# (name, approx context tokens, approx lines, writer max_tokens)
LENGTHS = [
    ("short", "80-200", "5-15", 1200),
    ("medium", "200-450", "15-35", 1600),
    ("long", "450-900", "35-70", 2300),
    ("xlong", "900-1800", "70-140", 3400),
]
LENGTH_WEIGHTS = [27, 42, 27, 4]  # xlong cut from 8 to 4 after chunk 0 (throughput; see DATASET.md)

CHANGE_TYPES = {
    "feature": "adds new user-facing or API functionality",
    "bugfix": "fixes incorrect behaviour",
    "refactor": "restructures code without changing behaviour",
    "docs": "changes documentation or comments only",
    "test": "adds or changes tests only",
    "build": "changes the build system, packaging, CI or dependencies",
    "chore": "routine maintenance: formatting, renames, config housekeeping, version bumps",
    "perf": "makes code faster or use fewer resources without changing behaviour",
    "security": "fixes or hardens against a security weakness",
}

RISK_LEVELS = {
    "low": "small, isolated and easily reverted; no data, security or user-visible impact",
    "medium": "touches shared code or behaviour users notice; limited blast radius; reversible with some effort",
    "high": "can cause outages, data loss, security exposure or irreversible changes; affects many users or critical systems",
}

RISK_KINDS = [
    "unified diff with a commit message", "SQL migration", "configuration change shown as a diff",
    "infrastructure change (Terraform or Kubernetes) shown as a diff or plan",
    "dependency upgrade shown as a manifest diff", "deployment or rollout plan written by an engineer",
]

PACK_AMBIG = {
    "change-type": "it mixes two kinds of change ({a} and {b}) in roughly equal measure, so the primary type is unclear",
    "risk-level": "its risk depends on facts that are not shown (traffic, how widely the code is used, whether backups exist), so it could reasonably be judged {a} or {b}",
}


def _h(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16**12


def split_of(cell: str) -> str:
    """Held-out by cell: ~9 % test, ~4.5 % val, rest train (hash, so stable and seedless)."""
    x = _h("ojas-v1-split:" + cell)
    if x < 0.09:
        return "test"
    if x < 0.135:
        return "val"
    return "train"


def gate_spec(i: int, ambig_rate: float = 0.7) -> dict:
    r = random.Random(f"ojas-v1-gate-{i}")
    domain = r.choice(DOMAINS)
    kind = r.choice(GATE_KINDS)
    length = r.choices(LENGTHS, weights=LENGTH_WEIGHTS)[0]
    angles = r.sample(ANGLES, 3)
    ambig = r.choice(AMBIG_TYPES) if r.random() < ambig_rate else None
    cell = f"gate|{domain}|{kind}"
    return {
        "group": f"g{i:06d}", "task": "gate", "domain": domain, "kind": kind, "length": length[0],
        "tokens": length[1], "lines": length[2], "max_tokens": length[3], "angles": angles,
        "ambig": ambig[0] if ambig else None, "ambig_desc": ambig[1] if ambig else None,
        "cell": cell, "split": split_of(cell), "q_first": r.random() < 0.8,
    }


def pack_spec(task: str, i: int, ambig_rate: float = 0.15) -> dict:
    r = random.Random(f"ojas-v1-{task}-{i}")
    labels = list(CHANGE_TYPES if task == "change-type" else RISK_LEVELS)
    domain = r.choice(DOMAINS)
    label = labels[i % len(labels)]  # exact class balance before filtering
    length = r.choices(LENGTHS[:3], weights=[45, 45, 10])[0]
    kind = "commit message and unified diff" if task == "change-type" else r.choice(RISK_KINDS)
    ambig = None
    if r.random() < ambig_rate:
        if task == "change-type":
            other = r.choice([x for x in labels if x != label])
        else:
            other = {"low": "medium", "medium": r.choice(["low", "high"]), "high": "medium"}[label]
        ambig = PACK_AMBIG[task].format(a=label, b=other)
    cell = f"{task}|{domain}|{label}"
    return {
        "group": f"{'c' if task == 'change-type' else 'r'}{i:06d}", "task": task, "domain": domain,
        "kind": kind, "label": label, "length": length[0], "tokens": length[1], "lines": length[2],
        "max_tokens": length[3], "ambig": "mixed" if ambig else None, "ambig_desc": ambig,
        "cell": cell, "split": split_of(cell),
    }


def options_for(task: str) -> list[str]:
    if task == "gate":
        return ["yes", "no"]
    return list(CHANGE_TYPES if task == "change-type" else RISK_LEVELS)


def descriptions_for(task: str) -> dict[str, str]:
    return dict(CHANGE_TYPES if task == "change-type" else RISK_LEVELS)
