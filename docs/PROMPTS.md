# Ojas — session prompts

Paste the compact prompt first to orient a fresh session, then the work prompt to start the build.

## 1. Compact prompt

```
Context: Ojas (ओजस्, Sanskrit "vital golden life essence"), my local AI project.
Repo: private GitHub d4rkd0s/ojas, local ~/Projects/ojas, all work on main. Read docs/MISSION.md first
(it outranks PLAN.md), then PLAN.md (decisions + test results) and NEXT.md (runbooks).

Mission: "Ojas gives any program or agent a fast, honest yes, no, or label, with its confidence,
on any machine, free forever." A Jev-inspired local DECISION ENGINE (Jev = TypeSafe AI's System One
model: no text generation, probabilities over the allowed choices in one pass).
- Primary: yes/no gates on fully packed technical questions (question + diff/log/issue) -> yes/no + confidence.
- Secondary: labels/categories, built-in label packs AND caller-supplied labels.
- Always: "Ambiguous Input" abstain when confidence is too low.
- Not in scope: free text (the old 2-3 sentence mode is retired research), triage (leave to Haiku-class
  models), command/tool/code-routing picks.
- Callers: AI agents (MCP), developers (CLI), scripts/CI (CLI + Python API).
- Targets: under 1 second per decision on any machine down to SSE-only Celerons; safe max input size
  set by measurement; go public when the gate meets a data-driven bar (90-95% accuracy when answering,
  abstain rate, calibration, vs a Haiku-class baseline that is MEASURED only).

Locked rules: CC0-1.0 on everything (code, data, weights). No Claude or GPT outputs in training data or
as judges/labelers (their terms forbid it); open teachers only (Qwen, gpt-oss, DeepSeek, OLMo, Granite),
keep items where independent teachers agree. Third-party data keeps its own license.

State (2026-11-18): 3,384 terse SFT pairs from OASST2 (data/, gitignored). First fine-tunes ojas-nano
(SmolLM2-135M) and ojas-mini (360M): 70-72% format compliance vs 6-16% base. Zero-shot choice scoring
is 3.5-4.8x faster than generation and never invalid, but near chance accuracy: the engine must be
TRAINED to decide. Base models: SmolLM2 135M/360M (Apache-2.0); inference target llama.cpp GGUF on CPUs
(Q4_0 on SSE-only, Q8_0 elsewhere), MLX on Macs.

Compute: GPU test box EC2 g5.xlarge (A10G 24 GB) i-05f2b80545ebd7ccd, driven by bin/ojas-box
start|stop|status|ssh|push|pull. ~$1.02/h running, ~$6/month stopped. Auto-off: EventBridge nightly
stop 02:00 Chicago, 30-min idle alarm, 4-hour boot cap. MLX CUDA works there (venv activate sets
LD_LIBRARY_PATH for NVIDIA libs). Always stop the box when done. Keep this Mac's memory free.
```

## 2. Work prompt

```
Build Ojas v0.1 end to end: the roadmap in docs/MISSION.md, steps 1-6. Use a workflow and fan out Opus
subagents to swarm the build, test and validation in parallel. You orchestrate and verify; workers build.

Workstreams (one subagent each, run in parallel where they don't depend on each other):
A. Input-size study: accuracy and latency vs input length (128 to 8k tokens) for nano and mini, on the
   GPU box and CPU-only; recommend the safe maximum that keeps quality and the 1-second goal.
B. Gate dataset v1: CC0 synthetic yes/no technical questions with packed context (diffs, logs, configs,
   issues), plus deliberately ambiguous items. Generate with 2-3 open teachers on the box (vLLM or MLX
   CUDA; e.g. gpt-oss-20b, Qwen3-8B, a DeepSeek distill), keep only items where they agree, write a
   dataset card. Target 20k+ items, held-out test split never trained on.
C. Train the gate: one-pass yes/no scoring from nano and mini, cross-entropy over the options so the
   confidence is calibrated, tune the Ambiguous Input threshold on held-out data.
D. Eval harness (make eval): accuracy when answering, abstain rate, calibration error, latency per tier,
   base model side by side; a Haiku-class baseline only if an API key exists, measured on the same gold
   set, never used as a labeler. Write docs/EVAL.md with the numbers.
E. Labels: two built-in packs (change-type, risk-level) and caller-supplied labels with full-option
   scoring against a cached prefix so multi-word labels work.
F. Ship the tool: `ojas gate`, `ojas label`, Python API, a small MCP server; GGUF export and a llama.cpp
   CPU path; prove an SSE-only CPU path works (e.g. QEMU -cpu Westmere) even if timing there is
   only indicative.

Validation: for every workstream, a separate verifier subagent re-runs the work from scratch and tries
to break its claims. Accept nothing on a worker's word; check the artifact yourself before merging.

Rules:
- Read docs/MISSION.md, PLAN.md and NEXT.md first. CC0 everything. No Claude or GPT outputs in data or
  as judges. Open teachers only.
- Heavy compute runs on the EC2 box via bin/ojas-box, not this Mac. GPU budget for this push: up to
  20 box-hours (~$20); report estimated vs actual. Stop the box whenever no job is running, and always
  at the end; verify it shows "stopped".
- Every long job: named process, hard time limit, output to a capped log file; nothing left running.
- Git: one branch + worktree per workstream, merge to main when its verifier passes, delete the branch
  and worktree, pull the local checkout, run repo-sync. Never leave branches behind.
- Only stop for me if you need more than the GPU budget, want to make the repo public, or need the
  PyPI token. Otherwise make the call, note it, and keep going.

Done when: `ojas gate` and `ojas label` work from the CLI, the Python API and MCP on this Mac and in a
CPU-only Linux run; make eval produces docs/EVAL.md with every metric above; tests pass; MISSION, PLAN
and NEXT are updated; the box is stopped. End with a short report, answers to my questions last.
```
