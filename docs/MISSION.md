# Ojas — mission and scope

Set by Logan in an interview on 2026-11-18. This file outranks PLAN.md where they differ.

## Mission

> **Ojas gives any program or agent a fast, honest yes, no, or label, with its confidence,
> on any machine, free forever.**

Ojas (ओजस्, "vigour") is a local **decision engine**, inspired by Jev (TypeSafe AI's System One model).
It never writes prose. It reads a technical question, weighs the allowed answers, and returns a choice
with a probability, or says it is unsure. Everything is CC0.

## What Ojas does

| | Decision |
|---|---|
| **Primary** | **Yes/no gates.** A fully packed technical question (question plus its context: a diff, a log excerpt, an issue body) returns `yes` or `no` with a confidence. |
| **Secondary** | **Labels and categories.** Built-in label packs trained ahead of time (for example change type or risk level), plus caller-supplied labels for anything else. |
| **Always** | **Ambiguous Input.** When confidence drops below a threshold, Ojas abstains and says so, with the probabilities, so the caller thinks harder itself. |

## What Ojas does not do
- **No free text.** The 2–3 sentence answer mode is retired as research: at 135M–360M parameters the
  sentences are fluent but shallow (70–72 % format compliance, thin content, 2026-11-18 tests).
  Its data pipeline, filters and test box carry over to decision training.
- **No triage.** Prioritising and routing work needs judgement and knowledge; leave it to larger models
  such as Claude Haiku or OpenAI's nano tier.
- **No command, tool or code-routing picks.** Ojas decides technical questions, not which CLI to run
  or which file to edit.

## Who calls it
Everyone, through one tool: AI agents (via MCP), developers (CLI), scripts and CI (CLI or Python API).

```
ojas gate "Does this diff change a public API? <diff>"         -> yes 0.94
ojas label --pack change-type "<commit message and diff>"       -> refactor 0.81
ojas label --labels bug,feature,docs "<issue text>"             -> bug 0.77
ojas gate "Is this migration reversible? <sql>"                 -> Ambiguous Input (yes 0.52, no 0.48)
```

## Targets

| Target | Value |
|---|---|
| Speed | **Under 1 second per decision on any machine**, old SSE-only Celerons included |
| Input size | **Measured, not guessed:** test accuracy and latency across input lengths, then set a safe maximum where quality holds and the 1-second goal survives |
| Quality bar to go public | **Data-driven, never one metric.** Read together: accuracy on answered questions (target band 90–95 %), abstain rate, calibration (does 0.9 confidence mean right 9 times in 10), and agreement with a Haiku-class baseline on the same gold set |
| Ground truth | Open-weight teachers (Qwen, gpt-oss, DeepSeek) answer independently; keep only items where they agree. CC0. Claude and GPT are never a label source or judge; a Haiku-class model may only be **measured** against the same gold labels as a baseline |
| Go public | When the yes/no gate meets the quality bar and the CLI works end to end |

## Roadmap

1. **Input-size study.** Accuracy and latency versus input length on the GPU box and on a CPU-only
   run that stands in for an old Celeron; pick the safe maximum.
2. **Gate dataset v1.** CC0 synthetic yes/no technical questions with packed context, cross-checked by
   open teachers, plus deliberately ambiguous items so the model learns to abstain.
3. **Train the gate.** Score `yes` / `no` in one pass from the trained model; train with cross-entropy
   over the options so confidences are calibrated; tune the abstain threshold on held-out data.
4. **Eval harness.** Accuracy when answering, abstain rate, calibration error, latency per tier, base
   model and Haiku-class baseline side by side. A release is a data-driven call on all of them.
5. **Labels.** Built-in packs first (change type, risk level), then caller-supplied labels with
   full-option scoring against a cached prefix so multi-word labels work.
6. **Ship the tool.** `ojas gate`, `ojas label`, Python API, MCP server; GGUF on weak CPUs, MLX on Macs.
7. **Go public** when the bar in Targets is met.

## Status (2026-11-25)

Steps 1-6 are built and merged. v1 models: ojas-gate-nano (135M) and ojas-gate-mini (360M), trained on
dataset v1 (21,494 items). On the held-out test set both are inside the 90-95 % answered-accuracy band
(mini 91.6 %, nano 91.0 %) with calibration error under 0.02 on the GPU; see docs/EVAL.md. Hand tests show
they do not yet reason about what a change does (a real signature change was answered "no"), because the
dataset's "no" items are mostly easy value mismatches. So step 7 waits for v1.1: code-labelled
change-reasoning data plus a real-world probe set that joins the release bar. Speed: under 1 s for short
input everywhere measured except old no-AVX PCs; full 470-token input takes about 1 s (nano) on a 4-core
CPU.

## Status (2026-11-26, v1.1)

v1.1 fixed the v1 blind spot: on a held-out probe of unseen formats mini v1.1 is right 90.8 % of the time it
answers (v1: 58.5 %), and 15 of 16 hand spot-checks (v1: 11). nano v1.1 reaches 87.7 % on the probe, just under
the band. Per the sizes decision, mini is the release candidate for every machine where it is fast enough;
nano follows when it passes the probe. Remaining go-public work is release plumbing (model hosting and
download, PyPI, repo clean-up), listed in NEXT.md.

## Status (2026-11-30, v1.2 held)

v1.1.0 is public (mini). v1.2 improved the new change-reasoning families and caller labels but regressed
on the v1 test and shipped a broken caller-label threshold, so it is held; v1.2.1 fixes training and
tuning (NEXT.md).

## Status (2026-11-30, v1.2.1)

v1.1.0 is public. mini v1.2.1 is the best model so far on every set except the original v1 test, where it is
level with v1.1 at the same coverage; the release gate as written fails it by 0.2 points. Release waits for
the owner's call on the gate rule.

