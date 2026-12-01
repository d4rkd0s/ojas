# Changelog

Ojas is released slowly, in small versions. Each release lists what changed and its measured before and
after (docs/EVAL.md).

## v1.2.1 (2026-12-01)

mini v1.2.1: level with v1.1 on the v1 test at equal coverage, better on every newer set (v1.2 test +18
points, caller labels +27 points on unseen label sets, 1 confident error in 21 hand checks against 4).
Released after the release gate was changed (Logan, 2026-12-01) to compare models at matched coverage, the
same share of questions answered: at v1.1's coverage mini v1.2.1 is equal or better on all five gold sets
(docs/eval/v1.2.1/gate.md). nano held. Installs from v1.1.0 upgrade on first use (install record with
sha256 per file).

## v1.2 (2026-11-30, not released)

Trained and measured, held back: big gains on new change-reasoning families and caller labels, but mini fell
below the accuracy band on the v1 test, the caller-label threshold tuned to 1.00, and nano kept an early
checkpoint. See docs/EVAL.md (v1.2) and NEXT.md (v1.2.1).

## v1.1.0 (2026-11-29)

First public release.

- **Model:** `ojas-gate-mini` v1.1 (360M parameters, fine-tuned from SmolLM2-360M-Instruct). Continued
  from v1 on dataset v1.1: 14,000 yes/no questions whose answers a program computes from a real artifact
  (signatures, test logs, files touched, SQL, dependencies, config, public API, stack traces), 2,502
  program-labelled change-type items and a replay of v1 data.
- **Measured:** on a 608-question probe of unseen languages, formats and wording, right 90.8 % of the time
  it answers (v1: 58.5 %), answering 93 %; v1 test held at 90.8 %; 15 of 16 hand spot-checks.
- **Download on first use** from this release, sha256-verified; `ojas download` fetches ahead of time;
  `OJAS_OFFLINE=1` keeps Ojas off the network.
- **Piped context:** `git diff | ojas gate "Does this diff change a public API?"`.
- **Default model is mini on every machine.** The smaller `ojas-gate-nano` is held until v1.2.
- **Known limits:** labels you supply yourself for issue text; one pytest log layout ("3 failed" without a
  FAILURES section); "files touched" questions are the weakest family (83 % on the probe); CPU speed on
  long input (a speed update is planned).

## v1 (2026-11-20, not released)

First trained models (nano and mini) on dataset v1. Passed its own test set but failed real-world change
questions; see docs/EVAL.md and the v1.1 notes above.
