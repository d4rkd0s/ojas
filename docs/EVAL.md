# Ojas evaluation

Generated 2026-11-25 22:00 UTC by `scripts/eval/run_eval.py --merge data/eval/gpu.json data/eval/cpu.json` (models trained 2026-11-20; eval 2026-11-25).

- Gold set: `data/v1/test.jsonl`, 1826 items, sha256 `b3a6b377efa95891...`
- Items per task: gate 1695 (135 ambiguous), change-type 116 (17 ambiguous), risk-level 15 (2 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G; Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## v1.2.1 (2026-11-30)

v1.2.1 = v1.2's data plus more v1 replay (40 % of training rows), checkpoints chosen by validation accuracy
(`--select-by acc`), and a guarded threshold sweep (cap 0.95; caller labels must answer at least half of
validation). Continued from v1.1. Reports, release gate and spot-check: docs/eval/v1.2.1/.

### Progress across versions (mini, right when it answers; coverage in brackets)

| Gold set | v1 | v1.1 | v1.2 | **v1.2.1** |
|---|---|---|---|---|
| v1 test (1,695) | 91.6 % (91) | 90.8 % (96) | 88.9 % (99) | 89.8 % (99) |
| v1 test at 96 % coverage (same share answered) | | 90.8 % | | **90.9 %** |
| v1.1 test (1,408) | | 95.7 % (98) | 96.1 % (99.5) | **97.3 %** (99) |
| v1.1 probe (608, unseen formats) | 58.5 % (69) | 90.8 % (93) | 90.0 % (98) | 89.9 % (98) |
| v1.2 test (1,140, new families) | | 73.8 % (90) | 93.4 % (83) | 92.0 % (85) |
| v1.2 probe (432, unseen formats) | | 76.8 % (86) | 88.5 % (90) | **88.5 %** (93) |
| caller labels, unseen label sets (v1.2 probe) | | 65.2 % (92) | threshold bug | **91.8 %** (68) |
| hand spot-check (21): right / confidently wrong | | 17 / 4 | 16 / 3 | **18 / 1** |
| calibration error, v1 test | | 0.017 | 0.040 | 0.029 |

### Release gate, matched coverage (rule adopted 2026-12-01): mini PASS, nano FAIL

| Gold set | coverage (v1.1's) | mini v1.1 | mini v1.2.1 |
|---|---|---|---|
| v1 test | 96 % | 90.8 % | 90.9 % |
| v1.1 test | 98 % | 95.7 % | 97.5 % |
| v1.1 probe | 93 % | 90.8 % | 92.2 % |
| v1.2 test | 89 % | 73.8 % | 90.1 % |
| v1.2 probe | 86 % | 77.0 % | 91.9 % |

### First gate run (own-threshold rule): FAIL for both models

The gate compares each model at its own tuned threshold. mini v1.2.1 misses the v1-test floor by 0.2
points (89.8 % against 90 %) while answering 99 % of questions, against v1.1's 96 %. Compared at the same
coverage, the two are level on the v1 test (within 0.5 points from 70 % to 100 % coverage), and v1.2.1 is
better on every newer set. nano v1.2.1 fails clearly (86.4 % v1 test, 82.0 % v1.1 probe) and stays held.

Open decision (owner): either keep the gate as written (v1.2.1 not released; next step raises the
validation target so mini answers a little less), or compare at matched coverage from now on (then mini
v1.2.1 passes). The second rule was chosen after seeing this result; that is stated here on purpose.

## v1.2 (2026-11-30, not released)

v1.2 continued from v1.1 on dataset v1.2 (docs/DATASET_V1_2.md): new program-labelled families (test-log
layouts, files touched, knock-on effects, designed-ambiguous twins) and caller-label issue text, plus a
v1.1 replay. Trained on an NVIDIA L4 (mini 1 epoch, nano 2 epochs with early stopping). Reports:
docs/eval/v1.2/.

Gate, right when it answers (coverage in brackets):

| Gold set | mini v1.1 | mini v1.2 | nano v1.2 |
|---|---|---|---|
| v1 test (1,695) | **90.8 %** (96 %) | 88.9 % (99 %) | 87.5 % (91 %) |
| v1.1 test (1,408) | 95.7 % (98 %) | 96.1 % (99.5 %) | 92.8 % (88 %) |
| v1.1 probe (608, unseen formats) | 90.8 % (93 %) | 90.0 % (98 %) | 83.8 % (78 %) |
| v1.2 test (1,140, new families) | 73.8 % (90 %) | **93.4 %** (83 %) | 85.8 % (71 %) |
| v1.2 probe (432, unseen formats) | 76.8 % (86 %) | **88.5 %** (90 %) | 83.4 % (72 %) |
| hand spot-check (21) | 17 right, 4 confidently wrong | 16 right, 3 confidently wrong | 15 right, 1 confidently wrong |

Caller-supplied labels on unseen label sets (v1.2 probe, 72 clear + 8 ambiguous items), recomputed from the
per-item probabilities: mini v1.1 is right 65 % when it answers at threshold 0.7; mini v1.2 83 %, nano v1.2
87 %. The shipped v1.2 runs answered almost none of these because the tuned "label" threshold came out at
1.00 (a threshold-sweep bug on an easy validation set), so their reported label coverage is near zero.

Reading:
- Gains: the new families (+20 points for mini), caller labels (+18 points at a sane threshold), and the
  pytest progress-dots layout that v1.1 missed is now answered correctly.
- Regressions: mini fell to 88.9 % on the v1 test (below the 90-95 % band) and its v1-test calibration
  error rose from 0.018 to 0.040; "Does this diff only change test files?" on a tests-only diff turned
  from yes 0.62 to no 0.72; "Will this break any existing reports?" (reports not shown) is still a
  confident no.
- nano kept its update-400 checkpoint: early stopping and best-checkpoint selection use validation loss,
  which rose while accuracy kept climbing (0.84 at update 400, 0.89 at update 2,400).
- Verdict: v1.2 is not released. v1.1.0 stays the public model. Fixes are in NEXT.md (v1.2.1).

## v1.1 (2026-11-26): what changed

v1.1 continues training from the v1 weights on dataset v1.1 (docs/DATASET_V1_1.md): 14,000 yes/no items
whose answers a program computes from a real artifact (signatures, test logs, files touched, SQL, dependencies,
config, public API, stack traces), 2,502 program-labelled change-type items and a 9,000-row v1 replay. The
probe set (608 items) uses held-out languages, formats, wording and vocabulary and is never trained on.
Per-gold-set reports: docs/eval/v1.1/ (EVAL.v1test.md, EVAL.v11test.md, EVAL.probe.md, EVAL.cpu.md,
spot-check.txt).

Gate, right when it answers (coverage in brackets):

| Gold set | mini v1 | mini v1.1 | nano v1 | nano v1.1 |
|---|---|---|---|---|
| v1 test (1,695, teacher-agreed) | 91.6 % (91 %) | 90.8 % (96 %) | 91.0 % (77 %) | 90.8 % (75 %) |
| v1.1 test (1,408, program-labelled) | 60.8 % (82 %) | 95.7 % (98 %) | 53.8 % (77 %) | 96.8 % (79 %) |
| **probe (608, held-out formats)** | 58.5 % (69 %) | **90.8 % (93 %)** | 55.5 % (55 %) | **87.7 % (68 %)** |
| hand spot-check (16, written by hand) | 11 right, 4 confidently wrong | **15 right, 1 confidently wrong** | 9 right, 4 confidently wrong | 11 right, 2 confidently wrong |

- Confidently wrong answers (confidence 0.8 or more) on the probe: mini 80 to 12, nano 115 to 17.
- Calibration error on the probe: mini 0.034, nano 0.036 (GPU); on CPU Q8_0, mini 0.041, nano 0.080.
- Change-type on the v1 test: mini 97.0 %, nano 94.9 %; on the v1.1 test: 99.7 % for both.
- CPU (4-vCPU EPYC, Q8_0, probe-length input of ~255 tokens): nano p50 0.54 s, mini p50 1.4 s.
- Still wrong: "Did any tests fail?" on a pytest log with `..F.F..F` and "3 failed, 39 passed" (mini no 0.83, nano no 0.99), although both score 73 of 75 and 64 of 67 on the probe's test-log family. Weakest probe family: files touched (mini 52 of 63 right).
- Reading: mini v1.1 meets the 90-95 % band on every set including the probe; nano v1.1 is just under on the probe (87.7 %) and abstains more.

## In plain words (v1, 2026-11-25)

- **Both trained models clear the accuracy band on the held-out test set.** On 1,695 yes/no questions:
  - **mini** is right 91.6 % of the time it answers (it answers 91 %);
  - **nano** is right 91.0 % of the time it answers (it answers 77 % and abstains more).
  - The untrained base models sit at about 50 %, a coin flip.
- **Their confidence is honest on the GPU:** calibration error is 0.015 to 0.019, against 0.25 before training. The CPU (Q8_0) versions keep their accuracy (91.8 % nano, 94.4 % mini on a 100-item sample), but their calibration is slightly looser (0.06).
- **Speed with real-length input** (the test set averages ~390 tokens):
  - 34 to 42 ms on an A10G GPU;
  - about 1.0 s (nano) and 2.6 s (mini) median on a 4-vCPU cloud CPU.
  - Short questions are much faster. The 1-second goal holds for short input on CPUs, not yet for full 470-token input.
- **The test set overstates real-world ability (do not go public on these numbers alone).** The dataset's "no" answers are mostly easy value mismatches (see docs/DATASET.md, known issues). A hand check on a real multi-line diff, "Does this diff change the signature of get()?":
  - with `def get(id):` changed to `def get(id, fields=None):` (correct answer: yes), nano answered `no 0.90` and mini `no 0.77`;
  - with only the body changed (correct answer: no), both still answered no.
  - So the models do not yet reason about what a change does, the flagship use in MISSION.md.
- **Not measured:**
  - the Haiku-class baseline (no API key);
  - a real SSE-only CPU (the emulated proof is in docs/USAGE.md);
  - risk-level, whose test split has 15 items and which is experimental in v1.

Next (v1.1): add code-labelled change-reasoning items (signature, column, dependency and config changes whose labels a program computes), plus a separate real-world probe set that becomes part of the go-public bar. Then retrain.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini trained | 90-95 % | 91.6 % of 1421 answered (coverage 91.1 % of 1560 clear) | in band |
| Accuracy on answered gate questions, nano trained | 90-95 % | 91.0 % of 1199 answered (coverage 76.9 % of 1560 clear) | in band |
| Accuracy on answered gate questions, nano Q8_0 cpu | 90-95 % | 91.8 % of 73 answered (coverage 76.0 % of 96 clear) | in band |
| Accuracy on answered gate questions, mini Q8_0 cpu | 90-95 % | 94.4 % of 89 answered (coverage 92.7 % of 96 clear) | in band |
| Abstain rate (gate), mini trained | no number set; read with accuracy | 12.9 % overall; 58.5 % of designed-ambiguous items; precision 36.2 % | reported (no target to judge against) |
| Abstain rate (gate), nano trained | no number set; read with accuracy | 28.1 % overall; 85.2 % of designed-ambiguous items; precision 24.2 % | reported (no target to judge against) |
| Abstain rate (gate), nano Q8_0 cpu | no number set; read with accuracy | 27.0 % overall; 100.0 % of designed-ambiguous items; precision 14.8 % | reported (no target to judge against) |
| Abstain rate (gate), mini Q8_0 cpu | no number set; read with accuracy | 10.0 % overall; 75.0 % of designed-ambiguous items; precision 30.0 % | reported (no target to judge against) |
| Calibration (gate), mini trained | 0.9 confidence = right 9 in 10 | ECE 0.019, Brier 0.172 | ECE within 0.05; ~0.9-confidence answers right 89 % (within 5 points) |
| Calibration (gate), nano trained | 0.9 confidence = right 9 in 10 | ECE 0.015, Brier 0.227 | ECE within 0.05; ~0.9-confidence answers right 90 % (within 5 points) |
| Calibration (gate), nano Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.064, Brier 0.217 | ECE above 0.05; ~0.9-confidence answers right 93 % (within 5 points) |
| Calibration (gate), mini Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.057, Brier 0.139 | ECE above 0.05; ~0.9-confidence answers right 87 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 42 ms, p95 61 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 34 ms, p95 48 ms | meets (<1 s) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 1024 ms, p95 1614 ms | misses (>=1 s) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 2583 ms, p95 3884 ms | misses (>=1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 1826 gold items; mean teacher agreement 0.98; min teachers per item 3 | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (1560 clear + 135 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini trained | trained | 0.67 | 88.3 % | 91.6 % | 91.1 % | 12.9 % | 58.5 % | 36.2 % | 0.019 | 0.172 | 0.034 | 41 ms | 60 ms |
| nano trained | trained | 0.77 | 84.2 % | 91.0 % | 76.9 % | 28.1 % | 85.2 % | 24.2 % | 0.015 | 0.227 | 0.058 | 34 ms | 46 ms |
| mini base | base | 0.70 | 50.6 % | 52.0 % | 67.4 % | 32.7 % | 34.1 % | 8.3 % | 0.247 | 0.636 | 0.463 | 40 ms | 76 ms |
| nano base | base | 0.70 | 49.9 % | 48.3 % | 65.6 % | 34.8 % | 39.3 % | 9.0 % | 0.250 | 0.659 | 0.514 | 35 ms | 49 ms |
| nano Q8_0 cpu | trained | 0.77 | 85.4 % | 91.8 % | 76.0 % | 27.0 % | 100.0 % | 14.8 % | 0.064 | 0.217 | 0.070 | 889 ms | 1307 ms |
| mini Q8_0 cpu | trained | 0.67 | 91.7 % | 94.4 % | 92.7 % | 10.0 % | 75.0 % | 30.0 % | 0.057 | 0.139 | 0.032 | 2232 ms | 3289 ms |

### change-type (99 clear + 17 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini trained | trained | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.038 | 0.064 | 0.004 | 51 ms | 67 ms |
| nano trained | trained | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.022 | 0.056 | 0.005 | 41 ms | 54 ms |
| mini base | base | 0.50 | 18.2 % | 17.5 % | 80.8 % | 19.8 % | 23.5 % | 17.4 % | 0.507 | 1.194 | 0.870 | 52 ms | 108 ms |
| nano base | base | 0.50 | 17.2 % | 20.0 % | 80.8 % | 19.0 % | 17.6 % | 13.6 % | 0.490 | 1.198 | 0.772 | 42 ms | 74 ms |
| nano Q8_0 cpu | trained | 0.11 | 96.5 % | 96.5 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.019 | 0.054 | 0.005 | 1309 ms | 1619 ms |
| mini Q8_0 cpu | trained | 0.11 | 95.3 % | 95.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.041 | 0.076 | 0.005 | 3291 ms | 4002 ms |

### risk-level (13 clear + 2 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini trained | trained | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 43 ms | 52 ms |
| nano trained | trained | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 36 ms | 42 ms |
| mini base | base | 0.50 | 23.1 % | 0.0 % | 61.5 % | 40.0 % | 50.0 % | 16.7 % | 0.447 | 0.876 | 0.948 | 43 ms | 50 ms |
| nano base | base | 0.50 | 7.7 % | 7.7 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.819 | 1.562 | 0.931 | 37 ms | 38 ms |
| nano Q8_0 cpu | trained | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 908 ms | 1267 ms |
| mini Q8_0 cpu | trained | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 2282 ms | 3179 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini trained | MLX CUDA GPU (NVIDIA A10G) | 1826 | 42 ms | 61 ms | 45 ms | 91 ms | 31.5 s |
| nano trained | MLX CUDA GPU (NVIDIA A10G) | 1826 | 34 ms | 48 ms | 37 ms | 56 ms | 3.3 s |
| mini base | MLX CUDA GPU (NVIDIA A10G) | 1826 | 41 ms | 78 ms | 47 ms | 196 ms | 4.8 s |
| nano base | MLX CUDA GPU (NVIDIA A10G) | 1826 | 35 ms | 51 ms | 37 ms | 114 ms | 1.3 s |
| nano Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 215 | 1024 ms | 1614 ms | 1046 ms | 1628 ms | 0.6 s |
| mini Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 215 | 2583 ms | 3884 ms | 2671 ms | 8353 ms | 0.6 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 88.3 % | 0.0 % |
| 0.50 | 100.0 % | 88.3 % | 0.0 % |
| 0.55 | 98.3 % | 89.0 % | 18.5 % |
| 0.60 | 95.5 % | 90.1 % | 36.3 % |
| 0.65 | 92.4 % | 91.2 % | 51.1 % |
| 0.70 | 88.6 % | 92.4 % | 65.2 % |
| 0.75 | 85.3 % | 92.9 % | 71.1 % |
| 0.80 | 79.9 % | 93.7 % | 82.2 % |
| 0.85 | 73.8 % | 95.0 % | 88.9 % |
| 0.90 | 65.1 % | 96.1 % | 97.0 % |
| 0.95 | 49.2 % | 97.9 % | 99.3 % |
| 0.99 | 18.8 % | 99.3 % | 100.0 % |

**gate / nano trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 84.2 % | 0.0 % |
| 0.50 | 100.0 % | 84.2 % | 0.0 % |
| 0.55 | 97.1 % | 85.3 % | 36.3 % |
| 0.60 | 92.6 % | 86.5 % | 51.1 % |
| 0.65 | 88.1 % | 87.8 % | 60.7 % |
| 0.70 | 84.1 % | 89.3 % | 73.3 % |
| 0.75 | 78.8 % | 90.6 % | 83.0 % |
| 0.80 | 72.0 % | 91.6 % | 88.1 % |
| 0.85 | 64.5 % | 93.4 % | 93.3 % |
| 0.90 | 52.0 % | 95.4 % | 97.8 % |
| 0.95 | 33.1 % | 96.9 % | 99.3 % |
| 0.99 | 5.8 % | 98.9 % | 100.0 % |

**gate / mini base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 50.6 % | 0.0 % |
| 0.50 | 100.0 % | 50.6 % | 0.0 % |
| 0.55 | 93.5 % | 50.9 % | 4.4 % |
| 0.60 | 86.5 % | 51.1 % | 14.1 % |
| 0.65 | 78.3 % | 51.6 % | 23.0 % |
| 0.70 | 67.4 % | 52.0 % | 34.1 % |
| 0.75 | 54.7 % | 52.9 % | 48.9 % |
| 0.80 | 38.8 % | 53.5 % | 60.0 % |
| 0.85 | 22.4 % | 57.0 % | 80.7 % |
| 0.90 | 11.8 % | 59.2 % | 91.9 % |
| 0.95 | 4.0 % | 57.1 % | 97.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**gate / nano base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 49.9 % | 0.0 % |
| 0.50 | 100.0 % | 49.9 % | 0.0 % |
| 0.55 | 94.2 % | 49.9 % | 5.2 % |
| 0.60 | 86.9 % | 49.6 % | 15.6 % |
| 0.65 | 76.9 % | 49.6 % | 25.2 % |
| 0.70 | 65.6 % | 48.3 % | 39.3 % |
| 0.75 | 53.1 % | 48.4 % | 51.9 % |
| 0.80 | 38.7 % | 48.7 % | 66.7 % |
| 0.85 | 22.1 % | 47.8 % | 82.2 % |
| 0.90 | 8.7 % | 47.4 % | 94.1 % |
| 0.95 | 1.5 % | 52.2 % | 99.3 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**gate / nano Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 85.4 % | 0.0 % |
| 0.50 | 100.0 % | 85.4 % | 0.0 % |
| 0.55 | 95.8 % | 88.0 % | 25.0 % |
| 0.60 | 93.8 % | 88.9 % | 75.0 % |
| 0.65 | 87.5 % | 90.5 % | 100.0 % |
| 0.70 | 82.3 % | 92.4 % | 100.0 % |
| 0.75 | 77.1 % | 91.9 % | 100.0 % |
| 0.80 | 69.8 % | 91.0 % | 100.0 % |
| 0.85 | 66.7 % | 90.6 % | 100.0 % |
| 0.90 | 57.3 % | 92.7 % | 100.0 % |
| 0.95 | 36.5 % | 88.6 % | 100.0 % |
| 0.99 | 1.0 % | 100.0 % | 100.0 % |

**gate / mini Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 91.7 % | 0.0 % |
| 0.50 | 100.0 % | 91.7 % | 0.0 % |
| 0.55 | 97.9 % | 93.6 % | 50.0 % |
| 0.60 | 94.8 % | 94.5 % | 50.0 % |
| 0.65 | 93.8 % | 94.4 % | 75.0 % |
| 0.70 | 89.6 % | 94.2 % | 75.0 % |
| 0.75 | 86.5 % | 94.0 % | 75.0 % |
| 0.80 | 82.3 % | 94.9 % | 100.0 % |
| 0.85 | 75.0 % | 94.4 % | 100.0 % |
| 0.90 | 65.6 % | 95.2 % | 100.0 % |
| 0.95 | 51.0 % | 98.0 % | 100.0 % |
| 0.99 | 13.5 % | 100.0 % | 100.0 % |

**change-type / mini trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.0 % | 0.0 % |
| 0.50 | 100.0 % | 96.0 % | 70.6 % |
| 0.55 | 100.0 % | 96.0 % | 82.4 % |
| 0.60 | 100.0 % | 96.0 % | 88.2 % |
| 0.65 | 100.0 % | 96.0 % | 88.2 % |
| 0.70 | 100.0 % | 96.0 % | 88.2 % |
| 0.75 | 99.0 % | 96.9 % | 88.2 % |
| 0.80 | 98.0 % | 97.9 % | 94.1 % |
| 0.85 | 96.0 % | 97.9 % | 94.1 % |
| 0.90 | 96.0 % | 97.9 % | 94.1 % |
| 0.95 | 96.0 % | 97.9 % | 94.1 % |
| 0.99 | 93.9 % | 98.9 % | 94.1 % |

**change-type / nano trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.0 % | 0.0 % |
| 0.50 | 100.0 % | 96.0 % | 100.0 % |
| 0.55 | 100.0 % | 96.0 % | 100.0 % |
| 0.60 | 98.0 % | 96.9 % | 100.0 % |
| 0.65 | 96.0 % | 97.9 % | 100.0 % |
| 0.70 | 93.9 % | 98.9 % | 100.0 % |
| 0.75 | 93.9 % | 98.9 % | 100.0 % |
| 0.80 | 91.9 % | 98.9 % | 100.0 % |
| 0.85 | 89.9 % | 98.9 % | 100.0 % |
| 0.90 | 88.9 % | 98.9 % | 100.0 % |
| 0.95 | 87.9 % | 98.9 % | 100.0 % |
| 0.99 | 74.7 % | 98.6 % | 100.0 % |

**change-type / mini base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 18.2 % | 0.0 % |
| 0.50 | 80.8 % | 17.5 % | 23.5 % |
| 0.55 | 75.8 % | 17.3 % | 35.3 % |
| 0.60 | 71.7 % | 16.9 % | 35.3 % |
| 0.65 | 62.6 % | 17.7 % | 41.2 % |
| 0.70 | 53.5 % | 15.1 % | 47.1 % |
| 0.75 | 42.4 % | 11.9 % | 47.1 % |
| 0.80 | 29.3 % | 10.3 % | 58.8 % |
| 0.85 | 17.2 % | 11.8 % | 82.4 % |
| 0.90 | 8.1 % | 0.0 % | 88.2 % |
| 0.95 | 0.0 % | n/a | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**change-type / nano base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 17.2 % | 0.0 % |
| 0.50 | 80.8 % | 20.0 % | 17.6 % |
| 0.55 | 68.7 % | 22.1 % | 35.3 % |
| 0.60 | 54.5 % | 24.1 % | 47.1 % |
| 0.65 | 47.5 % | 27.7 % | 64.7 % |
| 0.70 | 40.4 % | 30.0 % | 64.7 % |
| 0.75 | 36.4 % | 30.6 % | 70.6 % |
| 0.80 | 28.3 % | 25.0 % | 70.6 % |
| 0.85 | 19.2 % | 26.3 % | 70.6 % |
| 0.90 | 8.1 % | 25.0 % | 88.2 % |
| 0.95 | 4.0 % | 0.0 % | 88.2 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**change-type / nano Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.5 % | 0.0 % |
| 0.50 | 100.0 % | 96.5 % | 100.0 % |
| 0.55 | 98.8 % | 97.6 % | 100.0 % |
| 0.60 | 97.6 % | 97.6 % | 100.0 % |
| 0.65 | 97.6 % | 97.6 % | 100.0 % |
| 0.70 | 97.6 % | 97.6 % | 100.0 % |
| 0.75 | 95.3 % | 98.8 % | 100.0 % |
| 0.80 | 94.1 % | 98.8 % | 100.0 % |
| 0.85 | 90.6 % | 98.7 % | 100.0 % |
| 0.90 | 89.4 % | 98.7 % | 100.0 % |
| 0.95 | 88.2 % | 98.7 % | 100.0 % |
| 0.99 | 75.3 % | 98.4 % | 100.0 % |

**change-type / mini Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 95.3 % | 0.0 % |
| 0.50 | 100.0 % | 95.3 % | 73.3 % |
| 0.55 | 100.0 % | 95.3 % | 73.3 % |
| 0.60 | 100.0 % | 95.3 % | 93.3 % |
| 0.65 | 100.0 % | 95.3 % | 93.3 % |
| 0.70 | 100.0 % | 95.3 % | 93.3 % |
| 0.75 | 100.0 % | 95.3 % | 93.3 % |
| 0.80 | 98.8 % | 96.4 % | 93.3 % |
| 0.85 | 97.6 % | 97.6 % | 93.3 % |
| 0.90 | 97.6 % | 97.6 % | 93.3 % |
| 0.95 | 97.6 % | 97.6 % | 93.3 % |
| 0.99 | 95.3 % | 98.8 % | 93.3 % |

**risk-level / mini trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 0.0 % |
| 0.65 | 100.0 % | 92.3 % | 0.0 % |
| 0.70 | 100.0 % | 92.3 % | 0.0 % |
| 0.75 | 100.0 % | 92.3 % | 0.0 % |
| 0.80 | 100.0 % | 92.3 % | 0.0 % |
| 0.85 | 100.0 % | 92.3 % | 0.0 % |
| 0.90 | 100.0 % | 92.3 % | 0.0 % |
| 0.95 | 100.0 % | 92.3 % | 0.0 % |
| 0.99 | 100.0 % | 92.3 % | 0.0 % |

**risk-level / nano trained**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 0.0 % |
| 0.65 | 100.0 % | 92.3 % | 0.0 % |
| 0.70 | 100.0 % | 92.3 % | 0.0 % |
| 0.75 | 100.0 % | 92.3 % | 0.0 % |
| 0.80 | 100.0 % | 92.3 % | 0.0 % |
| 0.85 | 100.0 % | 92.3 % | 0.0 % |
| 0.90 | 100.0 % | 92.3 % | 0.0 % |
| 0.95 | 100.0 % | 92.3 % | 50.0 % |
| 0.99 | 100.0 % | 92.3 % | 100.0 % |

**risk-level / mini base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 23.1 % | 0.0 % |
| 0.50 | 61.5 % | 0.0 % | 50.0 % |
| 0.55 | 53.8 % | 0.0 % | 50.0 % |
| 0.60 | 30.8 % | 0.0 % | 50.0 % |
| 0.65 | 15.4 % | 0.0 % | 50.0 % |
| 0.70 | 15.4 % | 0.0 % | 50.0 % |
| 0.75 | 7.7 % | 0.0 % | 50.0 % |
| 0.80 | 0.0 % | n/a | 50.0 % |
| 0.85 | 0.0 % | n/a | 50.0 % |
| 0.90 | 0.0 % | n/a | 100.0 % |
| 0.95 | 0.0 % | n/a | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**risk-level / nano base**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 7.7 % | 0.0 % |
| 0.50 | 100.0 % | 7.7 % | 0.0 % |
| 0.55 | 100.0 % | 7.7 % | 0.0 % |
| 0.60 | 100.0 % | 7.7 % | 0.0 % |
| 0.65 | 100.0 % | 7.7 % | 0.0 % |
| 0.70 | 100.0 % | 7.7 % | 50.0 % |
| 0.75 | 92.3 % | 8.3 % | 50.0 % |
| 0.80 | 84.6 % | 9.1 % | 50.0 % |
| 0.85 | 84.6 % | 9.1 % | 100.0 % |
| 0.90 | 53.8 % | 14.3 % | 100.0 % |
| 0.95 | 30.8 % | 0.0 % | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**risk-level / nano Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 0.0 % |
| 0.65 | 100.0 % | 92.3 % | 0.0 % |
| 0.70 | 100.0 % | 92.3 % | 0.0 % |
| 0.75 | 100.0 % | 92.3 % | 0.0 % |
| 0.80 | 100.0 % | 92.3 % | 0.0 % |
| 0.85 | 100.0 % | 92.3 % | 0.0 % |
| 0.90 | 100.0 % | 92.3 % | 0.0 % |
| 0.95 | 100.0 % | 92.3 % | 0.0 % |
| 0.99 | 100.0 % | 92.3 % | 100.0 % |

**risk-level / mini Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 0.0 % |
| 0.65 | 100.0 % | 92.3 % | 0.0 % |
| 0.70 | 100.0 % | 92.3 % | 0.0 % |
| 0.75 | 100.0 % | 92.3 % | 0.0 % |
| 0.80 | 100.0 % | 92.3 % | 0.0 % |
| 0.85 | 100.0 % | 92.3 % | 0.0 % |
| 0.90 | 100.0 % | 92.3 % | 0.0 % |
| 0.95 | 100.0 % | 92.3 % | 0.0 % |
| 0.99 | 100.0 % | 92.3 % | 0.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini trained** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 70 | 0.555 | 0.500 |
| 0.6-0.7 | 108 | 0.652 | 0.611 |
| 0.7-0.8 | 135 | 0.756 | 0.807 |
| 0.8-0.9 | 232 | 0.857 | 0.832 |
| 0.9-1.0 | 1015 | 0.970 | 0.961 |

**gate / nano trained** (ECE 0.015)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 115 | 0.556 | 0.557 |
| 0.6-0.7 | 133 | 0.650 | 0.594 |
| 0.7-0.8 | 189 | 0.755 | 0.751 |
| 0.8-0.9 | 312 | 0.857 | 0.817 |
| 0.9-1.0 | 811 | 0.958 | 0.954 |

**gate / mini base** (ECE 0.247)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 210 | 0.552 | 0.476 |
| 0.6-0.7 | 298 | 0.654 | 0.480 |
| 0.7-0.8 | 446 | 0.755 | 0.500 |
| 0.8-0.9 | 422 | 0.842 | 0.509 |
| 0.9-1.0 | 184 | 0.937 | 0.592 |

**gate / nano base** (ECE 0.250)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 204 | 0.556 | 0.525 |
| 0.6-0.7 | 333 | 0.654 | 0.535 |
| 0.7-0.8 | 419 | 0.753 | 0.477 |
| 0.8-0.9 | 469 | 0.847 | 0.490 |
| 0.9-1.0 | 135 | 0.930 | 0.474 |

**gate / nano Q8_0 cpu** (ECE 0.064)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 6 | 0.546 | 0.333 |
| 0.6-0.7 | 11 | 0.648 | 0.636 |
| 0.7-0.8 | 12 | 0.758 | 1.000 |
| 0.8-0.9 | 12 | 0.869 | 0.833 |
| 0.9-1.0 | 55 | 0.953 | 0.927 |

**gate / mini Q8_0 cpu** (ECE 0.057)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 5 | 0.557 | 0.400 |
| 0.6-0.7 | 5 | 0.668 | 1.000 |
| 0.7-0.8 | 7 | 0.750 | 0.857 |
| 0.8-0.9 | 16 | 0.858 | 0.938 |
| 0.9-1.0 | 63 | 0.969 | 0.952 |

**change-type / mini trained** (ECE 0.038)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 2 | 0.758 | 0.000 |
| 0.8-0.9 | 2 | 0.837 | 1.000 |
| 0.9-1.0 | 95 | 0.999 | 0.979 |

**change-type / nano trained** (ECE 0.022)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 2 | 0.562 | 0.500 |
| 0.6-0.7 | 4 | 0.654 | 0.500 |
| 0.7-0.8 | 2 | 0.780 | 1.000 |
| 0.8-0.9 | 3 | 0.834 | 1.000 |
| 0.9-1.0 | 88 | 0.994 | 0.989 |

**change-type / mini base** (ECE 0.507)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.2-0.3 | 2 | 0.261 | 0.500 |
| 0.3-0.4 | 6 | 0.354 | 0.000 |
| 0.4-0.5 | 11 | 0.461 | 0.273 |
| 0.5-0.6 | 9 | 0.543 | 0.222 |
| 0.6-0.7 | 18 | 0.648 | 0.222 |
| 0.7-0.8 | 24 | 0.750 | 0.208 |
| 0.8-0.9 | 21 | 0.840 | 0.143 |
| 0.9-1.0 | 8 | 0.918 | 0.000 |

**change-type / nano base** (ECE 0.490)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 7 | 0.375 | 0.000 |
| 0.4-0.5 | 12 | 0.463 | 0.083 |
| 0.5-0.6 | 26 | 0.553 | 0.115 |
| 0.6-0.7 | 14 | 0.649 | 0.071 |
| 0.7-0.8 | 12 | 0.763 | 0.417 |
| 0.8-0.9 | 20 | 0.856 | 0.250 |
| 0.9-1.0 | 8 | 0.954 | 0.250 |

**change-type / nano Q8_0 cpu** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 2 | 0.555 | 0.500 |
| 0.7-0.8 | 3 | 0.737 | 0.667 |
| 0.8-0.9 | 4 | 0.829 | 1.000 |
| 0.9-1.0 | 76 | 0.994 | 0.987 |

**change-type / mini Q8_0 cpu** (ECE 0.041)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 1 | 0.771 | 0.000 |
| 0.8-0.9 | 1 | 0.801 | 0.000 |
| 0.9-1.0 | 83 | 0.999 | 0.976 |

**risk-level / mini trained** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

**risk-level / nano trained** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

**risk-level / mini base** (ECE 0.447)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 2 | 0.392 | 0.500 |
| 0.4-0.5 | 3 | 0.458 | 0.667 |
| 0.5-0.6 | 4 | 0.562 | 0.000 |
| 0.6-0.7 | 2 | 0.621 | 0.000 |
| 0.7-0.8 | 2 | 0.740 | 0.000 |

**risk-level / nano base** (ECE 0.819)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 2 | 0.761 | 0.000 |
| 0.8-0.9 | 4 | 0.873 | 0.000 |
| 0.9-1.0 | 7 | 0.947 | 0.143 |

**risk-level / nano Q8_0 cpu** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

**risk-level / mini Q8_0 cpu** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

## Input length buckets (tokens of the caller's text)

**gate / mini trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 86.9 % | 89.1 % | 90.2 % | 36 ms | 40 ms |
| 129-256 | 510 | 87.3 % | 91.5 % | 90.4 % | 36 ms | 39 ms |
| 257-512 | 789 | 91.1 % | 93.3 % | 93.2 % | 44 ms | 56 ms |
| 513-1024 | 288 | 84.3 % | 89.0 % | 87.4 % | 58 ms | 62 ms |
| 1025-2048 | 37 | 77.1 % | 80.0 % | 85.7 % | 61 ms | 65 ms |

**gate / nano trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 77.0 % | 95.7 % | 75.4 % | 32 ms | 35 ms |
| 129-256 | 510 | 87.0 % | 89.7 % | 82.2 % | 33 ms | 36 ms |
| 257-512 | 789 | 85.2 % | 92.4 % | 76.0 % | 34 ms | 42 ms |
| 513-1024 | 288 | 79.3 % | 89.8 % | 71.6 % | 44 ms | 48 ms |
| 1025-2048 | 37 | 74.3 % | 78.3 % | 65.7 % | 47 ms | 52 ms |

**gate / mini base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 49.2 % | 51.1 % | 77.0 % | 35 ms | 39 ms |
| 129-256 | 510 | 50.7 % | 50.5 % | 63.9 % | 36 ms | 39 ms |
| 257-512 | 789 | 50.7 % | 52.6 % | 71.4 % | 43 ms | 50 ms |
| 513-1024 | 288 | 50.6 % | 53.8 % | 61.3 % | 66 ms | 83 ms |
| 1025-2048 | 37 | 51.4 % | 47.6 % | 60.0 % | 124 ms | 192 ms |

**gate / nano base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 44.3 % | 45.0 % | 32.8 % | 33 ms | 36 ms |
| 129-256 | 510 | 50.5 % | 45.9 % | 51.4 % | 34 ms | 36 ms |
| 257-512 | 789 | 50.0 % | 48.3 % | 72.4 % | 34 ms | 37 ms |
| 513-1024 | 288 | 49.8 % | 51.0 % | 76.6 % | 41 ms | 52 ms |
| 1025-2048 | 37 | 51.4 % | 51.6 % | 88.6 % | 73 ms | 110 ms |

**gate / nano Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 6 | 75.0 % | 100.0 % | 75.0 % | 276 ms | 285 ms |
| 129-256 | 27 | 77.8 % | 81.8 % | 81.5 % | 503 ms | 727 ms |
| 257-512 | 50 | 90.0 % | 94.9 % | 78.0 % | 961 ms | 1288 ms |
| 513-1024 | 15 | 84.6 % | 100.0 % | 53.8 % | 1278 ms | 1316 ms |
| 1025-2048 | 2 | 100.0 % | 100.0 % | 100.0 % | 1298 ms | 1299 ms |

**gate / mini Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 6 | 100.0 % | 100.0 % | 100.0 % | 722 ms | 743 ms |
| 129-256 | 27 | 85.2 % | 88.5 % | 96.3 % | 1324 ms | 1776 ms |
| 257-512 | 50 | 96.0 % | 97.9 % | 96.0 % | 2431 ms | 3249 ms |
| 513-1024 | 15 | 84.6 % | 90.0 % | 76.9 % | 3227 ms | 3312 ms |
| 1025-2048 | 2 | 100.0 % | 100.0 % | 50.0 % | 3269 ms | 3270 ms |

**change-type / mini trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 89.5 % | 89.5 % | 100.0 % | 37 ms | 39 ms |
| 257-512 | 50 | 95.2 % | 95.2 % | 100.0 % | 48 ms | 63 ms |
| 513-1024 | 39 | 100.0 % | 100.0 % | 100.0 % | 65 ms | 68 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 67 ms | 69 ms |

**change-type / nano trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 89.5 % | 89.5 % | 100.0 % | 38 ms | 39 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 40 ms | 50 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 52 ms | 54 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 54 ms | 55 ms |

**change-type / mini base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 15.8 % | 16.7 % | 94.7 % | 40 ms | 41 ms |
| 257-512 | 50 | 19.0 % | 14.3 % | 83.3 % | 49 ms | 57 ms |
| 513-1024 | 39 | 16.7 % | 21.7 % | 76.7 % | 77 ms | 97 ms |
| 1025-2048 | 8 | 25.0 % | 25.0 % | 50.0 % | 142 ms | 154 ms |

**change-type / nano base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 31.6 % | 35.7 % | 73.7 % | 38 ms | 41 ms |
| 257-512 | 50 | 16.7 % | 21.2 % | 78.6 % | 40 ms | 44 ms |
| 513-1024 | 39 | 13.3 % | 16.0 % | 83.3 % | 53 ms | 65 ms |
| 1025-2048 | 8 | 0.0 % | 0.0 % | 100.0 % | 89 ms | 97 ms |

**change-type / nano Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 17 | 88.2 % | 88.2 % | 100.0 % | 745 ms | 863 ms |
| 257-512 | 45 | 97.3 % | 97.3 % | 100.0 % | 1134 ms | 1611 ms |
| 513-1024 | 31 | 100.0 % | 100.0 % | 100.0 % | 1597 ms | 1620 ms |
| 1025-2048 | 7 | 100.0 % | 100.0 % | 100.0 % | 1601 ms | 1620 ms |

**change-type / mini Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 17 | 88.2 % | 88.2 % | 100.0 % | 1832 ms | 2067 ms |
| 257-512 | 45 | 94.6 % | 94.6 % | 100.0 % | 2859 ms | 3945 ms |
| 513-1024 | 31 | 100.0 % | 100.0 % | 100.0 % | 3838 ms | 6671 ms |
| 1025-2048 | 7 | 100.0 % | 100.0 % | 100.0 % | 3849 ms | 3897 ms |

**risk-level / mini trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 66.7 % | 66.7 % | 100.0 % | 36 ms | 36 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 36 ms | 37 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 100.0 % | 48 ms | 55 ms |

**risk-level / nano trained**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 35 ms | 35 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 34 ms | 35 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 37 ms | 44 ms |

**risk-level / mini base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 0.0 % | 0.0 % | 100.0 % | 35 ms | 37 ms |
| 129-256 | 3 | 0.0 % | 0.0 % | 100.0 % | 35 ms | 36 ms |
| 257-512 | 9 | 33.3 % | 0.0 % | 44.4 % | 46 ms | 51 ms |

**risk-level / nano base**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 0.0 % | 0.0 % | 100.0 % | 35 ms | 37 ms |
| 129-256 | 3 | 0.0 % | 0.0 % | 100.0 % | 35 ms | 35 ms |
| 257-512 | 9 | 11.1 % | 11.1 % | 100.0 % | 37 ms | 38 ms |

**risk-level / nano Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 310 ms | 319 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 504 ms | 652 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 1106 ms | 1278 ms |

**risk-level / mini Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 66.7 % | 66.7 % | 100.0 % | 805 ms | 826 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 1324 ms | 1644 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 100.0 % | 2777 ms | 3205 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
