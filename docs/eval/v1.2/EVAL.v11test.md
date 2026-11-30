# Ojas evaluation

Generated 2026-11-30 01:04 UTC by `scripts/eval/run_eval.py --gold data/v1.1/test.jsonl --no-haiku --run 'label=mini v1.2,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v11test.json --out-md data/eval/EVAL.v11test.md --preds-dir data/eval/preds-v11test` (commit ?).

- Gold set: `data/v1.1/test.jsonl`, 1714 items, sha256 `8eccc6f8c5f579cf...`
- Items per task: gate 1408 (0 ambiguous), change-type 306 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2 | 90-95 % | 96.1 % of 1401 answered (coverage 99.5 % of 1408 clear) | above the band (good; check the set is not too easy) |
| Accuracy on answered gate questions, nano v1.2 | 90-95 % | 92.8 % of 1232 answered (coverage 87.5 % of 1408 clear) | in band |
| Abstain rate (gate), mini v1.2 | no number set; read with accuracy | 0.5 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2 | no number set; read with accuracy | 12.5 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.023, Brier 0.067 | ECE within 0.05; ~0.9-confidence answers right 93 % (within 5 points) |
| Calibration (gate), nano v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.025, Brier 0.156 | ECE within 0.05; ~0.9-confidence answers right 95 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 33 ms, p95 40 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 29 ms, p95 31 ms | meets (<1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 1714 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (1408 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 0.52 | 95.9 % | 96.1 % | 99.5 % | 0.5 % | n/a | 0.0 % | 0.023 | 0.067 | 0.004 | 32 ms | 39 ms |
| nano v1.2 | trained | 0.63 | 88.2 % | 92.8 % | 87.5 % | 12.5 % | n/a | 0.0 % | 0.025 | 0.156 | 0.022 | 29 ms | 31 ms |
| mini v1.1 | base | 0.56 | 95.2 % | 95.7 % | 98.2 % | 1.8 % | n/a | 0.0 % | 0.019 | 0.082 | 0.007 | 31 ms | 38 ms |

### change-type (306 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 0.11 | 99.3 % | 99.3 % | 100.0 % | 0.0 % | n/a | n/a | 0.003 | 0.010 | 0.000 | 36 ms | 43 ms |
| nano v1.2 | trained | 0.11 | 100.0 % | 100.0 % | 100.0 % | 0.0 % | n/a | n/a | 0.017 | 0.006 | 0.000 | 30 ms | 33 ms |
| mini v1.1 | base | 0.11 | 99.7 % | 99.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.004 | 0.004 | 0.000 | 36 ms | 42 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2 | MLX CUDA GPU (NVIDIA L4) | 1714 | 33 ms | 40 ms | 34 ms | 57 ms | 2.2 s |
| nano v1.2 | MLX CUDA GPU (NVIDIA L4) | 1714 | 29 ms | 31 ms | 29 ms | 35 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA L4) | 1714 | 32 ms | 39 ms | 33 ms | 55 ms | 0.8 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 95.9 % | n/a |
| 0.50 | 100.0 % | 95.9 % | n/a |
| 0.55 | 97.7 % | 96.4 % | n/a |
| 0.60 | 95.0 % | 97.0 % | n/a |
| 0.65 | 93.7 % | 97.6 % | n/a |
| 0.70 | 93.0 % | 97.8 % | n/a |
| 0.75 | 91.9 % | 98.0 % | n/a |
| 0.80 | 90.3 % | 98.3 % | n/a |
| 0.85 | 88.1 % | 99.1 % | n/a |
| 0.90 | 85.2 % | 99.4 % | n/a |
| 0.95 | 78.9 % | 99.8 % | n/a |
| 0.99 | 48.4 % | 100.0 % | n/a |

**gate / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 88.2 % | n/a |
| 0.50 | 100.0 % | 88.2 % | n/a |
| 0.55 | 95.7 % | 89.8 % | n/a |
| 0.60 | 90.8 % | 91.9 % | n/a |
| 0.65 | 85.2 % | 94.1 % | n/a |
| 0.70 | 80.8 % | 95.0 % | n/a |
| 0.75 | 76.3 % | 96.5 % | n/a |
| 0.80 | 72.4 % | 97.7 % | n/a |
| 0.85 | 67.4 % | 98.5 % | n/a |
| 0.90 | 61.4 % | 99.1 % | n/a |
| 0.95 | 50.8 % | 99.6 % | n/a |
| 0.99 | 20.5 % | 100.0 % | n/a |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 95.2 % | n/a |
| 0.50 | 100.0 % | 95.2 % | n/a |
| 0.55 | 98.7 % | 95.8 % | n/a |
| 0.60 | 96.8 % | 96.1 % | n/a |
| 0.65 | 94.5 % | 96.6 % | n/a |
| 0.70 | 92.3 % | 97.0 % | n/a |
| 0.75 | 90.6 % | 97.3 % | n/a |
| 0.80 | 89.4 % | 97.4 % | n/a |
| 0.85 | 87.6 % | 97.8 % | n/a |
| 0.90 | 83.0 % | 98.3 % | n/a |
| 0.95 | 71.7 % | 99.2 % | n/a |
| 0.99 | 28.8 % | 100.0 % | n/a |

**change-type / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.3 % | n/a |
| 0.50 | 100.0 % | 99.3 % | n/a |
| 0.55 | 99.7 % | 99.3 % | n/a |
| 0.60 | 99.3 % | 99.7 % | n/a |
| 0.65 | 99.3 % | 99.7 % | n/a |
| 0.70 | 99.0 % | 99.7 % | n/a |
| 0.75 | 99.0 % | 99.7 % | n/a |
| 0.80 | 99.0 % | 99.7 % | n/a |
| 0.85 | 99.0 % | 99.7 % | n/a |
| 0.90 | 99.0 % | 99.7 % | n/a |
| 0.95 | 98.4 % | 100.0 % | n/a |
| 0.99 | 95.4 % | 100.0 % | n/a |

**change-type / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 100.0 % | n/a |
| 0.50 | 100.0 % | 100.0 % | n/a |
| 0.55 | 99.7 % | 100.0 % | n/a |
| 0.60 | 99.0 % | 100.0 % | n/a |
| 0.65 | 99.0 % | 100.0 % | n/a |
| 0.70 | 99.0 % | 100.0 % | n/a |
| 0.75 | 98.7 % | 100.0 % | n/a |
| 0.80 | 97.7 % | 100.0 % | n/a |
| 0.85 | 96.4 % | 100.0 % | n/a |
| 0.90 | 95.4 % | 100.0 % | n/a |
| 0.95 | 92.2 % | 100.0 % | n/a |
| 0.99 | 82.7 % | 100.0 % | n/a |

**change-type / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.7 % | n/a |
| 0.50 | 100.0 % | 99.7 % | n/a |
| 0.55 | 100.0 % | 99.7 % | n/a |
| 0.60 | 100.0 % | 99.7 % | n/a |
| 0.65 | 99.7 % | 100.0 % | n/a |
| 0.70 | 99.3 % | 100.0 % | n/a |
| 0.75 | 99.3 % | 100.0 % | n/a |
| 0.80 | 99.0 % | 100.0 % | n/a |
| 0.85 | 99.0 % | 100.0 % | n/a |
| 0.90 | 98.7 % | 100.0 % | n/a |
| 0.95 | 98.4 % | 100.0 % | n/a |
| 0.99 | 93.8 % | 100.0 % | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2** (ECE 0.023)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 70 | 0.555 | 0.743 |
| 0.6-0.7 | 29 | 0.640 | 0.621 |
| 0.7-0.8 | 38 | 0.755 | 0.816 |
| 0.8-0.9 | 72 | 0.858 | 0.792 |
| 0.9-1.0 | 1199 | 0.985 | 0.994 |

**gate / nano v1.2** (ECE 0.025)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 130 | 0.554 | 0.515 |
| 0.6-0.7 | 141 | 0.648 | 0.674 |
| 0.7-0.8 | 117 | 0.748 | 0.709 |
| 0.8-0.9 | 155 | 0.853 | 0.903 |
| 0.9-1.0 | 865 | 0.974 | 0.991 |

**gate / mini v1.1** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 45 | 0.557 | 0.689 |
| 0.6-0.7 | 63 | 0.649 | 0.778 |
| 0.7-0.8 | 41 | 0.744 | 0.854 |
| 0.8-0.9 | 90 | 0.866 | 0.856 |
| 0.9-1.0 | 1169 | 0.977 | 0.983 |

**change-type / mini v1.2** (ECE 0.003)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 2 | 0.568 | 0.500 |
| 0.6-0.7 | 1 | 0.661 | 1.000 |
| 0.9-1.0 | 303 | 0.998 | 0.997 |

**change-type / nano v1.2** (ECE 0.017)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 3 | 0.555 | 1.000 |
| 0.7-0.8 | 4 | 0.761 | 1.000 |
| 0.8-0.9 | 7 | 0.854 | 1.000 |
| 0.9-1.0 | 292 | 0.994 | 1.000 |

**change-type / mini v1.1** (ECE 0.004)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 2 | 0.638 | 0.500 |
| 0.7-0.8 | 1 | 0.766 | 1.000 |
| 0.8-0.9 | 1 | 0.897 | 1.000 |
| 0.9-1.0 | 302 | 0.998 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 95.2 % | 95.7 % | 99.0 % | 30 ms | 33 ms |
| 129-256 | 703 | 94.7 % | 95.0 % | 99.6 % | 31 ms | 34 ms |
| 257-512 | 496 | 97.8 % | 97.8 % | 99.6 % | 36 ms | 41 ms |

**gate / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 87.6 % | 93.3 % | 85.2 % | 28 ms | 30 ms |
| 129-256 | 703 | 87.6 % | 91.0 % | 87.3 % | 29 ms | 30 ms |
| 257-512 | 496 | 89.3 % | 95.0 % | 88.7 % | 29 ms | 31 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 95.2 % | 96.1 % | 98.6 % | 28 ms | 31 ms |
| 129-256 | 703 | 93.9 % | 93.9 % | 98.7 % | 30 ms | 33 ms |
| 257-512 | 496 | 97.2 % | 98.1 % | 97.4 % | 35 ms | 41 ms |

**change-type / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 34 ms | 35 ms |
| 129-256 | 221 | 99.1 % | 99.1 % | 100.0 % | 36 ms | 40 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 43 ms | 55 ms |

**change-type / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 29 ms | 30 ms |
| 129-256 | 221 | 100.0 % | 100.0 % | 100.0 % | 30 ms | 33 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 31 ms | 34 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 32 ms | 33 ms |
| 129-256 | 221 | 99.5 % | 99.5 % | 100.0 % | 36 ms | 39 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 42 ms | 54 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
