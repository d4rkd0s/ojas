# Ojas evaluation

Generated 2026-11-30 01:07 UTC by `scripts/eval/run_eval.py --gold data/v1.2/test.jsonl --no-haiku --run 'label=mini v1.2,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v12test.json --out-md data/eval/EVAL.v12test.md --preds-dir data/eval/preds-v12test` (commit ?).

- Gold set: `data/v1.2/test.jsonl`, 1400 items, sha256 `0f989fe537654a96...`
- Items per task: gate 1140 (154 ambiguous), label 260 (26 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2 | 90-95 % | 93.4 % of 815 answered (coverage 82.7 % of 986 clear) | in band |
| Accuracy on answered gate questions, nano v1.2 | 90-95 % | 85.8 % of 696 answered (coverage 70.6 % of 986 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2 | no number set; read with accuracy | 21.5 % overall; 48.1 % of designed-ambiguous items; precision 30.2 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2 | no number set; read with accuracy | 32.6 % overall; 53.2 % of designed-ambiguous items; precision 22.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.033, Brier 0.167 | ECE within 0.05; ~0.9-confidence answers right 96 % (within 5 points) |
| Calibration (gate), nano v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.034, Brier 0.280 | ECE within 0.05; ~0.9-confidence answers right 97 % (off by more than 5 points) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 30 ms, p95 38 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 28 ms, p95 30 ms | meets (<1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 1400 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (986 clear + 154 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 0.52 | 86.2 % | 93.4 % | 82.7 % | 21.5 % | 48.1 % | 30.2 % | 0.033 | 0.167 | 0.023 | 30 ms | 38 ms |
| nano v1.2 | trained | 0.63 | 78.8 % | 85.8 % | 70.6 % | 32.6 % | 53.2 % | 22.0 % | 0.034 | 0.280 | 0.076 | 28 ms | 30 ms |
| mini v1.1 | base | 0.56 | 70.8 % | 73.8 % | 89.5 % | 11.0 % | 13.6 % | 16.8 % | 0.149 | 0.416 | 0.129 | 31 ms | 37 ms |

### label (234 clear + 26 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 1.00 | 99.1 % | 100.0 % | 76.5 % | 31.2 % | 100.0 % | 32.1 % | 0.011 | 0.013 | 0.000 | 29 ms | 31 ms |
| nano v1.2 | trained | 1.00 | 97.4 % | 100.0 % | 17.9 % | 83.8 % | 100.0 % | 11.9 % | 0.017 | 0.036 | 0.001 | 28 ms | 30 ms |
| mini v1.1 | base | 0.50 | 97.0 % | 97.8 % | 97.9 % | 4.2 % | 23.1 % | 54.5 % | 0.038 | 0.053 | 0.002 | 32 ms | 34 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2 | MLX CUDA GPU (NVIDIA L4) | 1400 | 30 ms | 38 ms | 31 ms | 48 ms | 2.2 s |
| nano v1.2 | MLX CUDA GPU (NVIDIA L4) | 1400 | 28 ms | 30 ms | 28 ms | 32 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA L4) | 1400 | 31 ms | 37 ms | 31 ms | 42 ms | 0.8 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 86.2 % | 0.0 % |
| 0.50 | 100.0 % | 86.2 % | 0.0 % |
| 0.55 | 76.7 % | 95.4 % | 76.6 % |
| 0.60 | 70.6 % | 98.4 % | 98.1 % |
| 0.65 | 69.1 % | 98.8 % | 100.0 % |
| 0.70 | 67.7 % | 99.0 % | 100.0 % |
| 0.75 | 67.4 % | 98.9 % | 100.0 % |
| 0.80 | 66.0 % | 99.2 % | 100.0 % |
| 0.85 | 64.8 % | 99.7 % | 100.0 % |
| 0.90 | 63.1 % | 100.0 % | 100.0 % |
| 0.95 | 59.2 % | 100.0 % | 100.0 % |
| 0.99 | 25.1 % | 100.0 % | 100.0 % |

**gate / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 78.8 % | 0.0 % |
| 0.50 | 100.0 % | 78.8 % | 0.0 % |
| 0.55 | 85.6 % | 82.9 % | 27.3 % |
| 0.60 | 76.1 % | 85.1 % | 39.0 % |
| 0.65 | 62.0 % | 91.0 % | 68.2 % |
| 0.70 | 58.6 % | 90.8 % | 79.9 % |
| 0.75 | 55.5 % | 91.2 % | 90.9 % |
| 0.80 | 47.7 % | 95.1 % | 98.1 % |
| 0.85 | 39.4 % | 98.5 % | 99.4 % |
| 0.90 | 31.8 % | 99.4 % | 100.0 % |
| 0.95 | 16.3 % | 100.0 % | 100.0 % |
| 0.99 | 1.9 % | 100.0 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 70.8 % | 0.0 % |
| 0.50 | 100.0 % | 70.8 % | 0.0 % |
| 0.55 | 90.6 % | 73.6 % | 12.3 % |
| 0.60 | 87.7 % | 73.9 % | 16.2 % |
| 0.65 | 85.1 % | 73.9 % | 18.2 % |
| 0.70 | 81.7 % | 75.1 % | 28.6 % |
| 0.75 | 78.1 % | 76.1 % | 37.0 % |
| 0.80 | 74.3 % | 77.5 % | 40.3 % |
| 0.85 | 67.8 % | 79.7 % | 42.9 % |
| 0.90 | 58.5 % | 83.9 % | 50.0 % |
| 0.95 | 37.3 % | 93.5 % | 66.2 % |
| 0.99 | 8.2 % | 100.0 % | 100.0 % |

**label / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.1 % | 0.0 % |
| 0.50 | 100.0 % | 99.1 % | 100.0 % |
| 0.55 | 99.6 % | 99.1 % | 100.0 % |
| 0.60 | 99.6 % | 99.1 % | 100.0 % |
| 0.65 | 99.6 % | 99.1 % | 100.0 % |
| 0.70 | 99.1 % | 99.6 % | 100.0 % |
| 0.75 | 99.1 % | 99.6 % | 100.0 % |
| 0.80 | 98.7 % | 99.6 % | 100.0 % |
| 0.85 | 97.9 % | 100.0 % | 100.0 % |
| 0.90 | 96.2 % | 100.0 % | 100.0 % |
| 0.95 | 92.7 % | 100.0 % | 100.0 % |
| 0.99 | 85.9 % | 100.0 % | 100.0 % |

**label / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.4 % | 0.0 % |
| 0.50 | 100.0 % | 97.4 % | 76.9 % |
| 0.55 | 100.0 % | 97.4 % | 88.5 % |
| 0.60 | 99.6 % | 97.4 % | 96.2 % |
| 0.65 | 99.1 % | 97.4 % | 96.2 % |
| 0.70 | 97.9 % | 98.3 % | 96.2 % |
| 0.75 | 97.4 % | 98.7 % | 100.0 % |
| 0.80 | 96.2 % | 99.6 % | 100.0 % |
| 0.85 | 95.7 % | 99.6 % | 100.0 % |
| 0.90 | 94.4 % | 99.5 % | 100.0 % |
| 0.95 | 93.6 % | 99.5 % | 100.0 % |
| 0.99 | 75.2 % | 100.0 % | 100.0 % |

**label / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.0 % | 0.0 % |
| 0.50 | 97.9 % | 97.8 % | 23.1 % |
| 0.55 | 96.6 % | 98.2 % | 42.3 % |
| 0.60 | 95.3 % | 98.7 % | 57.7 % |
| 0.65 | 94.0 % | 98.6 % | 76.9 % |
| 0.70 | 92.3 % | 99.1 % | 96.2 % |
| 0.75 | 90.6 % | 99.5 % | 100.0 % |
| 0.80 | 88.5 % | 100.0 % | 100.0 % |
| 0.85 | 85.5 % | 100.0 % | 100.0 % |
| 0.90 | 79.9 % | 100.0 % | 100.0 % |
| 0.95 | 70.1 % | 100.0 % | 100.0 % |
| 0.99 | 48.7 % | 100.0 % | 100.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2** (ECE 0.033)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 290 | 0.526 | 0.569 |
| 0.6-0.7 | 28 | 0.646 | 0.857 |
| 0.7-0.8 | 17 | 0.766 | 0.882 |
| 0.8-0.9 | 29 | 0.853 | 0.828 |
| 0.9-1.0 | 622 | 0.982 | 1.000 |

**gate / nano v1.2** (ECE 0.034)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 236 | 0.545 | 0.589 |
| 0.6-0.7 | 172 | 0.639 | 0.657 |
| 0.7-0.8 | 108 | 0.763 | 0.722 |
| 0.8-0.9 | 156 | 0.849 | 0.865 |
| 0.9-1.0 | 314 | 0.951 | 0.994 |

**gate / mini v1.1** (ECE 0.149)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 121 | 0.532 | 0.488 |
| 0.6-0.7 | 59 | 0.655 | 0.576 |
| 0.7-0.8 | 73 | 0.749 | 0.507 |
| 0.8-0.9 | 156 | 0.856 | 0.538 |
| 0.9-1.0 | 577 | 0.959 | 0.839 |

**label / mini v1.2** (ECE 0.011)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.543 | 1.000 |
| 0.6-0.7 | 1 | 0.653 | 0.000 |
| 0.7-0.8 | 1 | 0.794 | 1.000 |
| 0.8-0.9 | 6 | 0.865 | 0.833 |
| 0.9-1.0 | 225 | 0.995 | 1.000 |

**label / nano v1.2** (ECE 0.017)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.585 | 1.000 |
| 0.6-0.7 | 4 | 0.659 | 0.500 |
| 0.7-0.8 | 4 | 0.770 | 0.250 |
| 0.8-0.9 | 4 | 0.862 | 1.000 |
| 0.9-1.0 | 221 | 0.994 | 0.995 |

**label / mini v1.1** (ECE 0.038)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 5 | 0.432 | 0.600 |
| 0.5-0.6 | 6 | 0.560 | 0.667 |
| 0.6-0.7 | 7 | 0.662 | 0.857 |
| 0.7-0.8 | 9 | 0.748 | 0.778 |
| 0.8-0.9 | 20 | 0.864 | 1.000 |
| 0.9-1.0 | 187 | 0.984 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 90.1 % | 91.5 % | 93.9 % | 27 ms | 29 ms |
| 129-256 | 390 | 82.0 % | 93.0 % | 77.1 % | 30 ms | 33 ms |
| 257-512 | 365 | 87.0 % | 96.0 % | 77.7 % | 35 ms | 40 ms |

**gate / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 84.3 % | 95.4 % | 69.6 % | 28 ms | 29 ms |
| 129-256 | 390 | 76.6 % | 82.1 % | 70.3 % | 28 ms | 30 ms |
| 257-512 | 365 | 75.9 % | 80.6 % | 71.8 % | 29 ms | 30 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 76.7 % | 77.3 % | 94.2 % | 28 ms | 31 ms |
| 129-256 | 390 | 67.4 % | 75.7 % | 76.6 % | 30 ms | 33 ms |
| 257-512 | 365 | 68.7 % | 69.0 % | 98.8 % | 35 ms | 40 ms |

**label / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 99.1 % | 100.0 % | 76.5 % | 29 ms | 31 ms |

**label / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 97.4 % | 100.0 % | 17.9 % | 28 ms | 30 ms |

**label / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 97.0 % | 97.8 % | 97.9 % | 32 ms | 34 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
