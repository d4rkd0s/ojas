# Ojas evaluation

Generated 2026-12-01 00:38 UTC by `scripts/eval/run_eval.py --gold data/v1.2/probe.jsonl --no-haiku --run 'label=mini v1.2.1,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2.1,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v12probe.json --out-md data/eval/EVAL.v12probe.md --preds-dir data/eval/preds-v12probe` (commit ?).

- Gold set: `data/v1.2/probe.jsonl`, 512 items, sha256 `8b73204e6eb5c5c1...`
- Items per task: gate 432 (56 ambiguous), label 80 (8 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2.1 | 90-95 % | 88.5 % of 348 answered (coverage 92.6 % of 376 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2.1 | 90-95 % | 85.9 % of 327 answered (coverage 87.0 % of 376 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2.1 | no number set; read with accuracy | 8.8 % overall; 17.9 % of designed-ambiguous items; precision 26.3 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2.1 | no number set; read with accuracy | 18.8 % overall; 57.1 % of designed-ambiguous items; precision 39.5 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.016, Brier 0.184 | ECE within 0.05; ~0.9-confidence answers right 88 % (within 5 points) |
| Calibration (gate), nano v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.028, Brier 0.246 | ECE within 0.05; ~0.9-confidence answers right 91 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 31 ms, p95 42 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 27 ms, p95 31 ms | meets (<1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 512 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (376 clear + 56 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.52 | 84.8 % | 88.5 % | 92.6 % | 8.8 % | 17.9 % | 26.3 % | 0.016 | 0.184 | 0.031 | 30 ms | 42 ms |
| nano v1.2.1 | trained | 0.54 | 81.9 % | 85.9 % | 87.0 % | 18.8 % | 57.1 % | 39.5 % | 0.028 | 0.246 | 0.062 | 27 ms | 29 ms |
| mini v1.1 | base | 0.56 | 72.3 % | 77.0 % | 85.6 % | 15.0 % | 19.6 % | 16.9 % | 0.099 | 0.384 | 0.144 | 31 ms | 42 ms |

### label (72 clear + 8 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.94 | 76.4 % | 91.8 % | 68.1 % | 37.5 % | 87.5 % | 23.3 % | 0.148 | 0.360 | 0.066 | 32 ms | 37 ms |
| nano v1.2.1 | trained | 0.28 | 76.4 % | 76.4 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.133 | 0.385 | 0.082 | 28 ms | 36 ms |
| mini v1.1 | base | 0.50 | 62.5 % | 65.2 % | 91.7 % | 8.8 % | 12.5 % | 14.3 % | 0.217 | 0.574 | 0.286 | 29 ms | 33 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 512 | 31 ms | 42 ms | 33 ms | 49 ms | 2.6 s |
| nano v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 512 | 27 ms | 31 ms | 28 ms | 36 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 512 | 30 ms | 42 ms | 32 ms | 45 ms | 0.9 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 84.8 % | 0.0 % |
| 0.50 | 100.0 % | 84.8 % | 0.0 % |
| 0.55 | 85.9 % | 91.6 % | 33.9 % |
| 0.60 | 78.7 % | 93.9 % | 58.9 % |
| 0.65 | 76.1 % | 94.8 % | 73.2 % |
| 0.70 | 73.4 % | 95.7 % | 80.4 % |
| 0.75 | 71.5 % | 95.9 % | 91.1 % |
| 0.80 | 70.2 % | 96.6 % | 98.2 % |
| 0.85 | 66.5 % | 96.8 % | 98.2 % |
| 0.90 | 61.2 % | 97.4 % | 100.0 % |
| 0.95 | 50.5 % | 99.5 % | 100.0 % |
| 0.99 | 10.6 % | 100.0 % | 100.0 % |

**gate / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 81.9 % | 0.0 % |
| 0.50 | 100.0 % | 81.9 % | 0.0 % |
| 0.55 | 85.6 % | 86.0 % | 58.9 % |
| 0.60 | 81.4 % | 87.6 % | 66.1 % |
| 0.65 | 78.5 % | 88.8 % | 76.8 % |
| 0.70 | 74.7 % | 89.7 % | 85.7 % |
| 0.75 | 72.1 % | 90.8 % | 92.9 % |
| 0.80 | 66.2 % | 93.2 % | 94.6 % |
| 0.85 | 59.8 % | 94.2 % | 96.4 % |
| 0.90 | 49.5 % | 94.6 % | 96.4 % |
| 0.95 | 29.8 % | 97.3 % | 100.0 % |
| 0.99 | 4.5 % | 100.0 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 72.3 % | 0.0 % |
| 0.50 | 100.0 % | 72.3 % | 0.0 % |
| 0.55 | 86.7 % | 76.1 % | 16.1 % |
| 0.60 | 80.6 % | 76.2 % | 23.2 % |
| 0.65 | 75.0 % | 77.7 % | 25.0 % |
| 0.70 | 71.0 % | 79.0 % | 28.6 % |
| 0.75 | 67.0 % | 79.4 % | 37.5 % |
| 0.80 | 60.4 % | 81.5 % | 41.1 % |
| 0.85 | 54.0 % | 82.8 % | 46.4 % |
| 0.90 | 46.0 % | 85.0 % | 55.4 % |
| 0.95 | 34.3 % | 88.4 % | 80.4 % |
| 0.99 | 8.8 % | 100.0 % | 96.4 % |

**label / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 76.4 % | 0.0 % |
| 0.50 | 100.0 % | 76.4 % | 37.5 % |
| 0.55 | 98.6 % | 76.1 % | 50.0 % |
| 0.60 | 95.8 % | 78.3 % | 50.0 % |
| 0.65 | 91.7 % | 77.3 % | 50.0 % |
| 0.70 | 86.1 % | 80.6 % | 62.5 % |
| 0.75 | 83.3 % | 83.3 % | 62.5 % |
| 0.80 | 80.6 % | 86.2 % | 62.5 % |
| 0.85 | 79.2 % | 86.0 % | 62.5 % |
| 0.90 | 72.2 % | 90.4 % | 62.5 % |
| 0.95 | 63.9 % | 93.5 % | 87.5 % |
| 0.99 | 45.8 % | 100.0 % | 100.0 % |

**label / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 76.4 % | 0.0 % |
| 0.50 | 98.6 % | 76.1 % | 37.5 % |
| 0.55 | 98.6 % | 76.1 % | 62.5 % |
| 0.60 | 93.1 % | 76.1 % | 75.0 % |
| 0.65 | 88.9 % | 78.1 % | 75.0 % |
| 0.70 | 80.6 % | 82.8 % | 87.5 % |
| 0.75 | 75.0 % | 87.0 % | 87.5 % |
| 0.80 | 70.8 % | 88.2 % | 87.5 % |
| 0.85 | 62.5 % | 93.3 % | 87.5 % |
| 0.90 | 55.6 % | 92.5 % | 100.0 % |
| 0.95 | 44.4 % | 96.9 % | 100.0 % |
| 0.99 | 23.6 % | 100.0 % | 100.0 % |

**label / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 62.5 % | 0.0 % |
| 0.50 | 91.7 % | 65.2 % | 12.5 % |
| 0.55 | 84.7 % | 65.6 % | 25.0 % |
| 0.60 | 72.2 % | 67.3 % | 50.0 % |
| 0.65 | 65.3 % | 66.0 % | 50.0 % |
| 0.70 | 63.9 % | 65.2 % | 50.0 % |
| 0.75 | 61.1 % | 68.2 % | 50.0 % |
| 0.80 | 58.3 % | 66.7 % | 62.5 % |
| 0.85 | 48.6 % | 71.4 % | 75.0 % |
| 0.90 | 41.7 % | 73.3 % | 75.0 % |
| 0.95 | 36.1 % | 73.1 % | 75.0 % |
| 0.99 | 25.0 % | 66.7 % | 87.5 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2.1** (ECE 0.016)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 80 | 0.540 | 0.512 |
| 0.6-0.7 | 20 | 0.646 | 0.700 |
| 0.7-0.8 | 12 | 0.746 | 0.750 |
| 0.8-0.9 | 34 | 0.853 | 0.912 |
| 0.9-1.0 | 230 | 0.970 | 0.974 |

**gate / nano v1.2.1** (ECE 0.028)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 70 | 0.534 | 0.571 |
| 0.6-0.7 | 25 | 0.650 | 0.640 |
| 0.7-0.8 | 32 | 0.758 | 0.625 |
| 0.8-0.9 | 63 | 0.859 | 0.889 |
| 0.9-1.0 | 186 | 0.954 | 0.946 |

**gate / mini v1.1** (ECE 0.099)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 73 | 0.540 | 0.562 |
| 0.6-0.7 | 36 | 0.646 | 0.556 |
| 0.7-0.8 | 40 | 0.759 | 0.650 |
| 0.8-0.9 | 54 | 0.853 | 0.704 |
| 0.9-1.0 | 173 | 0.966 | 0.850 |

**label / mini v1.2.1** (ECE 0.148)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 3 | 0.564 | 0.333 |
| 0.6-0.7 | 7 | 0.645 | 0.571 |
| 0.7-0.8 | 4 | 0.756 | 0.000 |
| 0.8-0.9 | 6 | 0.868 | 0.500 |
| 0.9-1.0 | 52 | 0.985 | 0.904 |

**label / nano v1.2.1** (ECE 0.133)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.493 | 1.000 |
| 0.5-0.6 | 4 | 0.567 | 0.750 |
| 0.6-0.7 | 9 | 0.656 | 0.333 |
| 0.7-0.8 | 7 | 0.738 | 0.429 |
| 0.8-0.9 | 11 | 0.845 | 0.727 |
| 0.9-1.0 | 40 | 0.973 | 0.925 |

**label / mini v1.1** (ECE 0.217)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 3 | 0.362 | 0.000 |
| 0.4-0.5 | 3 | 0.478 | 0.667 |
| 0.5-0.6 | 14 | 0.553 | 0.571 |
| 0.6-0.7 | 6 | 0.635 | 0.833 |
| 0.7-0.8 | 4 | 0.741 | 0.500 |
| 0.8-0.9 | 12 | 0.848 | 0.500 |
| 0.9-1.0 | 30 | 0.979 | 0.733 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 83.5 % | 86.4 % | 94.5 % | 29 ms | 32 ms |
| 129-256 | 150 | 86.6 % | 90.8 % | 88.8 % | 29 ms | 33 ms |
| 257-512 | 139 | 84.2 % | 88.1 % | 94.7 % | 38 ms | 44 ms |

**gate / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 82.6 % | 89.1 % | 84.4 % | 27 ms | 28 ms |
| 129-256 | 150 | 81.3 % | 85.5 % | 82.1 % | 27 ms | 28 ms |
| 257-512 | 139 | 82.0 % | 84.0 % | 94.0 % | 28 ms | 30 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 79.8 % | 83.7 % | 89.9 % | 28 ms | 32 ms |
| 129-256 | 150 | 71.6 % | 76.9 % | 80.6 % | 29 ms | 33 ms |
| 257-512 | 139 | 66.9 % | 71.6 % | 87.2 % | 38 ms | 44 ms |

**label / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 76.4 % | 91.8 % | 68.1 % | 32 ms | 37 ms |

**label / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 76.4 % | 76.4 % | 100.0 % | 28 ms | 36 ms |

**label / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 62.5 % | 65.2 % | 91.7 % | 29 ms | 33 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
