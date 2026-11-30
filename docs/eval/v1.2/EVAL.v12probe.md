# Ojas evaluation

Generated 2026-11-30 01:08 UTC by `scripts/eval/run_eval.py --gold data/v1.2/probe.jsonl --no-haiku --run 'label=mini v1.2,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v12probe.json --out-md data/eval/EVAL.v12probe.md --preds-dir data/eval/preds-v12probe` (commit ?).

- Gold set: `data/v1.2/probe.jsonl`, 512 items, sha256 `8b73204e6eb5c5c1...`
- Items per task: gate 432 (56 ambiguous), label 80 (8 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2 | 90-95 % | 88.5 % of 340 answered (coverage 90.4 % of 376 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2 | 90-95 % | 83.4 % of 271 answered (coverage 72.1 % of 376 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2 | no number set; read with accuracy | 14.4 % overall; 46.4 % of designed-ambiguous items; precision 41.9 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2 | no number set; read with accuracy | 29.4 % overall; 39.3 % of designed-ambiguous items; precision 17.3 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.021, Brier 0.195 | ECE within 0.05; ~0.9-confidence answers right 92 % (within 5 points) |
| Calibration (gate), nano v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.040, Brier 0.310 | ECE within 0.05; ~0.9-confidence answers right 91 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 30 ms, p95 38 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 25 ms, p95 29 ms | meets (<1 s) |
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
| mini v1.2 | trained | 0.52 | 84.3 % | 88.5 % | 90.4 % | 14.4 % | 46.4 % | 41.9 % | 0.021 | 0.195 | 0.038 | 30 ms | 38 ms |
| nano v1.2 | trained | 0.63 | 77.4 % | 83.4 % | 72.1 % | 29.4 % | 39.3 % | 17.3 % | 0.040 | 0.310 | 0.098 | 25 ms | 27 ms |
| mini v1.1 | base | 0.56 | 72.3 % | 76.8 % | 85.9 % | 14.8 % | 19.6 % | 17.2 % | 0.099 | 0.384 | 0.144 | 29 ms | 37 ms |

### label (72 clear + 8 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 1.00 | 77.8 % | 86.4 % | 30.6 % | 72.5 % | 100.0 % | 13.8 % | 0.125 | 0.348 | 0.102 | 27 ms | 32 ms |
| nano v1.2 | trained | 1.00 | 75.0 % | n/a | 0.0 % | 100.0 % | 100.0 % | 10.0 % | 0.116 | 0.362 | 0.065 | 27 ms | 31 ms |
| mini v1.1 | base | 0.50 | 62.5 % | 65.2 % | 91.7 % | 8.8 % | 12.5 % | 14.3 % | 0.217 | 0.574 | 0.286 | 27 ms | 31 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2 | MLX CUDA GPU (NVIDIA L4) | 512 | 30 ms | 38 ms | 31 ms | 44 ms | 2.3 s |
| nano v1.2 | MLX CUDA GPU (NVIDIA L4) | 512 | 25 ms | 29 ms | 25 ms | 32 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA L4) | 512 | 29 ms | 37 ms | 30 ms | 43 ms | 0.7 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 84.3 % | 0.0 % |
| 0.50 | 100.0 % | 84.3 % | 0.0 % |
| 0.55 | 81.6 % | 91.9 % | 71.4 % |
| 0.60 | 77.7 % | 93.2 % | 82.1 % |
| 0.65 | 76.1 % | 94.1 % | 83.9 % |
| 0.70 | 75.3 % | 94.3 % | 89.3 % |
| 0.75 | 73.1 % | 95.6 % | 92.9 % |
| 0.80 | 71.3 % | 95.9 % | 98.2 % |
| 0.85 | 67.6 % | 96.5 % | 100.0 % |
| 0.90 | 63.8 % | 96.2 % | 100.0 % |
| 0.95 | 54.8 % | 97.6 % | 100.0 % |
| 0.99 | 21.0 % | 100.0 % | 100.0 % |

**gate / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 77.4 % | 0.0 % |
| 0.50 | 100.0 % | 77.4 % | 0.0 % |
| 0.55 | 88.8 % | 79.6 % | 19.6 % |
| 0.60 | 76.6 % | 82.3 % | 28.6 % |
| 0.65 | 70.2 % | 84.5 % | 41.1 % |
| 0.70 | 63.0 % | 86.9 % | 51.8 % |
| 0.75 | 58.0 % | 88.1 % | 69.6 % |
| 0.80 | 51.3 % | 90.7 % | 91.1 % |
| 0.85 | 41.8 % | 93.6 % | 98.2 % |
| 0.90 | 27.7 % | 97.1 % | 100.0 % |
| 0.95 | 10.6 % | 100.0 % | 100.0 % |
| 0.99 | 1.3 % | 100.0 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 72.3 % | 0.0 % |
| 0.50 | 100.0 % | 72.3 % | 0.0 % |
| 0.55 | 86.7 % | 76.1 % | 16.1 % |
| 0.60 | 80.6 % | 76.2 % | 23.2 % |
| 0.65 | 75.0 % | 77.7 % | 25.0 % |
| 0.70 | 71.0 % | 79.0 % | 26.8 % |
| 0.75 | 67.0 % | 79.4 % | 37.5 % |
| 0.80 | 60.4 % | 81.5 % | 41.1 % |
| 0.85 | 54.3 % | 82.8 % | 46.4 % |
| 0.90 | 46.0 % | 85.0 % | 55.4 % |
| 0.95 | 34.3 % | 88.4 % | 80.4 % |
| 0.99 | 8.5 % | 100.0 % | 96.4 % |

**label / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 77.8 % | 0.0 % |
| 0.50 | 98.6 % | 77.5 % | 37.5 % |
| 0.55 | 94.4 % | 77.9 % | 37.5 % |
| 0.60 | 87.5 % | 82.5 % | 37.5 % |
| 0.65 | 86.1 % | 83.9 % | 37.5 % |
| 0.70 | 83.3 % | 83.3 % | 37.5 % |
| 0.75 | 83.3 % | 83.3 % | 37.5 % |
| 0.80 | 77.8 % | 83.9 % | 62.5 % |
| 0.85 | 73.6 % | 86.8 % | 75.0 % |
| 0.90 | 61.1 % | 90.9 % | 75.0 % |
| 0.95 | 55.6 % | 92.5 % | 87.5 % |
| 0.99 | 45.8 % | 90.9 % | 100.0 % |

**label / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 75.0 % | 0.0 % |
| 0.50 | 98.6 % | 76.1 % | 25.0 % |
| 0.55 | 93.1 % | 79.1 % | 25.0 % |
| 0.60 | 84.7 % | 82.0 % | 37.5 % |
| 0.65 | 81.9 % | 83.1 % | 62.5 % |
| 0.70 | 76.4 % | 87.3 % | 62.5 % |
| 0.75 | 69.4 % | 90.0 % | 62.5 % |
| 0.80 | 63.9 % | 93.5 % | 62.5 % |
| 0.85 | 56.9 % | 95.1 % | 100.0 % |
| 0.90 | 51.4 % | 100.0 % | 100.0 % |
| 0.95 | 38.9 % | 100.0 % | 100.0 % |
| 0.99 | 18.1 % | 100.0 % | 100.0 % |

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
| 0.85 | 50.0 % | 69.4 % | 75.0 % |
| 0.90 | 41.7 % | 73.3 % | 75.0 % |
| 0.95 | 36.1 % | 73.1 % | 75.0 % |
| 0.99 | 25.0 % | 66.7 % | 87.5 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2** (ECE 0.021)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 84 | 0.528 | 0.536 |
| 0.6-0.7 | 9 | 0.639 | 0.556 |
| 0.7-0.8 | 15 | 0.747 | 0.667 |
| 0.8-0.9 | 28 | 0.849 | 0.929 |
| 0.9-1.0 | 240 | 0.975 | 0.963 |

**gate / nano v1.2** (ECE 0.040)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 88 | 0.551 | 0.614 |
| 0.6-0.7 | 51 | 0.652 | 0.608 |
| 0.7-0.8 | 44 | 0.756 | 0.705 |
| 0.8-0.9 | 89 | 0.854 | 0.831 |
| 0.9-1.0 | 104 | 0.943 | 0.971 |

**gate / mini v1.1** (ECE 0.099)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 73 | 0.540 | 0.562 |
| 0.6-0.7 | 36 | 0.646 | 0.556 |
| 0.7-0.8 | 40 | 0.759 | 0.650 |
| 0.8-0.9 | 54 | 0.853 | 0.704 |
| 0.9-1.0 | 173 | 0.966 | 0.850 |

**label / mini v1.2** (ECE 0.125)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 1 | 0.379 | 1.000 |
| 0.5-0.6 | 8 | 0.554 | 0.375 |
| 0.6-0.7 | 3 | 0.677 | 0.667 |
| 0.7-0.8 | 4 | 0.774 | 0.750 |
| 0.8-0.9 | 12 | 0.861 | 0.583 |
| 0.9-1.0 | 44 | 0.988 | 0.909 |

**label / nano v1.2** (ECE 0.116)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.459 | 0.000 |
| 0.5-0.6 | 10 | 0.548 | 0.400 |
| 0.6-0.7 | 6 | 0.668 | 0.333 |
| 0.7-0.8 | 9 | 0.748 | 0.556 |
| 0.8-0.9 | 9 | 0.838 | 0.667 |
| 0.9-1.0 | 37 | 0.969 | 1.000 |

**label / mini v1.1** (ECE 0.217)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 3 | 0.361 | 0.000 |
| 0.4-0.5 | 3 | 0.478 | 0.667 |
| 0.5-0.6 | 14 | 0.554 | 0.571 |
| 0.6-0.7 | 6 | 0.635 | 0.833 |
| 0.7-0.8 | 4 | 0.741 | 0.500 |
| 0.8-0.9 | 12 | 0.849 | 0.500 |
| 0.9-1.0 | 30 | 0.979 | 0.733 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 84.4 % | 87.0 % | 91.7 % | 27 ms | 29 ms |
| 129-256 | 150 | 85.1 % | 91.4 % | 86.6 % | 30 ms | 32 ms |
| 257-512 | 139 | 83.5 % | 87.1 % | 93.2 % | 35 ms | 41 ms |

**gate / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 80.7 % | 91.2 % | 73.4 % | 24 ms | 27 ms |
| 129-256 | 150 | 77.6 % | 82.4 % | 67.9 % | 24 ms | 27 ms |
| 257-512 | 139 | 74.4 % | 78.0 % | 75.2 % | 26 ms | 28 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 143 | 79.8 % | 83.7 % | 89.9 % | 27 ms | 28 ms |
| 129-256 | 150 | 71.6 % | 76.1 % | 81.3 % | 29 ms | 32 ms |
| 257-512 | 139 | 66.9 % | 71.6 % | 87.2 % | 34 ms | 41 ms |

**label / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 77.8 % | 86.4 % | 30.6 % | 27 ms | 32 ms |

**label / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 75.0 % | n/a | 0.0 % | 27 ms | 31 ms |

**label / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 62.5 % | 65.2 % | 91.7 % | 27 ms | 31 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
