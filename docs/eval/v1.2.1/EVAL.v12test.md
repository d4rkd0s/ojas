# Ojas evaluation

Generated 2026-12-01 00:37 UTC by `scripts/eval/run_eval.py --gold data/v1.2/test.jsonl --no-haiku --run 'label=mini v1.2.1,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2.1,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v12test.json --out-md data/eval/EVAL.v12test.md --preds-dir data/eval/preds-v12test` (commit ?).

- Gold set: `data/v1.2/test.jsonl`, 1400 items, sha256 `0f989fe537654a96...`
- Items per task: gate 1140 (154 ambiguous), label 260 (26 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2.1 | 90-95 % | 92.0 % of 838 answered (coverage 85.0 % of 986 clear) | in band |
| Accuracy on answered gate questions, nano v1.2.1 | 90-95 % | 93.0 % of 814 answered (coverage 82.6 % of 986 clear) | in band |
| Abstain rate (gate), mini v1.2.1 | no number set; read with accuracy | 20.0 % overall; 51.9 % of designed-ambiguous items; precision 35.1 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2.1 | no number set; read with accuracy | 26.3 % overall; 83.1 % of designed-ambiguous items; precision 42.7 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.024, Brier 0.162 | ECE within 0.05; ~0.9-confidence answers right 100 % (off by more than 5 points) |
| Calibration (gate), nano v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.038, Brier 0.174 | ECE within 0.05; ~0.9-confidence answers right 99 % (off by more than 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 34 ms, p95 44 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 32 ms, p95 35 ms | meets (<1 s) |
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
| mini v1.2.1 | trained | 0.52 | 85.9 % | 92.0 % | 85.0 % | 20.0 % | 51.9 % | 35.1 % | 0.024 | 0.162 | 0.024 | 33 ms | 44 ms |
| nano v1.2.1 | trained | 0.54 | 85.4 % | 93.0 % | 82.6 % | 26.3 % | 83.1 % | 42.7 % | 0.038 | 0.174 | 0.026 | 32 ms | 35 ms |
| mini v1.1 | base | 0.56 | 70.8 % | 73.8 % | 89.5 % | 11.0 % | 13.6 % | 16.8 % | 0.149 | 0.416 | 0.129 | 35 ms | 45 ms |

### label (234 clear + 26 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.94 | 96.2 % | 100.0 % | 88.0 % | 20.8 % | 100.0 % | 48.1 % | 0.009 | 0.047 | 0.002 | 37 ms | 40 ms |
| nano v1.2.1 | trained | 0.28 | 98.7 % | 98.7 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.010 | 0.015 | 0.000 | 33 ms | 35 ms |
| mini v1.1 | base | 0.50 | 97.0 % | 97.8 % | 97.9 % | 4.2 % | 23.1 % | 54.5 % | 0.042 | 0.053 | 0.002 | 34 ms | 35 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1400 | 34 ms | 44 ms | 34 ms | 57 ms | 2.6 s |
| nano v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1400 | 32 ms | 35 ms | 32 ms | 37 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1400 | 35 ms | 44 ms | 36 ms | 48 ms | 0.9 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 85.9 % | 0.0 % |
| 0.50 | 100.0 % | 85.9 % | 0.0 % |
| 0.55 | 79.0 % | 94.9 % | 73.4 % |
| 0.60 | 73.1 % | 97.2 % | 92.2 % |
| 0.65 | 70.8 % | 98.3 % | 97.4 % |
| 0.70 | 69.6 % | 98.8 % | 98.1 % |
| 0.75 | 69.0 % | 99.1 % | 98.7 % |
| 0.80 | 68.2 % | 99.3 % | 99.4 % |
| 0.85 | 66.1 % | 100.0 % | 100.0 % |
| 0.90 | 63.6 % | 100.0 % | 100.0 % |
| 0.95 | 56.7 % | 100.0 % | 100.0 % |
| 0.99 | 11.7 % | 100.0 % | 100.0 % |

**gate / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 85.4 % | 0.0 % |
| 0.50 | 100.0 % | 85.4 % | 0.0 % |
| 0.55 | 81.0 % | 93.5 % | 87.0 % |
| 0.60 | 73.1 % | 96.7 % | 97.4 % |
| 0.65 | 71.6 % | 97.6 % | 98.7 % |
| 0.70 | 68.8 % | 98.7 % | 99.4 % |
| 0.75 | 65.6 % | 99.4 % | 100.0 % |
| 0.80 | 63.1 % | 99.7 % | 100.0 % |
| 0.85 | 59.8 % | 99.8 % | 100.0 % |
| 0.90 | 55.3 % | 99.8 % | 100.0 % |
| 0.95 | 42.5 % | 100.0 % | 100.0 % |
| 0.99 | 8.8 % | 100.0 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 70.8 % | 0.0 % |
| 0.50 | 100.0 % | 70.8 % | 0.0 % |
| 0.55 | 90.6 % | 73.6 % | 12.3 % |
| 0.60 | 87.7 % | 73.9 % | 16.2 % |
| 0.65 | 85.1 % | 73.9 % | 18.2 % |
| 0.70 | 81.7 % | 75.1 % | 28.6 % |
| 0.75 | 78.0 % | 76.1 % | 37.0 % |
| 0.80 | 74.3 % | 77.5 % | 40.3 % |
| 0.85 | 67.8 % | 79.7 % | 42.9 % |
| 0.90 | 58.5 % | 83.9 % | 50.0 % |
| 0.95 | 37.4 % | 93.5 % | 66.2 % |
| 0.99 | 8.2 % | 100.0 % | 100.0 % |

**label / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.2 % | 0.0 % |
| 0.50 | 100.0 % | 96.2 % | 92.3 % |
| 0.55 | 98.7 % | 96.5 % | 100.0 % |
| 0.60 | 97.4 % | 97.4 % | 100.0 % |
| 0.65 | 96.2 % | 97.8 % | 100.0 % |
| 0.70 | 94.4 % | 98.6 % | 100.0 % |
| 0.75 | 92.3 % | 99.5 % | 100.0 % |
| 0.80 | 91.9 % | 99.5 % | 100.0 % |
| 0.85 | 90.6 % | 100.0 % | 100.0 % |
| 0.90 | 88.0 % | 100.0 % | 100.0 % |
| 0.95 | 86.8 % | 100.0 % | 100.0 % |
| 0.99 | 82.1 % | 100.0 % | 100.0 % |

**label / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 98.7 % | 0.0 % |
| 0.50 | 100.0 % | 98.7 % | 100.0 % |
| 0.55 | 100.0 % | 98.7 % | 100.0 % |
| 0.60 | 99.6 % | 99.1 % | 100.0 % |
| 0.65 | 99.6 % | 99.1 % | 100.0 % |
| 0.70 | 99.6 % | 99.1 % | 100.0 % |
| 0.75 | 99.1 % | 99.1 % | 100.0 % |
| 0.80 | 98.3 % | 99.6 % | 100.0 % |
| 0.85 | 97.0 % | 100.0 % | 100.0 % |
| 0.90 | 97.0 % | 100.0 % | 100.0 % |
| 0.95 | 94.4 % | 100.0 % | 100.0 % |
| 0.99 | 88.0 % | 100.0 % | 100.0 % |

**label / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.0 % | 0.0 % |
| 0.50 | 97.9 % | 97.8 % | 23.1 % |
| 0.55 | 96.6 % | 98.2 % | 42.3 % |
| 0.60 | 95.3 % | 98.7 % | 57.7 % |
| 0.65 | 94.0 % | 98.6 % | 76.9 % |
| 0.70 | 91.9 % | 99.1 % | 96.2 % |
| 0.75 | 90.6 % | 99.5 % | 100.0 % |
| 0.80 | 88.5 % | 100.0 % | 100.0 % |
| 0.85 | 85.5 % | 100.0 % | 100.0 % |
| 0.90 | 79.9 % | 100.0 % | 100.0 % |
| 0.95 | 70.1 % | 100.0 % | 100.0 % |
| 0.99 | 48.7 % | 100.0 % | 100.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2.1** (ECE 0.024)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 265 | 0.531 | 0.551 |
| 0.6-0.7 | 35 | 0.642 | 0.657 |
| 0.7-0.8 | 14 | 0.754 | 0.786 |
| 0.8-0.9 | 45 | 0.857 | 0.889 |
| 0.9-1.0 | 627 | 0.975 | 1.000 |

**gate / nano v1.2.1** (ECE 0.038)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 265 | 0.534 | 0.547 |
| 0.6-0.7 | 43 | 0.653 | 0.651 |
| 0.7-0.8 | 56 | 0.749 | 0.875 |
| 0.8-0.9 | 77 | 0.858 | 0.987 |
| 0.9-1.0 | 545 | 0.967 | 0.998 |

**gate / mini v1.1** (ECE 0.149)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 121 | 0.532 | 0.488 |
| 0.6-0.7 | 59 | 0.655 | 0.576 |
| 0.7-0.8 | 73 | 0.749 | 0.507 |
| 0.8-0.9 | 156 | 0.856 | 0.538 |
| 0.9-1.0 | 577 | 0.959 | 0.839 |

**label / mini v1.2.1** (ECE 0.009)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 6 | 0.554 | 0.500 |
| 0.6-0.7 | 7 | 0.657 | 0.571 |
| 0.7-0.8 | 6 | 0.731 | 0.667 |
| 0.8-0.9 | 9 | 0.861 | 0.889 |
| 0.9-1.0 | 206 | 0.997 | 1.000 |

**label / nano v1.2.1** (ECE 0.010)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.554 | 0.000 |
| 0.7-0.8 | 3 | 0.750 | 0.667 |
| 0.8-0.9 | 3 | 0.824 | 0.667 |
| 0.9-1.0 | 227 | 0.996 | 1.000 |

**label / mini v1.1** (ECE 0.042)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 1 | 0.399 | 0.000 |
| 0.4-0.5 | 4 | 0.441 | 0.750 |
| 0.5-0.6 | 6 | 0.560 | 0.667 |
| 0.6-0.7 | 8 | 0.667 | 0.875 |
| 0.7-0.8 | 8 | 0.754 | 0.750 |
| 0.8-0.9 | 20 | 0.864 | 1.000 |
| 0.9-1.0 | 187 | 0.984 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 85.9 % | 90.0 % | 92.7 % | 29 ms | 34 ms |
| 129-256 | 390 | 81.1 % | 92.3 % | 77.4 % | 31 ms | 37 ms |
| 257-512 | 365 | 91.0 % | 93.9 % | 85.8 % | 40 ms | 46 ms |

**gate / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 88.8 % | 93.1 % | 87.9 % | 32 ms | 33 ms |
| 129-256 | 390 | 82.6 % | 94.0 % | 76.0 % | 32 ms | 34 ms |
| 257-512 | 365 | 85.1 % | 91.9 % | 84.5 % | 33 ms | 35 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 385 | 76.7 % | 77.3 % | 94.2 % | 34 ms | 37 ms |
| 129-256 | 390 | 67.4 % | 75.7 % | 76.6 % | 35 ms | 38 ms |
| 257-512 | 365 | 68.7 % | 69.0 % | 98.8 % | 41 ms | 46 ms |

**label / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 96.2 % | 100.0 % | 88.0 % | 37 ms | 40 ms |

**label / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 98.7 % | 98.7 % | 100.0 % | 33 ms | 35 ms |

**label / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 260 | 97.0 % | 97.8 % | 97.9 % | 34 ms | 35 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
