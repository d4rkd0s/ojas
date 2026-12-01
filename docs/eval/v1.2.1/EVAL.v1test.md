# Ojas evaluation

Generated 2026-12-01 00:30 UTC by `scripts/eval/run_eval.py --gold data/v1/test.jsonl --no-haiku --run 'label=mini v1.2.1,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2.1,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v1test.json --out-md data/eval/EVAL.v1test.md --preds-dir data/eval/preds-v1test` (commit ?).

- Gold set: `data/v1/test.jsonl`, 1826 items, sha256 `b3a6b377efa95891...`
- Items per task: gate 1695 (135 ambiguous), change-type 116 (17 ambiguous), risk-level 15 (2 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2.1 | 90-95 % | 89.8 % of 1542 answered (coverage 98.8 % of 1560 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2.1 | 90-95 % | 86.4 % of 1518 answered (coverage 97.3 % of 1560 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2.1 | no number set; read with accuracy | 3.6 % overall; 31.9 % of designed-ambiguous items; precision 70.5 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2.1 | no number set; read with accuracy | 6.9 % overall; 55.6 % of designed-ambiguous items; precision 64.1 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.029, Brier 0.163 | ECE within 0.05; ~0.9-confidence answers right 86 % (off by more than 5 points) |
| Calibration (gate), nano v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.037, Brier 0.225 | ECE within 0.05; ~0.9-confidence answers right 83 % (off by more than 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 41 ms, p95 61 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 34 ms, p95 48 ms | meets (<1 s) |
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
| mini v1.2.1 | trained | 0.52 | 89.3 % | 89.8 % | 98.8 % | 3.6 % | 31.9 % | 70.5 % | 0.029 | 0.163 | 0.028 | 41 ms | 60 ms |
| nano v1.2.1 | trained | 0.54 | 85.5 % | 86.4 % | 97.3 % | 6.9 % | 55.6 % | 64.1 % | 0.037 | 0.225 | 0.058 | 34 ms | 46 ms |
| mini v1.1 | base | 0.56 | 89.7 % | 90.8 % | 96.1 % | 7.2 % | 45.2 % | 50.0 % | 0.017 | 0.164 | 0.030 | 41 ms | 58 ms |

### change-type (99 clear + 17 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.11 | 97.0 % | 97.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.022 | 0.044 | 0.001 | 51 ms | 67 ms |
| nano v1.2.1 | trained | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.043 | 0.085 | 0.033 | 44 ms | 55 ms |
| mini v1.1 | base | 0.11 | 97.0 % | 97.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.031 | 0.048 | 0.002 | 53 ms | 68 ms |

### risk-level (13 clear + 2 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.68 | 100.0 % | 100.0 % | 92.3 % | 20.0 % | 100.0 % | 66.7 % | 0.138 | 0.054 | 0.000 | 43 ms | 52 ms |
| nano v1.2.1 | trained | 0.58 | 92.3 % | 92.3 % | 100.0 % | 13.3 % | 100.0 % | 100.0 % | 0.117 | 0.095 | 0.006 | 35 ms | 41 ms |
| mini v1.1 | base | 0.73 | 100.0 % | 100.0 % | 69.2 % | 40.0 % | 100.0 % | 33.3 % | 0.163 | 0.084 | 0.000 | 44 ms | 53 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 41 ms | 61 ms | 44 ms | 86 ms | 11.9 s |
| nano v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 34 ms | 48 ms | 36 ms | 58 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 41 ms | 60 ms | 44 ms | 69 ms | 10.3 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 89.3 % | 0.0 % |
| 0.50 | 100.0 % | 89.3 % | 0.0 % |
| 0.55 | 97.7 % | 90.2 % | 50.4 % |
| 0.60 | 95.0 % | 91.3 % | 66.7 % |
| 0.65 | 92.6 % | 91.6 % | 70.4 % |
| 0.70 | 90.1 % | 92.2 % | 79.3 % |
| 0.75 | 87.6 % | 93.2 % | 82.2 % |
| 0.80 | 84.4 % | 93.6 % | 87.4 % |
| 0.85 | 80.6 % | 94.5 % | 94.1 % |
| 0.90 | 74.2 % | 95.4 % | 95.6 % |
| 0.95 | 62.8 % | 96.9 % | 98.5 % |
| 0.99 | 21.7 % | 100.0 % | 100.0 % |

**gate / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 85.5 % | 0.0 % |
| 0.50 | 100.0 % | 85.5 % | 0.0 % |
| 0.55 | 96.7 % | 86.5 % | 59.3 % |
| 0.60 | 93.5 % | 87.7 % | 68.9 % |
| 0.65 | 90.1 % | 88.2 % | 74.8 % |
| 0.70 | 86.7 % | 88.8 % | 80.0 % |
| 0.75 | 83.2 % | 89.5 % | 82.2 % |
| 0.80 | 78.5 % | 90.3 % | 87.4 % |
| 0.85 | 72.0 % | 91.0 % | 90.4 % |
| 0.90 | 63.3 % | 93.1 % | 95.6 % |
| 0.95 | 45.7 % | 95.5 % | 100.0 % |
| 0.99 | 7.2 % | 98.2 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 89.7 % | 0.0 % |
| 0.50 | 100.0 % | 89.7 % | 0.0 % |
| 0.55 | 96.6 % | 90.8 % | 42.2 % |
| 0.60 | 93.9 % | 91.4 % | 59.3 % |
| 0.65 | 90.6 % | 92.5 % | 71.9 % |
| 0.70 | 86.2 % | 93.2 % | 80.0 % |
| 0.75 | 82.8 % | 93.6 % | 90.4 % |
| 0.80 | 79.0 % | 94.5 % | 94.1 % |
| 0.85 | 72.8 % | 95.6 % | 95.6 % |
| 0.90 | 65.1 % | 96.5 % | 97.8 % |
| 0.95 | 51.8 % | 97.4 % | 99.3 % |
| 0.99 | 13.3 % | 100.0 % | 100.0 % |

**change-type / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.0 % | 0.0 % |
| 0.50 | 97.0 % | 97.9 % | 100.0 % |
| 0.55 | 97.0 % | 97.9 % | 100.0 % |
| 0.60 | 96.0 % | 98.9 % | 100.0 % |
| 0.65 | 96.0 % | 98.9 % | 100.0 % |
| 0.70 | 96.0 % | 98.9 % | 100.0 % |
| 0.75 | 96.0 % | 98.9 % | 100.0 % |
| 0.80 | 96.0 % | 98.9 % | 100.0 % |
| 0.85 | 96.0 % | 98.9 % | 100.0 % |
| 0.90 | 96.0 % | 98.9 % | 100.0 % |
| 0.95 | 92.9 % | 100.0 % | 100.0 % |
| 0.99 | 87.9 % | 100.0 % | 100.0 % |

**change-type / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.0 % | 0.0 % |
| 0.50 | 99.0 % | 95.9 % | 100.0 % |
| 0.55 | 99.0 % | 95.9 % | 100.0 % |
| 0.60 | 98.0 % | 95.9 % | 100.0 % |
| 0.65 | 98.0 % | 95.9 % | 100.0 % |
| 0.70 | 98.0 % | 95.9 % | 100.0 % |
| 0.75 | 98.0 % | 95.9 % | 100.0 % |
| 0.80 | 98.0 % | 95.9 % | 100.0 % |
| 0.85 | 98.0 % | 95.9 % | 100.0 % |
| 0.90 | 98.0 % | 95.9 % | 100.0 % |
| 0.95 | 92.9 % | 95.7 % | 100.0 % |
| 0.99 | 80.8 % | 96.2 % | 100.0 % |

**change-type / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.0 % | 0.0 % |
| 0.50 | 97.0 % | 97.9 % | 100.0 % |
| 0.55 | 97.0 % | 97.9 % | 100.0 % |
| 0.60 | 96.0 % | 98.9 % | 100.0 % |
| 0.65 | 96.0 % | 98.9 % | 100.0 % |
| 0.70 | 94.9 % | 98.9 % | 100.0 % |
| 0.75 | 93.9 % | 98.9 % | 100.0 % |
| 0.80 | 93.9 % | 98.9 % | 100.0 % |
| 0.85 | 93.9 % | 98.9 % | 100.0 % |
| 0.90 | 92.9 % | 98.9 % | 100.0 % |
| 0.95 | 92.9 % | 98.9 % | 100.0 % |
| 0.99 | 89.9 % | 100.0 % | 100.0 % |

**risk-level / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 100.0 % | 0.0 % |
| 0.50 | 100.0 % | 100.0 % | 100.0 % |
| 0.55 | 100.0 % | 100.0 % | 100.0 % |
| 0.60 | 92.3 % | 100.0 % | 100.0 % |
| 0.65 | 92.3 % | 100.0 % | 100.0 % |
| 0.70 | 92.3 % | 100.0 % | 100.0 % |
| 0.75 | 84.6 % | 100.0 % | 100.0 % |
| 0.80 | 61.5 % | 100.0 % | 100.0 % |
| 0.85 | 61.5 % | 100.0 % | 100.0 % |
| 0.90 | 61.5 % | 100.0 % | 100.0 % |
| 0.95 | 38.5 % | 100.0 % | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**risk-level / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 100.0 % |
| 0.55 | 100.0 % | 92.3 % | 100.0 % |
| 0.60 | 100.0 % | 92.3 % | 100.0 % |
| 0.65 | 100.0 % | 92.3 % | 100.0 % |
| 0.70 | 100.0 % | 92.3 % | 100.0 % |
| 0.75 | 92.3 % | 100.0 % | 100.0 % |
| 0.80 | 92.3 % | 100.0 % | 100.0 % |
| 0.85 | 84.6 % | 100.0 % | 100.0 % |
| 0.90 | 69.2 % | 100.0 % | 100.0 % |
| 0.95 | 38.5 % | 100.0 % | 100.0 % |
| 0.99 | 7.7 % | 100.0 % | 100.0 % |

**risk-level / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 100.0 % | 0.0 % |
| 0.50 | 92.3 % | 100.0 % | 50.0 % |
| 0.55 | 92.3 % | 100.0 % | 100.0 % |
| 0.60 | 92.3 % | 100.0 % | 100.0 % |
| 0.65 | 92.3 % | 100.0 % | 100.0 % |
| 0.70 | 76.9 % | 100.0 % | 100.0 % |
| 0.75 | 61.5 % | 100.0 % | 100.0 % |
| 0.80 | 61.5 % | 100.0 % | 100.0 % |
| 0.85 | 61.5 % | 100.0 % | 100.0 % |
| 0.90 | 61.5 % | 100.0 % | 100.0 % |
| 0.95 | 46.2 % | 100.0 % | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2.1** (ECE 0.029)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 78 | 0.554 | 0.513 |
| 0.6-0.7 | 76 | 0.653 | 0.737 |
| 0.7-0.8 | 89 | 0.754 | 0.719 |
| 0.8-0.9 | 160 | 0.859 | 0.806 |
| 0.9-1.0 | 1157 | 0.975 | 0.954 |

**gate / nano v1.2.1** (ECE 0.037)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 101 | 0.551 | 0.545 |
| 0.6-0.7 | 106 | 0.652 | 0.726 |
| 0.7-0.8 | 128 | 0.753 | 0.750 |
| 0.8-0.9 | 237 | 0.856 | 0.785 |
| 0.9-1.0 | 988 | 0.963 | 0.931 |

**gate / mini v1.1** (ECE 0.017)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 95 | 0.548 | 0.642 |
| 0.6-0.7 | 121 | 0.655 | 0.711 |
| 0.7-0.8 | 112 | 0.752 | 0.795 |
| 0.8-0.9 | 216 | 0.856 | 0.852 |
| 0.9-1.0 | 1016 | 0.969 | 0.965 |

**change-type / mini v1.2.1** (ECE 0.022)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 3 | 0.365 | 0.667 |
| 0.5-0.6 | 1 | 0.590 | 0.000 |
| 0.9-1.0 | 95 | 0.996 | 0.989 |

**change-type / nano v1.2.1** (ECE 0.043)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.430 | 1.000 |
| 0.5-0.6 | 1 | 0.599 | 1.000 |
| 0.9-1.0 | 97 | 0.993 | 0.959 |

**change-type / mini v1.1** (ECE 0.031)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.2-0.3 | 1 | 0.217 | 1.000 |
| 0.4-0.5 | 2 | 0.457 | 0.500 |
| 0.5-0.6 | 1 | 0.582 | 0.000 |
| 0.6-0.7 | 1 | 0.663 | 1.000 |
| 0.7-0.8 | 1 | 0.718 | 1.000 |
| 0.8-0.9 | 1 | 0.862 | 1.000 |
| 0.9-1.0 | 92 | 0.998 | 0.989 |

**risk-level / mini v1.2.1** (ECE 0.138)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.571 | 1.000 |
| 0.7-0.8 | 4 | 0.745 | 1.000 |
| 0.9-1.0 | 8 | 0.957 | 1.000 |

**risk-level / nano v1.2.1** (ECE 0.117)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 1 | 0.718 | 0.000 |
| 0.8-0.9 | 3 | 0.866 | 1.000 |
| 0.9-1.0 | 9 | 0.956 | 1.000 |

**risk-level / mini v1.1** (ECE 0.163)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.442 | 1.000 |
| 0.6-0.7 | 2 | 0.672 | 1.000 |
| 0.7-0.8 | 2 | 0.724 | 1.000 |
| 0.9-1.0 | 8 | 0.956 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 91.8 % | 91.7 % | 98.4 % | 35 ms | 38 ms |
| 129-256 | 510 | 89.0 % | 89.5 % | 98.7 % | 36 ms | 39 ms |
| 257-512 | 789 | 91.0 % | 91.3 % | 99.3 % | 43 ms | 56 ms |
| 513-1024 | 288 | 86.2 % | 87.1 % | 98.1 % | 57 ms | 62 ms |
| 1025-2048 | 37 | 77.1 % | 76.5 % | 97.1 % | 61 ms | 64 ms |

**gate / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 86.9 % | 86.4 % | 96.7 % | 32 ms | 34 ms |
| 129-256 | 510 | 86.4 % | 86.9 % | 98.7 % | 33 ms | 36 ms |
| 257-512 | 789 | 85.9 % | 87.2 % | 97.3 % | 34 ms | 41 ms |
| 513-1024 | 288 | 83.9 % | 84.7 % | 95.0 % | 44 ms | 49 ms |
| 1025-2048 | 37 | 74.3 % | 73.5 % | 97.1 % | 45 ms | 50 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 91.8 % | 93.1 % | 95.1 % | 34 ms | 38 ms |
| 129-256 | 510 | 89.6 % | 90.8 % | 95.1 % | 35 ms | 38 ms |
| 257-512 | 789 | 91.4 % | 92.4 % | 97.3 % | 43 ms | 55 ms |
| 513-1024 | 288 | 87.0 % | 87.4 % | 94.6 % | 56 ms | 61 ms |
| 1025-2048 | 37 | 74.3 % | 76.5 % | 97.1 % | 58 ms | 62 ms |

**change-type / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 94.7 % | 94.7 % | 100.0 % | 37 ms | 38 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 48 ms | 63 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 65 ms | 68 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 67 ms | 67 ms |

**change-type / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 100.0 % | 100.0 % | 100.0 % | 40 ms | 42 ms |
| 257-512 | 50 | 95.2 % | 95.2 % | 100.0 % | 41 ms | 50 ms |
| 513-1024 | 39 | 93.3 % | 93.3 % | 100.0 % | 52 ms | 54 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 56 ms | 58 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 94.7 % | 94.7 % | 100.0 % | 40 ms | 41 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 50 ms | 64 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 66 ms | 68 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 68 ms | 68 ms |

**risk-level / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 66.7 % | 36 ms | 36 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 37 ms | 37 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 100.0 % | 48 ms | 55 ms |

**risk-level / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 32 ms | 33 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 32 ms | 33 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 36 ms | 43 ms |

**risk-level / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 66.7 % | 38 ms | 39 ms |
| 129-256 | 3 | 100.0 % | n/a | 0.0 % | 39 ms | 39 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 77.8 % | 48 ms | 56 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
