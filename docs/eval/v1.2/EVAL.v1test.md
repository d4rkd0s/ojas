# Ojas evaluation

Generated 2026-11-30 01:01 UTC by `scripts/eval/run_eval.py --gold data/v1/test.jsonl --no-haiku --run 'label=mini v1.2,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v1test.json --out-md data/eval/EVAL.v1test.md --preds-dir data/eval/preds-v1test` (commit ?).

- Gold set: `data/v1/test.jsonl`, 1826 items, sha256 `b3a6b377efa95891...`
- Items per task: gate 1695 (135 ambiguous), change-type 116 (17 ambiguous), risk-level 15 (2 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2 | 90-95 % | 88.9 % of 1538 answered (coverage 98.6 % of 1560 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2 | 90-95 % | 87.5 % of 1420 answered (coverage 91.0 % of 1560 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2 | no number set; read with accuracy | 3.8 % overall; 31.1 % of designed-ambiguous items; precision 65.6 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2 | no number set; read with accuracy | 13.9 % overall; 70.4 % of designed-ambiguous items; precision 40.4 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.040, Brier 0.185 | ECE within 0.05; ~0.9-confidence answers right 87 % (within 5 points) |
| Calibration (gate), nano v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.042, Brier 0.231 | ECE within 0.05; ~0.9-confidence answers right 86 % (off by more than 5 points) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 36 ms, p95 54 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 30 ms, p95 40 ms | meets (<1 s) |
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
| mini v1.2 | trained | 0.52 | 88.4 % | 88.9 % | 98.6 % | 3.8 % | 31.1 % | 65.6 % | 0.040 | 0.185 | 0.037 | 36 ms | 52 ms |
| nano v1.2 | trained | 0.63 | 85.2 % | 87.5 % | 91.0 % | 13.9 % | 70.4 % | 40.4 % | 0.042 | 0.231 | 0.065 | 30 ms | 39 ms |
| mini v1.1 | base | 0.56 | 89.8 % | 90.8 % | 96.1 % | 7.2 % | 45.2 % | 50.0 % | 0.018 | 0.164 | 0.030 | 35 ms | 51 ms |

### change-type (99 clear + 17 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.046 | 0.066 | 0.002 | 52 ms | 65 ms |
| nano v1.2 | trained | 0.11 | 97.0 % | 97.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.024 | 0.060 | 0.026 | 33 ms | 44 ms |
| mini v1.1 | base | 0.11 | 97.0 % | 97.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.031 | 0.048 | 0.002 | 52 ms | 64 ms |

### risk-level (13 clear + 2 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2 | trained | 0.70 | 100.0 % | 100.0 % | 69.2 % | 40.0 % | 100.0 % | 33.3 % | 0.192 | 0.101 | 0.000 | 37 ms | 45 ms |
| nano v1.2 | trained | 0.56 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.123 | 0.006 | 31 ms | 35 ms |
| mini v1.1 | base | 0.73 | 100.0 % | 100.0 % | 69.2 % | 40.0 % | 100.0 % | 33.3 % | 0.163 | 0.084 | 0.000 | 37 ms | 45 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2 | MLX CUDA GPU (NVIDIA L4) | 1826 | 36 ms | 54 ms | 39 ms | 75 ms | 2.2 s |
| nano v1.2 | MLX CUDA GPU (NVIDIA L4) | 1826 | 30 ms | 40 ms | 31 ms | 45 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA L4) | 1826 | 36 ms | 52 ms | 38 ms | 65 ms | 0.7 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 88.4 % | 0.0 % |
| 0.50 | 100.0 % | 88.4 % | 0.0 % |
| 0.55 | 97.1 % | 89.2 % | 51.1 % |
| 0.60 | 93.8 % | 89.9 % | 69.6 % |
| 0.65 | 90.9 % | 90.6 % | 74.8 % |
| 0.70 | 87.1 % | 91.2 % | 80.0 % |
| 0.75 | 84.3 % | 92.0 % | 90.4 % |
| 0.80 | 80.6 % | 92.4 % | 94.8 % |
| 0.85 | 74.9 % | 94.5 % | 96.3 % |
| 0.90 | 68.7 % | 95.4 % | 97.0 % |
| 0.95 | 58.6 % | 96.6 % | 100.0 % |
| 0.99 | 24.8 % | 99.2 % | 100.0 % |

**gate / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 85.2 % | 0.0 % |
| 0.50 | 100.0 % | 85.2 % | 0.0 % |
| 0.55 | 97.1 % | 85.8 % | 37.8 % |
| 0.60 | 93.5 % | 87.2 % | 61.5 % |
| 0.65 | 89.4 % | 87.9 % | 77.0 % |
| 0.70 | 85.7 % | 88.4 % | 79.3 % |
| 0.75 | 81.0 % | 89.6 % | 81.5 % |
| 0.80 | 76.2 % | 90.6 % | 88.1 % |
| 0.85 | 70.4 % | 91.2 % | 92.6 % |
| 0.90 | 61.7 % | 92.9 % | 95.6 % |
| 0.95 | 46.2 % | 94.0 % | 97.0 % |
| 0.99 | 15.2 % | 97.0 % | 100.0 % |

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 89.8 % | 0.0 % |
| 0.50 | 100.0 % | 89.8 % | 0.0 % |
| 0.55 | 96.6 % | 90.8 % | 42.2 % |
| 0.60 | 93.8 % | 91.4 % | 59.3 % |
| 0.65 | 90.6 % | 92.5 % | 71.9 % |
| 0.70 | 86.2 % | 93.2 % | 80.0 % |
| 0.75 | 82.7 % | 93.6 % | 90.4 % |
| 0.80 | 78.9 % | 94.5 % | 94.1 % |
| 0.85 | 72.8 % | 95.6 % | 95.6 % |
| 0.90 | 65.1 % | 96.5 % | 97.8 % |
| 0.95 | 51.8 % | 97.4 % | 99.3 % |
| 0.99 | 13.3 % | 100.0 % | 100.0 % |

**change-type / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.0 % | 0.0 % |
| 0.50 | 96.0 % | 96.8 % | 100.0 % |
| 0.55 | 96.0 % | 96.8 % | 100.0 % |
| 0.60 | 94.9 % | 97.9 % | 100.0 % |
| 0.65 | 94.9 % | 97.9 % | 100.0 % |
| 0.70 | 94.9 % | 97.9 % | 100.0 % |
| 0.75 | 94.9 % | 97.9 % | 100.0 % |
| 0.80 | 94.9 % | 97.9 % | 100.0 % |
| 0.85 | 93.9 % | 98.9 % | 100.0 % |
| 0.90 | 91.9 % | 100.0 % | 100.0 % |
| 0.95 | 90.9 % | 100.0 % | 100.0 % |
| 0.99 | 87.9 % | 100.0 % | 100.0 % |

**change-type / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 97.0 % | 0.0 % |
| 0.50 | 100.0 % | 97.0 % | 100.0 % |
| 0.55 | 100.0 % | 97.0 % | 100.0 % |
| 0.60 | 100.0 % | 97.0 % | 100.0 % |
| 0.65 | 99.0 % | 96.9 % | 100.0 % |
| 0.70 | 99.0 % | 96.9 % | 100.0 % |
| 0.75 | 98.0 % | 96.9 % | 100.0 % |
| 0.80 | 98.0 % | 96.9 % | 100.0 % |
| 0.85 | 96.0 % | 96.8 % | 100.0 % |
| 0.90 | 91.9 % | 97.8 % | 100.0 % |
| 0.95 | 90.9 % | 97.8 % | 100.0 % |
| 0.99 | 81.8 % | 97.5 % | 100.0 % |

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

**risk-level / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 100.0 % | 0.0 % |
| 0.50 | 92.3 % | 100.0 % | 100.0 % |
| 0.55 | 92.3 % | 100.0 % | 100.0 % |
| 0.60 | 92.3 % | 100.0 % | 100.0 % |
| 0.65 | 76.9 % | 100.0 % | 100.0 % |
| 0.70 | 69.2 % | 100.0 % | 100.0 % |
| 0.75 | 61.5 % | 100.0 % | 100.0 % |
| 0.80 | 61.5 % | 100.0 % | 100.0 % |
| 0.85 | 61.5 % | 100.0 % | 100.0 % |
| 0.90 | 53.8 % | 100.0 % | 100.0 % |
| 0.95 | 23.1 % | 100.0 % | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**risk-level / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 0.0 % |
| 0.65 | 100.0 % | 92.3 % | 100.0 % |
| 0.70 | 100.0 % | 92.3 % | 100.0 % |
| 0.75 | 100.0 % | 92.3 % | 100.0 % |
| 0.80 | 100.0 % | 92.3 % | 100.0 % |
| 0.85 | 100.0 % | 92.3 % | 100.0 % |
| 0.90 | 92.3 % | 100.0 % | 100.0 % |
| 0.95 | 84.6 % | 100.0 % | 100.0 % |
| 0.99 | 69.2 % | 100.0 % | 100.0 % |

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

**gate / mini v1.2** (ECE 0.040)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 97 | 0.548 | 0.660 |
| 0.6-0.7 | 104 | 0.655 | 0.721 |
| 0.7-0.8 | 102 | 0.753 | 0.775 |
| 0.8-0.9 | 186 | 0.854 | 0.747 |
| 0.9-1.0 | 1071 | 0.976 | 0.954 |

**gate / nano v1.2** (ECE 0.042)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 101 | 0.549 | 0.564 |
| 0.6-0.7 | 122 | 0.648 | 0.738 |
| 0.7-0.8 | 149 | 0.751 | 0.711 |
| 0.8-0.9 | 226 | 0.857 | 0.805 |
| 0.9-1.0 | 962 | 0.967 | 0.929 |

**gate / mini v1.1** (ECE 0.018)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 96 | 0.548 | 0.656 |
| 0.6-0.7 | 120 | 0.655 | 0.708 |
| 0.7-0.8 | 113 | 0.752 | 0.796 |
| 0.8-0.9 | 215 | 0.856 | 0.851 |
| 0.9-1.0 | 1016 | 0.969 | 0.965 |

**change-type / mini v1.2** (ECE 0.046)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.1-0.2 | 2 | 0.137 | 0.500 |
| 0.2-0.3 | 1 | 0.218 | 1.000 |
| 0.3-0.4 | 1 | 0.379 | 1.000 |
| 0.5-0.6 | 1 | 0.599 | 0.000 |
| 0.8-0.9 | 3 | 0.872 | 0.333 |
| 0.9-1.0 | 91 | 0.998 | 1.000 |

**change-type / nano v1.2** (ECE 0.024)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 1 | 0.615 | 1.000 |
| 0.7-0.8 | 1 | 0.731 | 1.000 |
| 0.8-0.9 | 6 | 0.851 | 0.833 |
| 0.9-1.0 | 91 | 0.996 | 0.978 |

**change-type / mini v1.1** (ECE 0.031)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.2-0.3 | 1 | 0.217 | 1.000 |
| 0.4-0.5 | 2 | 0.456 | 0.500 |
| 0.5-0.6 | 1 | 0.584 | 0.000 |
| 0.6-0.7 | 1 | 0.666 | 1.000 |
| 0.7-0.8 | 1 | 0.721 | 1.000 |
| 0.8-0.9 | 1 | 0.862 | 1.000 |
| 0.9-1.0 | 92 | 0.998 | 0.989 |

**risk-level / mini v1.2** (ECE 0.192)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.416 | 1.000 |
| 0.6-0.7 | 3 | 0.640 | 1.000 |
| 0.7-0.8 | 1 | 0.722 | 1.000 |
| 0.8-0.9 | 1 | 0.872 | 1.000 |
| 0.9-1.0 | 7 | 0.939 | 1.000 |

**risk-level / nano v1.2** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.8-0.9 | 1 | 0.870 | 0.000 |
| 0.9-1.0 | 12 | 0.989 | 1.000 |

**risk-level / mini v1.1** (ECE 0.163)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.442 | 1.000 |
| 0.6-0.7 | 2 | 0.672 | 1.000 |
| 0.7-0.8 | 2 | 0.725 | 1.000 |
| 0.9-1.0 | 8 | 0.956 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 88.5 % | 88.3 % | 98.4 % | 30 ms | 34 ms |
| 129-256 | 510 | 89.6 % | 89.9 % | 98.7 % | 32 ms | 35 ms |
| 257-512 | 789 | 89.6 % | 90.2 % | 98.8 % | 37 ms | 49 ms |
| 513-1024 | 288 | 85.4 % | 86.0 % | 98.5 % | 50 ms | 54 ms |
| 1025-2048 | 37 | 68.6 % | 69.7 % | 94.3 % | 53 ms | 58 ms |

**gate / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 86.9 % | 88.3 % | 98.4 % | 28 ms | 30 ms |
| 129-256 | 510 | 86.6 % | 88.7 % | 92.4 % | 29 ms | 31 ms |
| 257-512 | 789 | 86.7 % | 88.8 % | 90.6 % | 29 ms | 36 ms |
| 513-1024 | 288 | 80.5 % | 82.4 % | 89.3 % | 37 ms | 41 ms |
| 1025-2048 | 37 | 65.7 % | 75.9 % | 82.9 % | 38 ms | 43 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 91.8 % | 93.1 % | 95.1 % | 29 ms | 31 ms |
| 129-256 | 510 | 89.6 % | 90.8 % | 95.1 % | 31 ms | 33 ms |
| 257-512 | 789 | 91.5 % | 92.4 % | 97.3 % | 36 ms | 47 ms |
| 513-1024 | 288 | 87.0 % | 87.4 % | 94.6 % | 49 ms | 52 ms |
| 1025-2048 | 37 | 74.3 % | 76.5 % | 97.1 % | 50 ms | 55 ms |

**change-type / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 100.0 % | 100.0 % | 100.0 % | 40 ms | 42 ms |
| 257-512 | 50 | 92.9 % | 92.9 % | 100.0 % | 46 ms | 61 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 63 ms | 65 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 64 ms | 66 ms |

**change-type / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 100.0 % | 100.0 % | 100.0 % | 30 ms | 32 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 32 ms | 41 ms |
| 513-1024 | 39 | 93.3 % | 93.3 % | 100.0 % | 42 ms | 44 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 44 ms | 45 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 94.7 % | 94.7 % | 100.0 % | 39 ms | 41 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 46 ms | 60 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 62 ms | 64 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 63 ms | 65 ms |

**risk-level / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 66.7 % | 30 ms | 30 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 31 ms | 33 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 66.7 % | 39 ms | 48 ms |

**risk-level / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 29 ms | 32 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 30 ms | 30 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 32 ms | 37 ms |

**risk-level / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 66.7 % | 30 ms | 31 ms |
| 129-256 | 3 | 100.0 % | n/a | 0.0 % | 31 ms | 33 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 77.8 % | 40 ms | 47 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
