# Ojas evaluation

Generated 2026-11-26 22:20 UTC by `scripts/eval/run_eval.py --gold data/v1/test.jsonl --no-haiku --run 'label=mini v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1,model=/home/ubuntu/ws-c/models/ojas-gate-mini,backend=mlx,role=base,size=mini' --run 'label=nano v1,model=/home/ubuntu/ws-c/models/ojas-gate-nano,backend=mlx,role=base,size=nano' --out-json data/eval/v1test.json --out-md data/eval/EVAL.v1test.md --preds-dir data/eval/preds-v1test` (commit ?).

- Gold set: `data/v1/test.jsonl`, 1826 items, sha256 `b3a6b377efa95891...`
- Items per task: gate 1695 (135 ambiguous), change-type 116 (17 ambiguous), risk-level 15 (2 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.1 | 90-95 % | 90.8 % of 1499 answered (coverage 96.1 % of 1560 clear) | in band |
| Accuracy on answered gate questions, nano v1.1 | 90-95 % | 90.8 % of 1177 answered (coverage 75.4 % of 1560 clear) | in band |
| Abstain rate (gate), mini v1.1 | no number set; read with accuracy | 7.2 % overall; 45.2 % of designed-ambiguous items; precision 50.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.1 | no number set; read with accuracy | 29.5 % overall; 86.7 % of designed-ambiguous items; precision 23.4 % | reported (no target to judge against) |
| Calibration (gate), mini v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.017, Brier 0.164 | ECE within 0.05; ~0.9-confidence answers right 91 % (within 5 points) |
| Calibration (gate), nano v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.025, Brier 0.227 | ECE within 0.05; ~0.9-confidence answers right 89 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 42 ms, p95 63 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 33 ms, p95 47 ms | meets (<1 s) |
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
| mini v1.1 | trained | 0.56 | 89.7 % | 90.8 % | 96.1 % | 7.2 % | 45.2 % | 50.0 % | 0.017 | 0.164 | 0.030 | 42 ms | 62 ms |
| nano v1.1 | trained | 0.74 | 84.6 % | 90.8 % | 75.4 % | 29.5 % | 86.7 % | 23.4 % | 0.025 | 0.227 | 0.058 | 33 ms | 46 ms |
| mini v1 | base | 0.67 | 88.3 % | 91.6 % | 91.1 % | 12.9 % | 58.5 % | 36.2 % | 0.019 | 0.172 | 0.034 | 41 ms | 59 ms |
| nano v1 | base | 0.77 | 84.2 % | 91.0 % | 76.9 % | 28.1 % | 85.2 % | 24.2 % | 0.015 | 0.227 | 0.058 | 34 ms | 46 ms |

### change-type (99 clear + 17 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.1 | trained | 0.11 | 97.0 % | 97.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.031 | 0.048 | 0.002 | 52 ms | 68 ms |
| nano v1.1 | trained | 0.11 | 94.9 % | 94.9 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.051 | 0.093 | 0.029 | 41 ms | 55 ms |
| mini v1 | base | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.038 | 0.064 | 0.004 | 53 ms | 70 ms |
| nano v1 | base | 0.11 | 96.0 % | 96.0 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.022 | 0.056 | 0.005 | 41 ms | 55 ms |

### risk-level (13 clear + 2 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.1 | trained | 0.73 | 100.0 % | 100.0 % | 69.2 % | 40.0 % | 100.0 % | 33.3 % | 0.163 | 0.084 | 0.000 | 44 ms | 54 ms |
| nano v1.1 | trained | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.091 | 0.125 | 0.012 | 36 ms | 42 ms |
| mini v1 | base | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 43 ms | 53 ms |
| nano v1 | base | 0.33 | 92.3 % | 92.3 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.077 | 0.154 | 0.006 | 36 ms | 41 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 42 ms | 63 ms | 45 ms | 90 ms | 2.9 s |
| nano v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 33 ms | 47 ms | 36 ms | 56 ms | 0.3 s |
| mini v1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 41 ms | 61 ms | 44 ms | 73 ms | 0.9 s |
| nano v1 | MLX CUDA GPU (NVIDIA A10G) | 1826 | 34 ms | 47 ms | 36 ms | 57 ms | 0.3 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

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

**gate / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 84.6 % | 0.0 % |
| 0.50 | 100.0 % | 84.6 % | 0.0 % |
| 0.55 | 94.5 % | 86.6 % | 48.9 % |
| 0.60 | 89.9 % | 87.6 % | 68.9 % |
| 0.65 | 84.7 % | 89.0 % | 80.7 % |
| 0.70 | 79.7 % | 90.2 % | 84.4 % |
| 0.75 | 74.0 % | 91.0 % | 88.1 % |
| 0.80 | 68.2 % | 91.7 % | 90.4 % |
| 0.85 | 61.9 % | 93.6 % | 93.3 % |
| 0.90 | 52.4 % | 94.7 % | 98.5 % |
| 0.95 | 35.4 % | 97.1 % | 99.3 % |
| 0.99 | 4.7 % | 98.6 % | 100.0 % |

**gate / mini v1**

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

**gate / nano v1**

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

**change-type / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 94.9 % | 0.0 % |
| 0.50 | 99.0 % | 94.9 % | 100.0 % |
| 0.55 | 99.0 % | 94.9 % | 100.0 % |
| 0.60 | 99.0 % | 94.9 % | 100.0 % |
| 0.65 | 99.0 % | 94.9 % | 100.0 % |
| 0.70 | 98.0 % | 94.8 % | 100.0 % |
| 0.75 | 98.0 % | 94.8 % | 100.0 % |
| 0.80 | 98.0 % | 94.8 % | 100.0 % |
| 0.85 | 96.0 % | 96.8 % | 100.0 % |
| 0.90 | 96.0 % | 96.8 % | 100.0 % |
| 0.95 | 93.9 % | 96.8 % | 100.0 % |
| 0.99 | 83.8 % | 98.8 % | 100.0 % |

**change-type / mini v1**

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

**change-type / nano v1**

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

**risk-level / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 92.3 % | 0.0 % |
| 0.50 | 100.0 % | 92.3 % | 0.0 % |
| 0.55 | 100.0 % | 92.3 % | 0.0 % |
| 0.60 | 100.0 % | 92.3 % | 50.0 % |
| 0.65 | 100.0 % | 92.3 % | 100.0 % |
| 0.70 | 100.0 % | 92.3 % | 100.0 % |
| 0.75 | 100.0 % | 92.3 % | 100.0 % |
| 0.80 | 92.3 % | 91.7 % | 100.0 % |
| 0.85 | 84.6 % | 100.0 % | 100.0 % |
| 0.90 | 76.9 % | 100.0 % | 100.0 % |
| 0.95 | 69.2 % | 100.0 % | 100.0 % |
| 0.99 | 7.7 % | 100.0 % | 100.0 % |

**risk-level / mini v1**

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

**risk-level / nano v1**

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

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.1** (ECE 0.017)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 95 | 0.548 | 0.642 |
| 0.6-0.7 | 121 | 0.655 | 0.711 |
| 0.7-0.8 | 112 | 0.752 | 0.795 |
| 0.8-0.9 | 216 | 0.856 | 0.852 |
| 0.9-1.0 | 1016 | 0.969 | 0.965 |

**gate / nano v1.1** (ECE 0.025)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 158 | 0.549 | 0.576 |
| 0.6-0.7 | 159 | 0.650 | 0.673 |
| 0.7-0.8 | 179 | 0.751 | 0.810 |
| 0.8-0.9 | 247 | 0.858 | 0.818 |
| 0.9-1.0 | 817 | 0.960 | 0.947 |

**gate / mini v1** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 70 | 0.555 | 0.500 |
| 0.6-0.7 | 108 | 0.652 | 0.611 |
| 0.7-0.8 | 135 | 0.756 | 0.807 |
| 0.8-0.9 | 232 | 0.857 | 0.832 |
| 0.9-1.0 | 1015 | 0.970 | 0.961 |

**gate / nano v1** (ECE 0.015)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 115 | 0.556 | 0.557 |
| 0.6-0.7 | 133 | 0.650 | 0.594 |
| 0.7-0.8 | 189 | 0.755 | 0.751 |
| 0.8-0.9 | 312 | 0.857 | 0.817 |
| 0.9-1.0 | 811 | 0.958 | 0.954 |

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

**change-type / nano v1.1** (ECE 0.051)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.435 | 1.000 |
| 0.6-0.7 | 1 | 0.678 | 1.000 |
| 0.8-0.9 | 2 | 0.824 | 0.000 |
| 0.9-1.0 | 95 | 0.995 | 0.968 |

**change-type / mini v1** (ECE 0.038)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 2 | 0.758 | 0.000 |
| 0.8-0.9 | 2 | 0.837 | 1.000 |
| 0.9-1.0 | 95 | 0.999 | 0.979 |

**change-type / nano v1** (ECE 0.022)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 2 | 0.562 | 0.500 |
| 0.6-0.7 | 4 | 0.654 | 0.500 |
| 0.7-0.8 | 2 | 0.780 | 1.000 |
| 0.8-0.9 | 3 | 0.834 | 1.000 |
| 0.9-1.0 | 88 | 0.994 | 0.989 |

**risk-level / mini v1.1** (ECE 0.163)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 1 | 0.442 | 1.000 |
| 0.6-0.7 | 2 | 0.672 | 1.000 |
| 0.7-0.8 | 2 | 0.724 | 1.000 |
| 0.9-1.0 | 8 | 0.956 | 1.000 |

**risk-level / nano v1.1** (ECE 0.091)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.7-0.8 | 1 | 0.781 | 1.000 |
| 0.8-0.9 | 2 | 0.857 | 0.500 |
| 0.9-1.0 | 10 | 0.975 | 1.000 |

**risk-level / mini v1** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

**risk-level / nano v1** (ECE 0.077)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.9-1.0 | 13 | 1.000 | 0.923 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 91.8 % | 93.1 % | 95.1 % | 36 ms | 40 ms |
| 129-256 | 510 | 89.6 % | 90.8 % | 95.1 % | 37 ms | 40 ms |
| 257-512 | 789 | 91.4 % | 92.4 % | 97.3 % | 44 ms | 58 ms |
| 513-1024 | 288 | 87.0 % | 87.4 % | 94.6 % | 59 ms | 63 ms |
| 1025-2048 | 37 | 74.3 % | 76.5 % | 97.1 % | 63 ms | 67 ms |

**gate / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 85.2 % | 95.6 % | 73.8 % | 32 ms | 34 ms |
| 129-256 | 510 | 85.4 % | 89.0 % | 79.0 % | 32 ms | 35 ms |
| 257-512 | 789 | 85.8 % | 92.8 % | 75.4 % | 33 ms | 42 ms |
| 513-1024 | 288 | 82.0 % | 89.1 % | 70.1 % | 44 ms | 48 ms |
| 1025-2048 | 37 | 65.7 % | 80.0 % | 71.4 % | 45 ms | 50 ms |

**gate / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 86.9 % | 89.1 % | 90.2 % | 34 ms | 36 ms |
| 129-256 | 510 | 87.3 % | 91.5 % | 90.4 % | 35 ms | 39 ms |
| 257-512 | 789 | 91.1 % | 93.3 % | 93.2 % | 43 ms | 56 ms |
| 513-1024 | 288 | 84.3 % | 89.0 % | 87.4 % | 57 ms | 62 ms |
| 1025-2048 | 37 | 77.1 % | 80.0 % | 85.7 % | 59 ms | 64 ms |

**gate / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 71 | 77.0 % | 95.7 % | 75.4 % | 32 ms | 35 ms |
| 129-256 | 510 | 87.0 % | 89.7 % | 82.2 % | 32 ms | 36 ms |
| 257-512 | 789 | 85.2 % | 92.4 % | 76.0 % | 34 ms | 42 ms |
| 513-1024 | 288 | 79.3 % | 89.8 % | 71.6 % | 44 ms | 48 ms |
| 1025-2048 | 37 | 74.3 % | 78.3 % | 65.7 % | 47 ms | 51 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 94.7 % | 94.7 % | 100.0 % | 38 ms | 40 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 49 ms | 64 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 66 ms | 69 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 68 ms | 70 ms |

**change-type / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 94.7 % | 94.7 % | 100.0 % | 37 ms | 38 ms |
| 257-512 | 50 | 95.2 % | 95.2 % | 100.0 % | 40 ms | 51 ms |
| 513-1024 | 39 | 93.3 % | 93.3 % | 100.0 % | 52 ms | 54 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 55 ms | 56 ms |

**change-type / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 89.5 % | 89.5 % | 100.0 % | 40 ms | 43 ms |
| 257-512 | 50 | 95.2 % | 95.2 % | 100.0 % | 50 ms | 65 ms |
| 513-1024 | 39 | 100.0 % | 100.0 % | 100.0 % | 67 ms | 69 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 70 ms | 72 ms |

**change-type / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 129-256 | 19 | 89.5 % | 89.5 % | 100.0 % | 37 ms | 38 ms |
| 257-512 | 50 | 97.6 % | 97.6 % | 100.0 % | 40 ms | 51 ms |
| 513-1024 | 39 | 96.7 % | 96.7 % | 100.0 % | 52 ms | 55 ms |
| 1025-2048 | 8 | 100.0 % | 100.0 % | 100.0 % | 55 ms | 56 ms |

**risk-level / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 66.7 % | 37 ms | 39 ms |
| 129-256 | 3 | 100.0 % | n/a | 0.0 % | 37 ms | 37 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 77.8 % | 49 ms | 57 ms |

**risk-level / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 33 ms | 34 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 33 ms | 35 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 36 ms | 45 ms |

**risk-level / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 66.7 % | 66.7 % | 100.0 % | 36 ms | 37 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 35 ms | 35 ms |
| 257-512 | 9 | 100.0 % | 100.0 % | 100.0 % | 46 ms | 55 ms |

**risk-level / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 100.0 % | 100.0 % | 100.0 % | 34 ms | 34 ms |
| 129-256 | 3 | 100.0 % | 100.0 % | 100.0 % | 34 ms | 35 ms |
| 257-512 | 9 | 88.9 % | 88.9 % | 100.0 % | 37 ms | 44 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
