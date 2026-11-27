# Ojas evaluation

Generated 2026-11-26 22:25 UTC by `scripts/eval/run_eval.py --gold /home/ubuntu/ojas-data/v1.1/test.jsonl --no-haiku --run 'label=mini v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1,model=/home/ubuntu/ws-c/models/ojas-gate-mini,backend=mlx,role=base,size=mini' --run 'label=nano v1,model=/home/ubuntu/ws-c/models/ojas-gate-nano,backend=mlx,role=base,size=nano' --out-json data/eval/v11test.json --out-md data/eval/EVAL.v11test.md --preds-dir data/eval/preds-v11test` (commit ?).

- Gold set: `/home/ubuntu/ojas-data/v1.1/test.jsonl`, 1714 items, sha256 `8eccc6f8c5f579cf...`
- Items per task: gate 1408 (0 ambiguous), change-type 306 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.1 | 90-95 % | 95.7 % of 1382 answered (coverage 98.2 % of 1408 clear) | above the band (good; check the set is not too easy) |
| Accuracy on answered gate questions, nano v1.1 | 90-95 % | 96.8 % of 1111 answered (coverage 78.9 % of 1408 clear) | above the band (good; check the set is not too easy) |
| Abstain rate (gate), mini v1.1 | no number set; read with accuracy | 1.8 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.1 | no number set; read with accuracy | 21.1 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.019, Brier 0.082 | ECE within 0.05; ~0.9-confidence answers right 91 % (within 5 points) |
| Calibration (gate), nano v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.032, Brier 0.140 | ECE within 0.05; ~0.9-confidence answers right 92 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 37 ms, p95 46 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 34 ms, p95 38 ms | meets (<1 s) |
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
| mini v1.1 | trained | 0.56 | 95.2 % | 95.7 % | 98.2 % | 1.8 % | n/a | 0.0 % | 0.019 | 0.082 | 0.007 | 35 ms | 46 ms |
| nano v1.1 | trained | 0.74 | 90.3 % | 96.8 % | 78.9 % | 21.1 % | n/a | 0.0 % | 0.032 | 0.140 | 0.017 | 33 ms | 36 ms |
| mini v1 | base | 0.67 | 58.3 % | 60.8 % | 81.7 % | 18.3 % | n/a | 0.0 % | 0.223 | 0.590 | 0.345 | 37 ms | 45 ms |
| nano v1 | base | 0.77 | 55.0 % | 53.8 % | 77.3 % | 22.7 % | n/a | 0.0 % | 0.281 | 0.681 | 0.445 | 33 ms | 36 ms |

### change-type (306 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.1 | trained | 0.11 | 99.7 % | 99.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.004 | 0.004 | 0.000 | 42 ms | 48 ms |
| nano v1.1 | trained | 0.11 | 99.7 % | 99.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.012 | 0.008 | 0.000 | 37 ms | 40 ms |
| mini v1 | base | 0.11 | 44.1 % | 44.1 % | 100.0 % | 0.0 % | n/a | n/a | 0.331 | 0.845 | 0.436 | 41 ms | 47 ms |
| nano v1 | base | 0.11 | 42.8 % | 42.8 % | 100.0 % | 0.0 % | n/a | n/a | 0.169 | 0.746 | 0.402 | 37 ms | 41 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 37 ms | 46 ms | 37 ms | 62 ms | 2.6 s |
| nano v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 34 ms | 38 ms | 34 ms | 42 ms | 0.3 s |
| mini v1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 38 ms | 46 ms | 38 ms | 57 ms | 0.9 s |
| nano v1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 33 ms | 39 ms | 34 ms | 44 ms | 0.3 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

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
| 0.95 | 71.7 % | 99.3 % | n/a |
| 0.99 | 28.8 % | 100.0 % | n/a |

**gate / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 90.3 % | n/a |
| 0.50 | 100.0 % | 90.3 % | n/a |
| 0.55 | 94.1 % | 92.2 % | n/a |
| 0.60 | 89.6 % | 94.4 % | n/a |
| 0.65 | 86.3 % | 95.1 % | n/a |
| 0.70 | 81.9 % | 96.4 % | n/a |
| 0.75 | 77.7 % | 97.1 % | n/a |
| 0.80 | 74.0 % | 97.5 % | n/a |
| 0.85 | 68.8 % | 97.7 % | n/a |
| 0.90 | 61.6 % | 99.0 % | n/a |
| 0.95 | 50.1 % | 99.7 % | n/a |
| 0.99 | 17.0 % | 100.0 % | n/a |

**gate / mini v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 58.3 % | n/a |
| 0.50 | 100.0 % | 58.3 % | n/a |
| 0.55 | 95.2 % | 58.8 % | n/a |
| 0.60 | 90.1 % | 59.3 % | n/a |
| 0.65 | 84.2 % | 60.2 % | n/a |
| 0.70 | 76.3 % | 61.2 % | n/a |
| 0.75 | 68.7 % | 61.0 % | n/a |
| 0.80 | 57.0 % | 61.3 % | n/a |
| 0.85 | 42.8 % | 63.0 % | n/a |
| 0.90 | 30.4 % | 66.6 % | n/a |
| 0.95 | 18.4 % | 71.4 % | n/a |
| 0.99 | 1.7 % | 100.0 % | n/a |

**gate / nano v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 55.0 % | n/a |
| 0.50 | 100.0 % | 55.0 % | n/a |
| 0.55 | 98.3 % | 55.1 % | n/a |
| 0.60 | 96.4 % | 55.0 % | n/a |
| 0.65 | 93.2 % | 54.6 % | n/a |
| 0.70 | 87.2 % | 54.0 % | n/a |
| 0.75 | 79.6 % | 53.8 % | n/a |
| 0.80 | 68.8 % | 53.4 % | n/a |
| 0.85 | 49.0 % | 53.3 % | n/a |
| 0.90 | 29.3 % | 56.7 % | n/a |
| 0.95 | 11.2 % | 56.7 % | n/a |
| 0.99 | 0.0 % | n/a | n/a |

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
| 0.95 | 98.7 % | 100.0 % | n/a |
| 0.99 | 93.8 % | 100.0 % | n/a |

**change-type / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.7 % | n/a |
| 0.50 | 99.0 % | 100.0 % | n/a |
| 0.55 | 99.0 % | 100.0 % | n/a |
| 0.60 | 99.0 % | 100.0 % | n/a |
| 0.65 | 98.7 % | 100.0 % | n/a |
| 0.70 | 98.4 % | 100.0 % | n/a |
| 0.75 | 97.7 % | 100.0 % | n/a |
| 0.80 | 97.1 % | 100.0 % | n/a |
| 0.85 | 96.7 % | 100.0 % | n/a |
| 0.90 | 96.4 % | 100.0 % | n/a |
| 0.95 | 94.8 % | 100.0 % | n/a |
| 0.99 | 87.6 % | 100.0 % | n/a |

**change-type / mini v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 44.1 % | n/a |
| 0.50 | 82.7 % | 50.2 % | n/a |
| 0.55 | 77.5 % | 51.9 % | n/a |
| 0.60 | 72.9 % | 53.8 % | n/a |
| 0.65 | 69.9 % | 55.1 % | n/a |
| 0.70 | 64.7 % | 56.6 % | n/a |
| 0.75 | 59.8 % | 56.8 % | n/a |
| 0.80 | 55.9 % | 58.5 % | n/a |
| 0.85 | 50.0 % | 59.5 % | n/a |
| 0.90 | 42.5 % | 56.9 % | n/a |
| 0.95 | 35.9 % | 58.2 % | n/a |
| 0.99 | 22.9 % | 64.3 % | n/a |

**change-type / nano v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 42.8 % | n/a |
| 0.50 | 53.6 % | 61.6 % | n/a |
| 0.55 | 49.0 % | 66.0 % | n/a |
| 0.60 | 44.4 % | 66.2 % | n/a |
| 0.65 | 42.2 % | 66.7 % | n/a |
| 0.70 | 39.2 % | 65.8 % | n/a |
| 0.75 | 36.3 % | 66.7 % | n/a |
| 0.80 | 31.0 % | 69.5 % | n/a |
| 0.85 | 25.8 % | 70.9 % | n/a |
| 0.90 | 21.2 % | 72.3 % | n/a |
| 0.95 | 18.3 % | 73.2 % | n/a |
| 0.99 | 5.9 % | 55.6 % | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.1** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 45 | 0.557 | 0.689 |
| 0.6-0.7 | 63 | 0.649 | 0.778 |
| 0.7-0.8 | 41 | 0.744 | 0.854 |
| 0.8-0.9 | 90 | 0.866 | 0.856 |
| 0.9-1.0 | 1169 | 0.977 | 0.983 |

**gate / nano v1.1** (ECE 0.032)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 147 | 0.546 | 0.558 |
| 0.6-0.7 | 108 | 0.656 | 0.731 |
| 0.7-0.8 | 111 | 0.749 | 0.856 |
| 0.8-0.9 | 175 | 0.855 | 0.903 |
| 0.9-1.0 | 867 | 0.973 | 0.990 |

**gate / mini v1** (ECE 0.223)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 139 | 0.551 | 0.489 |
| 0.6-0.7 | 194 | 0.656 | 0.490 |
| 0.7-0.8 | 273 | 0.755 | 0.608 |
| 0.8-0.9 | 374 | 0.848 | 0.553 |
| 0.9-1.0 | 428 | 0.954 | 0.666 |

**gate / nano v1** (ECE 0.281)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 50 | 0.550 | 0.560 |
| 0.6-0.7 | 130 | 0.661 | 0.646 |
| 0.7-0.8 | 260 | 0.756 | 0.562 |
| 0.8-0.9 | 555 | 0.849 | 0.510 |
| 0.9-1.0 | 413 | 0.942 | 0.567 |

**change-type / mini v1.1** (ECE 0.004)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 2 | 0.639 | 0.500 |
| 0.7-0.8 | 1 | 0.768 | 1.000 |
| 0.8-0.9 | 1 | 0.897 | 1.000 |
| 0.9-1.0 | 302 | 0.998 | 1.000 |

**change-type / nano v1.1** (ECE 0.012)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 3 | 0.476 | 0.667 |
| 0.6-0.7 | 2 | 0.652 | 1.000 |
| 0.7-0.8 | 4 | 0.746 | 1.000 |
| 0.8-0.9 | 2 | 0.853 | 1.000 |
| 0.9-1.0 | 295 | 0.996 | 1.000 |

**change-type / mini v1** (ECE 0.331)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.2-0.3 | 4 | 0.277 | 0.250 |
| 0.3-0.4 | 20 | 0.344 | 0.150 |
| 0.4-0.5 | 29 | 0.449 | 0.138 |
| 0.5-0.6 | 30 | 0.546 | 0.233 |
| 0.6-0.7 | 25 | 0.656 | 0.320 |
| 0.7-0.8 | 27 | 0.744 | 0.444 |
| 0.8-0.9 | 41 | 0.857 | 0.634 |
| 0.9-1.0 | 130 | 0.978 | 0.569 |

**change-type / nano v1** (ECE 0.169)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.1-0.2 | 3 | 0.170 | 0.000 |
| 0.2-0.3 | 52 | 0.259 | 0.192 |
| 0.3-0.4 | 52 | 0.349 | 0.173 |
| 0.4-0.5 | 35 | 0.449 | 0.314 |
| 0.5-0.6 | 28 | 0.553 | 0.393 |
| 0.6-0.7 | 16 | 0.655 | 0.688 |
| 0.7-0.8 | 25 | 0.760 | 0.520 |
| 0.8-0.9 | 30 | 0.852 | 0.633 |
| 0.9-1.0 | 65 | 0.972 | 0.723 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 95.2 % | 96.1 % | 98.6 % | 30 ms | 34 ms |
| 129-256 | 703 | 93.9 % | 93.9 % | 98.7 % | 33 ms | 39 ms |
| 257-512 | 496 | 97.2 % | 98.1 % | 97.2 % | 41 ms | 47 ms |

**gate / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 90.0 % | 99.3 % | 73.2 % | 32 ms | 35 ms |
| 129-256 | 703 | 88.8 % | 94.7 % | 77.8 % | 33 ms | 36 ms |
| 257-512 | 496 | 92.7 % | 98.8 % | 82.9 % | 34 ms | 37 ms |

**gate / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 57.9 % | 56.9 % | 90.0 % | 35 ms | 38 ms |
| 129-256 | 703 | 57.8 % | 60.7 % | 81.4 % | 35 ms | 39 ms |
| 257-512 | 496 | 59.3 % | 62.9 % | 78.8 % | 42 ms | 47 ms |

**gate / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 56.9 % | 55.2 % | 78.9 % | 32 ms | 35 ms |
| 129-256 | 703 | 54.8 % | 52.5 % | 79.9 % | 32 ms | 35 ms |
| 257-512 | 496 | 54.6 % | 55.1 % | 72.8 % | 33 ms | 37 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 41 ms | 42 ms |
| 129-256 | 221 | 99.5 % | 99.5 % | 100.0 % | 42 ms | 44 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 47 ms | 56 ms |

**change-type / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 38 ms | 39 ms |
| 129-256 | 221 | 99.5 % | 99.5 % | 100.0 % | 36 ms | 40 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 39 ms | 42 ms |

**change-type / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 82.4 % | 82.4 % | 100.0 % | 40 ms | 41 ms |
| 129-256 | 221 | 32.1 % | 32.1 % | 100.0 % | 41 ms | 43 ms |
| 257-512 | 34 | 64.7 % | 64.7 % | 100.0 % | 47 ms | 56 ms |

**change-type / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 66.7 % | 66.7 % | 100.0 % | 37 ms | 39 ms |
| 129-256 | 221 | 37.6 % | 37.6 % | 100.0 % | 37 ms | 41 ms |
| 257-512 | 34 | 41.2 % | 41.2 % | 100.0 % | 39 ms | 43 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
