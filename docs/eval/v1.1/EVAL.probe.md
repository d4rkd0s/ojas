# Ojas evaluation

Generated 2026-11-26 22:26 UTC by `scripts/eval/run_eval.py --gold /home/ubuntu/ojas-data/v1.1/probe.jsonl --no-haiku --run 'label=mini v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.1,model=/home/ubuntu/ws-v11/models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1,model=/home/ubuntu/ws-c/models/ojas-gate-mini,backend=mlx,role=base,size=mini' --run 'label=nano v1,model=/home/ubuntu/ws-c/models/ojas-gate-nano,backend=mlx,role=base,size=nano' --out-json data/eval/probe.json --out-md data/eval/EVAL.probe.md --preds-dir data/eval/preds-probe` (commit ?).

- Gold set: `/home/ubuntu/ojas-data/v1.1/probe.jsonl`, 608 items, sha256 `a994313fd70fe110...`
- Items per task: gate 608 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.1 | 90-95 % | 90.8 % of 567 answered (coverage 93.3 % of 608 clear) | in band |
| Accuracy on answered gate questions, nano v1.1 | 90-95 % | 87.7 % of 415 answered (coverage 68.3 % of 608 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.1 | no number set; read with accuracy | 6.7 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.1 | no number set; read with accuracy | 31.7 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.034, Brier 0.152 | ECE within 0.05; ~0.9-confidence answers right 96 % (off by more than 5 points) |
| Calibration (gate), nano v1.1 | 0.9 confidence = right 9 in 10 | ECE 0.036, Brier 0.277 | ECE within 0.05; ~0.9-confidence answers right 92 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 34 ms, p95 45 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 33 ms, p95 35 ms | meets (<1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 608 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (608 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.1 | trained | 0.56 | 88.0 % | 90.8 % | 93.3 % | 6.7 % | n/a | 0.0 % | 0.034 | 0.152 | 0.023 | 34 ms | 45 ms |
| nano v1.1 | trained | 0.74 | 79.9 % | 87.7 % | 68.3 % | 31.7 % | n/a | 0.0 % | 0.036 | 0.277 | 0.076 | 33 ms | 35 ms |
| mini v1 | base | 0.67 | 58.6 % | 58.5 % | 69.4 % | 30.6 % | n/a | 0.0 % | 0.188 | 0.560 | 0.337 | 36 ms | 47 ms |
| nano v1 | base | 0.77 | 53.1 % | 55.5 % | 55.1 % | 44.9 % | n/a | 0.0 % | 0.222 | 0.609 | 0.424 | 33 ms | 37 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 34 ms | 45 ms | 36 ms | 51 ms | 2.6 s |
| nano v1.1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 33 ms | 35 ms | 33 ms | 36 ms | 0.3 s |
| mini v1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 36 ms | 47 ms | 38 ms | 49 ms | 0.9 s |
| nano v1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 33 ms | 37 ms | 34 ms | 38 ms | 0.3 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 88.0 % | n/a |
| 0.50 | 100.0 % | 88.0 % | n/a |
| 0.55 | 94.1 % | 90.4 % | n/a |
| 0.60 | 90.5 % | 92.2 % | n/a |
| 0.65 | 85.9 % | 94.6 % | n/a |
| 0.70 | 82.4 % | 95.6 % | n/a |
| 0.75 | 79.4 % | 96.1 % | n/a |
| 0.80 | 75.8 % | 97.4 % | n/a |
| 0.85 | 69.4 % | 98.1 % | n/a |
| 0.90 | 59.2 % | 98.6 % | n/a |
| 0.95 | 46.4 % | 99.3 % | n/a |
| 0.99 | 14.0 % | 98.8 % | n/a |

**gate / nano v1.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 79.9 % | n/a |
| 0.50 | 100.0 % | 79.9 % | n/a |
| 0.55 | 92.1 % | 82.3 % | n/a |
| 0.60 | 85.2 % | 83.4 % | n/a |
| 0.65 | 79.8 % | 84.5 % | n/a |
| 0.70 | 73.7 % | 86.2 % | n/a |
| 0.75 | 66.6 % | 87.9 % | n/a |
| 0.80 | 56.2 % | 92.1 % | n/a |
| 0.85 | 46.7 % | 95.8 % | n/a |
| 0.90 | 38.2 % | 97.4 % | n/a |
| 0.95 | 23.7 % | 99.3 % | n/a |
| 0.99 | 5.9 % | 100.0 % | n/a |

**gate / mini v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 58.6 % | n/a |
| 0.50 | 100.0 % | 58.6 % | n/a |
| 0.55 | 90.8 % | 58.0 % | n/a |
| 0.60 | 81.1 % | 58.2 % | n/a |
| 0.65 | 73.4 % | 58.3 % | n/a |
| 0.70 | 63.2 % | 59.1 % | n/a |
| 0.75 | 53.5 % | 59.4 % | n/a |
| 0.80 | 40.0 % | 63.0 % | n/a |
| 0.85 | 28.8 % | 69.1 % | n/a |
| 0.90 | 18.6 % | 71.7 % | n/a |
| 0.95 | 12.0 % | 83.6 % | n/a |
| 0.99 | 1.3 % | 100.0 % | n/a |

**gate / nano v1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 53.1 % | n/a |
| 0.50 | 100.0 % | 53.1 % | n/a |
| 0.55 | 91.4 % | 53.1 % | n/a |
| 0.60 | 83.6 % | 53.5 % | n/a |
| 0.65 | 74.0 % | 54.7 % | n/a |
| 0.70 | 65.6 % | 56.1 % | n/a |
| 0.75 | 58.7 % | 56.6 % | n/a |
| 0.80 | 44.6 % | 57.6 % | n/a |
| 0.85 | 27.6 % | 57.7 % | n/a |
| 0.90 | 11.2 % | 64.7 % | n/a |
| 0.95 | 1.8 % | 72.7 % | n/a |
| 0.99 | 0.0 % | n/a | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.1** (ECE 0.034)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 58 | 0.546 | 0.483 |
| 0.6-0.7 | 49 | 0.647 | 0.571 |
| 0.7-0.8 | 40 | 0.753 | 0.750 |
| 0.8-0.9 | 101 | 0.860 | 0.931 |
| 0.9-1.0 | 360 | 0.970 | 0.986 |

**gate / nano v1.1** (ECE 0.036)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 90 | 0.551 | 0.600 |
| 0.6-0.7 | 70 | 0.652 | 0.657 |
| 0.7-0.8 | 106 | 0.752 | 0.670 |
| 0.8-0.9 | 110 | 0.850 | 0.809 |
| 0.9-1.0 | 232 | 0.958 | 0.974 |

**gate / mini v1** (ECE 0.188)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 115 | 0.550 | 0.600 |
| 0.6-0.7 | 109 | 0.652 | 0.550 |
| 0.7-0.8 | 141 | 0.753 | 0.525 |
| 0.8-0.9 | 130 | 0.847 | 0.554 |
| 0.9-1.0 | 113 | 0.956 | 0.717 |

**gate / nano v1** (ECE 0.222)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 100 | 0.547 | 0.510 |
| 0.6-0.7 | 109 | 0.648 | 0.440 |
| 0.7-0.8 | 128 | 0.758 | 0.531 |
| 0.8-0.9 | 203 | 0.852 | 0.552 |
| 0.9-1.0 | 68 | 0.925 | 0.647 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 78.7 % | 85.3 % | 90.7 % | 29 ms | 33 ms |
| 129-256 | 257 | 89.5 % | 92.4 % | 92.6 % | 32 ms | 37 ms |
| 257-512 | 276 | 89.1 % | 90.8 % | 94.6 % | 41 ms | 47 ms |

**gate / nano v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 78.7 % | 97.4 % | 50.7 % | 32 ms | 33 ms |
| 129-256 | 257 | 78.6 % | 84.6 % | 73.2 % | 33 ms | 34 ms |
| 257-512 | 276 | 81.5 % | 88.9 % | 68.5 % | 34 ms | 35 ms |

**gate / mini v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 57.3 % | 53.6 % | 74.7 % | 34 ms | 35 ms |
| 129-256 | 257 | 58.8 % | 58.9 % | 73.9 % | 35 ms | 38 ms |
| 257-512 | 276 | 58.7 % | 59.7 % | 63.8 % | 43 ms | 47 ms |

**gate / nano v1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 53.3 % | 56.8 % | 58.7 % | 34 ms | 35 ms |
| 129-256 | 257 | 53.7 % | 59.4 % | 62.3 % | 33 ms | 36 ms |
| 257-512 | 276 | 52.5 % | 50.4 % | 47.5 % | 34 ms | 37 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
