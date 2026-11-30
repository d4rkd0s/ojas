# Ojas evaluation

Generated 2026-11-30 01:05 UTC by `scripts/eval/run_eval.py --gold data/v1.1/probe.jsonl --no-haiku --run 'label=mini v1.2,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v11probe.json --out-md data/eval/EVAL.v11probe.md --preds-dir data/eval/preds-v11probe` (commit ?).

- Gold set: `data/v1.1/probe.jsonl`, 608 items, sha256 `a994313fd70fe110...`
- Items per task: gate 608 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2 | 90-95 % | 90.0 % of 598 answered (coverage 98.4 % of 608 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2 | 90-95 % | 83.8 % of 474 answered (coverage 78.0 % of 608 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2 | no number set; read with accuracy | 1.6 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2 | no number set; read with accuracy | 22.0 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.017, Brier 0.153 | ECE within 0.05; ~0.9-confidence answers right 90 % (within 5 points) |
| Calibration (gate), nano v1.2 | 0.9 confidence = right 9 in 10 | ECE 0.020, Brier 0.295 | ECE within 0.05; ~0.9-confidence answers right 93 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 32 ms, p95 41 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA L4) | < 1 s per decision, any machine | p50 29 ms, p95 31 ms | meets (<1 s) |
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
| mini v1.2 | trained | 0.52 | 89.5 % | 90.0 % | 98.4 % | 1.6 % | n/a | 0.0 % | 0.017 | 0.153 | 0.024 | 32 ms | 41 ms |
| nano v1.2 | trained | 0.63 | 77.1 % | 83.8 % | 78.0 % | 22.0 % | n/a | 0.0 % | 0.020 | 0.295 | 0.095 | 29 ms | 31 ms |
| mini v1.1 | base | 0.56 | 88.0 % | 90.8 % | 93.3 % | 6.7 % | n/a | 0.0 % | 0.034 | 0.152 | 0.023 | 33 ms | 41 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2 | MLX CUDA GPU (NVIDIA L4) | 608 | 32 ms | 41 ms | 33 ms | 43 ms | 2.2 s |
| nano v1.2 | MLX CUDA GPU (NVIDIA L4) | 608 | 29 ms | 31 ms | 29 ms | 33 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA L4) | 608 | 33 ms | 41 ms | 33 ms | 44 ms | 0.8 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 89.5 % | n/a |
| 0.50 | 100.0 % | 89.5 % | n/a |
| 0.55 | 95.7 % | 91.1 % | n/a |
| 0.60 | 91.4 % | 92.4 % | n/a |
| 0.65 | 89.1 % | 93.2 % | n/a |
| 0.70 | 86.2 % | 93.7 % | n/a |
| 0.75 | 83.6 % | 94.7 % | n/a |
| 0.80 | 78.6 % | 96.0 % | n/a |
| 0.85 | 72.2 % | 96.4 % | n/a |
| 0.90 | 64.6 % | 98.0 % | n/a |
| 0.95 | 51.5 % | 99.0 % | n/a |
| 0.99 | 23.7 % | 100.0 % | n/a |

**gate / nano v1.2**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 77.1 % | n/a |
| 0.50 | 100.0 % | 77.1 % | n/a |
| 0.55 | 91.3 % | 78.9 % | n/a |
| 0.60 | 82.1 % | 83.0 % | n/a |
| 0.65 | 76.2 % | 84.2 % | n/a |
| 0.70 | 67.6 % | 87.6 % | n/a |
| 0.75 | 59.0 % | 90.3 % | n/a |
| 0.80 | 49.2 % | 92.6 % | n/a |
| 0.85 | 41.9 % | 95.3 % | n/a |
| 0.90 | 34.2 % | 96.6 % | n/a |
| 0.95 | 24.7 % | 96.7 % | n/a |
| 0.99 | 6.6 % | 95.0 % | n/a |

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
| 0.90 | 59.4 % | 98.6 % | n/a |
| 0.95 | 46.4 % | 99.3 % | n/a |
| 0.99 | 14.0 % | 98.8 % | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2** (ECE 0.017)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 52 | 0.552 | 0.577 |
| 0.6-0.7 | 32 | 0.654 | 0.719 |
| 0.7-0.8 | 46 | 0.756 | 0.696 |
| 0.8-0.9 | 85 | 0.854 | 0.871 |
| 0.9-1.0 | 393 | 0.973 | 0.980 |

**gate / nano v1.2** (ECE 0.020)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 109 | 0.551 | 0.505 |
| 0.6-0.7 | 88 | 0.654 | 0.614 |
| 0.7-0.8 | 112 | 0.750 | 0.741 |
| 0.8-0.9 | 91 | 0.853 | 0.835 |
| 0.9-1.0 | 208 | 0.963 | 0.966 |

**gate / mini v1.1** (ECE 0.034)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 58 | 0.546 | 0.483 |
| 0.6-0.7 | 49 | 0.647 | 0.571 |
| 0.7-0.8 | 40 | 0.753 | 0.750 |
| 0.8-0.9 | 100 | 0.859 | 0.930 |
| 0.9-1.0 | 361 | 0.969 | 0.986 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 82.7 % | 82.4 % | 98.7 % | 27 ms | 28 ms |
| 129-256 | 257 | 91.1 % | 92.1 % | 98.4 % | 30 ms | 33 ms |
| 257-512 | 276 | 89.9 % | 90.0 % | 98.2 % | 36 ms | 42 ms |

**gate / nano v1.2**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 74.7 % | 89.8 % | 65.3 % | 29 ms | 31 ms |
| 129-256 | 257 | 76.3 % | 81.4 % | 79.4 % | 29 ms | 31 ms |
| 257-512 | 276 | 78.6 % | 84.6 % | 80.1 % | 28 ms | 31 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 78.7 % | 85.3 % | 90.7 % | 28 ms | 31 ms |
| 129-256 | 257 | 89.5 % | 92.4 % | 92.6 % | 31 ms | 34 ms |
| 257-512 | 276 | 89.1 % | 90.8 % | 94.6 % | 36 ms | 42 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
