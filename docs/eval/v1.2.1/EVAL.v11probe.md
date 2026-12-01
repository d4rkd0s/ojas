# Ojas evaluation

Generated 2026-12-01 00:35 UTC by `scripts/eval/run_eval.py --gold data/v1.1/probe.jsonl --no-haiku --run 'label=mini v1.2.1,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2.1,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v11probe.json --out-md data/eval/EVAL.v11probe.md --preds-dir data/eval/preds-v11probe` (commit ?).

- Gold set: `data/v1.1/probe.jsonl`, 608 items, sha256 `a994313fd70fe110...`
- Items per task: gate 608 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2.1 | 90-95 % | 89.9 % of 594 answered (coverage 97.7 % of 608 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, nano v1.2.1 | 90-95 % | 82.0 % of 579 answered (coverage 95.2 % of 608 clear) | below the 90%-95% band |
| Abstain rate (gate), mini v1.2.1 | no number set; read with accuracy | 2.3 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2.1 | no number set; read with accuracy | 4.8 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.027, Brier 0.147 | ECE within 0.05; ~0.9-confidence answers right 96 % (off by more than 5 points) |
| Calibration (gate), nano v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.038, Brier 0.265 | ECE within 0.05; ~0.9-confidence answers right 89 % (within 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 35 ms, p95 46 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 33 ms, p95 36 ms | meets (<1 s) |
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
| mini v1.2.1 | trained | 0.52 | 89.0 % | 89.9 % | 97.7 % | 2.3 % | n/a | 0.0 % | 0.027 | 0.147 | 0.021 | 35 ms | 46 ms |
| nano v1.2.1 | trained | 0.54 | 80.4 % | 82.0 % | 95.2 % | 4.8 % | n/a | 0.0 % | 0.038 | 0.265 | 0.074 | 33 ms | 36 ms |
| mini v1.1 | base | 0.56 | 88.0 % | 90.8 % | 93.3 % | 6.7 % | n/a | 0.0 % | 0.034 | 0.152 | 0.023 | 37 ms | 46 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 35 ms | 46 ms | 36 ms | 51 ms | 2.5 s |
| nano v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 33 ms | 36 ms | 33 ms | 37 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 608 | 37 ms | 46 ms | 39 ms | 48 ms | 0.9 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 89.0 % | n/a |
| 0.50 | 100.0 % | 89.0 % | n/a |
| 0.55 | 94.9 % | 91.5 % | n/a |
| 0.60 | 91.9 % | 92.5 % | n/a |
| 0.65 | 88.3 % | 93.3 % | n/a |
| 0.70 | 82.7 % | 95.0 % | n/a |
| 0.75 | 77.1 % | 97.2 % | n/a |
| 0.80 | 72.2 % | 97.9 % | n/a |
| 0.85 | 66.9 % | 98.8 % | n/a |
| 0.90 | 60.2 % | 98.9 % | n/a |
| 0.95 | 48.7 % | 99.7 % | n/a |
| 0.99 | 19.2 % | 99.1 % | n/a |

**gate / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 80.4 % | n/a |
| 0.50 | 100.0 % | 80.4 % | n/a |
| 0.55 | 93.8 % | 82.5 % | n/a |
| 0.60 | 89.3 % | 84.2 % | n/a |
| 0.65 | 84.4 % | 85.4 % | n/a |
| 0.70 | 78.8 % | 86.8 % | n/a |
| 0.75 | 73.5 % | 88.6 % | n/a |
| 0.80 | 67.3 % | 91.4 % | n/a |
| 0.85 | 59.4 % | 93.1 % | n/a |
| 0.90 | 49.3 % | 94.7 % | n/a |
| 0.95 | 32.2 % | 96.4 % | n/a |
| 0.99 | 8.6 % | 98.1 % | n/a |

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

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2.1** (ECE 0.027)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 49 | 0.544 | 0.490 |
| 0.6-0.7 | 56 | 0.656 | 0.696 |
| 0.7-0.8 | 64 | 0.751 | 0.750 |
| 0.8-0.9 | 73 | 0.856 | 0.932 |
| 0.9-1.0 | 366 | 0.974 | 0.989 |

**gate / nano v1.2.1** (ECE 0.038)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 65 | 0.548 | 0.492 |
| 0.6-0.7 | 64 | 0.653 | 0.641 |
| 0.7-0.8 | 70 | 0.752 | 0.600 |
| 0.8-0.9 | 109 | 0.855 | 0.826 |
| 0.9-1.0 | 300 | 0.962 | 0.947 |

**gate / mini v1.1** (ECE 0.034)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 58 | 0.546 | 0.483 |
| 0.6-0.7 | 49 | 0.647 | 0.571 |
| 0.7-0.8 | 40 | 0.753 | 0.750 |
| 0.8-0.9 | 101 | 0.860 | 0.931 |
| 0.9-1.0 | 360 | 0.970 | 0.986 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 82.7 % | 83.6 % | 97.3 % | 31 ms | 33 ms |
| 129-256 | 257 | 91.4 % | 92.1 % | 98.8 % | 32 ms | 38 ms |
| 257-512 | 276 | 88.4 % | 89.5 % | 96.7 % | 41 ms | 47 ms |

**gate / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 78.7 % | 83.1 % | 86.7 % | 33 ms | 35 ms |
| 129-256 | 257 | 79.4 % | 81.0 % | 96.1 % | 33 ms | 35 ms |
| 257-512 | 276 | 81.9 % | 82.8 % | 96.7 % | 34 ms | 36 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 75 | 78.7 % | 85.3 % | 90.7 % | 34 ms | 38 ms |
| 129-256 | 257 | 89.5 % | 92.4 % | 92.6 % | 36 ms | 38 ms |
| 257-512 | 276 | 89.1 % | 90.8 % | 94.6 % | 43 ms | 47 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
