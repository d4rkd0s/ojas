# Ojas evaluation

Generated 2026-12-01 00:34 UTC by `scripts/eval/run_eval.py --gold data/v1.1/test.jsonl --no-haiku --run 'label=mini v1.2.1,model=models/ojas-gate-mini,backend=mlx,role=trained,size=mini' --run 'label=nano v1.2.1,model=models/ojas-gate-nano,backend=mlx,role=trained,size=nano' --run 'label=mini v1.1,model=models/ojas-gate-mini,backend=mlx,role=base,size=mini' --out-json data/eval/v11test.json --out-md data/eval/EVAL.v11test.md --preds-dir data/eval/preds-v11test` (commit ?).

- Gold set: `data/v1.1/test.jsonl`, 1714 items, sha256 `8eccc6f8c5f579cf...`
- Items per task: gate 1408 (0 ambiguous), change-type 306 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, mini v1.2.1 | 90-95 % | 97.3 % of 1390 answered (coverage 98.7 % of 1408 clear) | above the band (good; check the set is not too easy) |
| Accuracy on answered gate questions, nano v1.2.1 | 90-95 % | 94.8 % of 1379 answered (coverage 97.9 % of 1408 clear) | in band |
| Abstain rate (gate), mini v1.2.1 | no number set; read with accuracy | 1.3 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), nano v1.2.1 | no number set; read with accuracy | 2.1 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), mini v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.020, Brier 0.056 | ECE within 0.05; ~0.9-confidence answers right 90 % (within 5 points) |
| Calibration (gate), nano v1.2.1 | 0.9 confidence = right 9 in 10 | ECE 0.029, Brier 0.078 | ECE within 0.05; ~0.9-confidence answers right 97 % (off by more than 5 points) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 36 ms, p95 45 ms | meets (<1 s) |
| Speed, MLX CUDA GPU (NVIDIA A10G) | < 1 s per decision, any machine | p50 33 ms, p95 38 ms | meets (<1 s) |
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
| mini v1.2.1 | trained | 0.52 | 96.7 % | 97.3 % | 98.7 % | 1.3 % | n/a | 0.0 % | 0.020 | 0.056 | 0.003 | 35 ms | 45 ms |
| nano v1.2.1 | trained | 0.54 | 93.5 % | 94.8 % | 97.9 % | 2.1 % | n/a | 0.0 % | 0.029 | 0.078 | 0.006 | 33 ms | 36 ms |
| mini v1.1 | base | 0.56 | 95.2 % | 95.7 % | 98.2 % | 1.8 % | n/a | 0.0 % | 0.019 | 0.082 | 0.007 | 36 ms | 45 ms |

### change-type (306 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mini v1.2.1 | trained | 0.11 | 99.3 % | 99.3 % | 100.0 % | 0.0 % | n/a | n/a | 0.010 | 0.009 | 0.000 | 39 ms | 48 ms |
| nano v1.2.1 | trained | 0.11 | 99.7 % | 99.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.007 | 0.005 | 0.000 | 37 ms | 41 ms |
| mini v1.1 | base | 0.11 | 99.7 % | 99.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.004 | 0.004 | 0.000 | 39 ms | 46 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| mini v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 36 ms | 45 ms | 36 ms | 63 ms | 2.6 s |
| nano v1.2.1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 33 ms | 38 ms | 34 ms | 43 ms | 0.3 s |
| mini v1.1 | MLX CUDA GPU (NVIDIA A10G) | 1714 | 36 ms | 45 ms | 37 ms | 56 ms | 0.9 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 96.7 % | n/a |
| 0.50 | 100.0 % | 96.7 % | n/a |
| 0.55 | 97.8 % | 97.5 % | n/a |
| 0.60 | 95.2 % | 98.1 % | n/a |
| 0.65 | 94.3 % | 98.3 % | n/a |
| 0.70 | 93.3 % | 98.6 % | n/a |
| 0.75 | 92.5 % | 98.5 % | n/a |
| 0.80 | 91.2 % | 98.5 % | n/a |
| 0.85 | 89.3 % | 98.8 % | n/a |
| 0.90 | 86.5 % | 99.2 % | n/a |
| 0.95 | 80.7 % | 99.7 % | n/a |
| 0.99 | 48.4 % | 100.0 % | n/a |

**gate / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 93.5 % | n/a |
| 0.50 | 100.0 % | 93.5 % | n/a |
| 0.55 | 97.4 % | 95.1 % | n/a |
| 0.60 | 95.0 % | 96.6 % | n/a |
| 0.65 | 93.7 % | 97.3 % | n/a |
| 0.70 | 91.9 % | 97.6 % | n/a |
| 0.75 | 90.3 % | 98.1 % | n/a |
| 0.80 | 87.8 % | 98.6 % | n/a |
| 0.85 | 84.8 % | 99.2 % | n/a |
| 0.90 | 79.4 % | 99.6 % | n/a |
| 0.95 | 67.5 % | 99.9 % | n/a |
| 0.99 | 25.6 % | 100.0 % | n/a |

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

**change-type / mini v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.3 % | n/a |
| 0.50 | 100.0 % | 99.3 % | n/a |
| 0.55 | 100.0 % | 99.3 % | n/a |
| 0.60 | 99.7 % | 99.3 % | n/a |
| 0.65 | 99.7 % | 99.3 % | n/a |
| 0.70 | 99.3 % | 99.7 % | n/a |
| 0.75 | 99.3 % | 99.7 % | n/a |
| 0.80 | 99.0 % | 99.7 % | n/a |
| 0.85 | 98.7 % | 100.0 % | n/a |
| 0.90 | 98.7 % | 100.0 % | n/a |
| 0.95 | 98.0 % | 100.0 % | n/a |
| 0.99 | 91.5 % | 100.0 % | n/a |

**change-type / nano v1.2.1**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 99.7 % | n/a |
| 0.50 | 100.0 % | 99.7 % | n/a |
| 0.55 | 100.0 % | 99.7 % | n/a |
| 0.60 | 99.7 % | 99.7 % | n/a |
| 0.65 | 99.7 % | 99.7 % | n/a |
| 0.70 | 99.7 % | 99.7 % | n/a |
| 0.75 | 99.7 % | 99.7 % | n/a |
| 0.80 | 99.3 % | 100.0 % | n/a |
| 0.85 | 99.0 % | 100.0 % | n/a |
| 0.90 | 99.0 % | 100.0 % | n/a |
| 0.95 | 98.4 % | 100.0 % | n/a |
| 0.99 | 92.8 % | 100.0 % | n/a |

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

## Reliability (10 equal-width confidence bins, clear items)

**gate / mini v1.2.1** (ECE 0.020)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 67 | 0.554 | 0.687 |
| 0.6-0.7 | 28 | 0.650 | 0.786 |
| 0.7-0.8 | 29 | 0.759 | 1.000 |
| 0.8-0.9 | 66 | 0.858 | 0.864 |
| 0.9-1.0 | 1218 | 0.985 | 0.992 |

**gate / nano v1.2.1** (ECE 0.029)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 71 | 0.549 | 0.366 |
| 0.6-0.7 | 43 | 0.652 | 0.651 |
| 0.7-0.8 | 58 | 0.754 | 0.759 |
| 0.8-0.9 | 118 | 0.860 | 0.898 |
| 0.9-1.0 | 1118 | 0.975 | 0.996 |

**gate / mini v1.1** (ECE 0.019)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 45 | 0.557 | 0.689 |
| 0.6-0.7 | 63 | 0.649 | 0.778 |
| 0.7-0.8 | 41 | 0.744 | 0.854 |
| 0.8-0.9 | 90 | 0.866 | 0.856 |
| 0.9-1.0 | 1169 | 0.977 | 0.983 |

**change-type / mini v1.2.1** (ECE 0.010)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.578 | 1.000 |
| 0.6-0.7 | 1 | 0.687 | 0.000 |
| 0.7-0.8 | 1 | 0.757 | 1.000 |
| 0.8-0.9 | 1 | 0.842 | 0.000 |
| 0.9-1.0 | 302 | 0.997 | 1.000 |

**change-type / nano v1.2.1** (ECE 0.007)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 1 | 0.599 | 1.000 |
| 0.7-0.8 | 1 | 0.763 | 0.000 |
| 0.8-0.9 | 1 | 0.837 | 1.000 |
| 0.9-1.0 | 303 | 0.997 | 1.000 |

**change-type / mini v1.1** (ECE 0.004)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 2 | 0.639 | 0.500 |
| 0.7-0.8 | 1 | 0.768 | 1.000 |
| 0.8-0.9 | 1 | 0.897 | 1.000 |
| 0.9-1.0 | 302 | 0.998 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 96.7 % | 96.6 % | 99.5 % | 29 ms | 33 ms |
| 129-256 | 703 | 96.2 % | 96.5 % | 98.9 % | 32 ms | 39 ms |
| 257-512 | 496 | 97.6 % | 98.8 % | 98.2 % | 41 ms | 47 ms |

**gate / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 95.2 % | 97.0 % | 97.1 % | 32 ms | 34 ms |
| 129-256 | 703 | 92.9 % | 94.0 % | 97.9 % | 33 ms | 35 ms |
| 257-512 | 496 | 93.8 % | 94.9 % | 98.4 % | 34 ms | 36 ms |

**gate / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 209 | 95.2 % | 96.1 % | 98.6 % | 34 ms | 37 ms |
| 129-256 | 703 | 93.9 % | 93.9 % | 98.7 % | 34 ms | 38 ms |
| 257-512 | 496 | 97.2 % | 98.1 % | 97.2 % | 41 ms | 46 ms |

**change-type / mini v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 37 ms | 38 ms |
| 129-256 | 221 | 99.1 % | 99.1 % | 100.0 % | 39 ms | 43 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 46 ms | 55 ms |

**change-type / nano v1.2.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 37 ms | 39 ms |
| 129-256 | 221 | 99.5 % | 99.5 % | 100.0 % | 37 ms | 40 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 39 ms | 43 ms |

**change-type / mini v1.1**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 51 | 100.0 % | 100.0 % | 100.0 % | 40 ms | 41 ms |
| 129-256 | 221 | 99.5 % | 99.5 % | 100.0 % | 39 ms | 41 ms |
| 257-512 | 34 | 100.0 % | 100.0 % | 100.0 % | 46 ms | 55 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
