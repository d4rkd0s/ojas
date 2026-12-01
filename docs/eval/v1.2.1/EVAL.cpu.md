# Ojas evaluation

> Quick sample: at most 100 items per task.

Generated 2026-12-01 00:43 UTC by `scripts/eval/run_eval.py --gold data/v1.2/probe.jsonl --no-haiku --limit 100 --run 'label=nano v1.2.1 Q8_0 cpu,model=models/ojas-gate-nano,backend=llamacpp,role=trained,size=nano' --run 'label=mini v1.2.1 Q8_0 cpu,model=models/ojas-gate-mini,backend=llamacpp,role=trained,size=mini' --out-json data/eval/cpu.json --out-md data/eval/EVAL.cpu.md` (commit ?).

- Gold set: `data/v1.2/probe.jsonl`, 180 items, sha256 `8b73204e6eb5c5c1...`
- Items per task: gate 100 (14 ambiguous), label 80 (8 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, nano v1.2.1 Q8_0 cpu | 90-95 % | 87.3 % of 71 answered (coverage 82.6 % of 86 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, mini v1.2.1 Q8_0 cpu | 90-95 % | 87.0 % of 77 answered (coverage 89.5 % of 86 clear) | below the 90%-95% band |
| Abstain rate (gate), nano v1.2.1 Q8_0 cpu | no number set; read with accuracy | 23.0 % overall; 57.1 % of designed-ambiguous items; precision 34.8 % | reported (no target to judge against) |
| Abstain rate (gate), mini v1.2.1 Q8_0 cpu | no number set; read with accuracy | 10.0 % overall; 7.1 % of designed-ambiguous items; precision 10.0 % | reported (no target to judge against) |
| Calibration (gate), nano v1.2.1 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.028, Brier 0.213 | ECE within 0.05; ~0.9-confidence answers right 100 % (off by more than 5 points) |
| Calibration (gate), mini v1.2.1 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.063, Brier 0.151 | ECE above 0.05; ~0.9-confidence answers right 100 % (off by more than 5 points) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 309 ms, p95 1027 ms | misses (>=1 s) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 782 ms, p95 2577 ms | misses (>=1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 180 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (86 clear + 14 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano v1.2.1 Q8_0 cpu | trained | 0.54 | 82.6 % | 87.3 % | 82.6 % | 23.0 % | 57.1 % | 34.8 % | 0.028 | 0.213 | 0.050 | 486 ms | 1115 ms |
| mini v1.2.1 Q8_0 cpu | trained | 0.52 | 86.0 % | 87.0 % | 89.5 % | 10.0 % | 7.1 % | 10.0 % | 0.063 | 0.151 | 0.024 | 1276 ms | 2841 ms |

### label (72 clear + 8 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano v1.2.1 Q8_0 cpu | trained | 0.28 | 76.4 % | 76.4 % | 100.0 % | 0.0 % | 0.0 % | n/a | 0.110 | 0.383 | 0.082 | 231 ms | 334 ms |
| mini v1.2.1 Q8_0 cpu | trained | 0.94 | 76.4 % | 91.5 % | 65.3 % | 40.0 % | 87.5 % | 21.9 % | 0.154 | 0.360 | 0.065 | 582 ms | 842 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| nano v1.2.1 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 180 | 309 ms | 1027 ms | 427 ms | 1239 ms | 1.6 s |
| mini v1.2.1 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 180 | 782 ms | 2577 ms | 1082 ms | 3138 ms | 0.6 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / nano v1.2.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 82.6 % | 0.0 % |
| 0.50 | 100.0 % | 82.6 % | 0.0 % |
| 0.55 | 80.2 % | 88.4 % | 57.1 % |
| 0.60 | 76.7 % | 92.4 % | 64.3 % |
| 0.65 | 69.8 % | 95.0 % | 71.4 % |
| 0.70 | 69.8 % | 95.0 % | 78.6 % |
| 0.75 | 68.6 % | 94.9 % | 85.7 % |
| 0.80 | 64.0 % | 96.4 % | 85.7 % |
| 0.85 | 60.5 % | 98.1 % | 92.9 % |
| 0.90 | 50.0 % | 97.7 % | 92.9 % |
| 0.95 | 32.6 % | 96.4 % | 100.0 % |
| 0.99 | 7.0 % | 100.0 % | 100.0 % |

**gate / mini v1.2.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 86.0 % | 0.0 % |
| 0.50 | 100.0 % | 86.0 % | 0.0 % |
| 0.55 | 79.1 % | 97.1 % | 50.0 % |
| 0.60 | 76.7 % | 98.5 % | 71.4 % |
| 0.65 | 73.3 % | 100.0 % | 85.7 % |
| 0.70 | 72.1 % | 100.0 % | 85.7 % |
| 0.75 | 68.6 % | 100.0 % | 100.0 % |
| 0.80 | 66.3 % | 100.0 % | 100.0 % |
| 0.85 | 65.1 % | 100.0 % | 100.0 % |
| 0.90 | 60.5 % | 100.0 % | 100.0 % |
| 0.95 | 50.0 % | 100.0 % | 100.0 % |
| 0.99 | 16.3 % | 100.0 % | 100.0 % |

**label / nano v1.2.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 76.4 % | 0.0 % |
| 0.50 | 100.0 % | 76.4 % | 25.0 % |
| 0.55 | 94.4 % | 77.9 % | 62.5 % |
| 0.60 | 90.3 % | 78.5 % | 62.5 % |
| 0.65 | 88.9 % | 78.1 % | 75.0 % |
| 0.70 | 80.6 % | 79.3 % | 87.5 % |
| 0.75 | 73.6 % | 86.8 % | 87.5 % |
| 0.80 | 69.4 % | 90.0 % | 87.5 % |
| 0.85 | 62.5 % | 93.3 % | 100.0 % |
| 0.90 | 56.9 % | 92.7 % | 100.0 % |
| 0.95 | 43.1 % | 96.8 % | 100.0 % |
| 0.99 | 25.0 % | 100.0 % | 100.0 % |

**label / mini v1.2.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 76.4 % | 0.0 % |
| 0.50 | 100.0 % | 76.4 % | 25.0 % |
| 0.55 | 98.6 % | 76.1 % | 50.0 % |
| 0.60 | 95.8 % | 76.8 % | 50.0 % |
| 0.65 | 88.9 % | 79.7 % | 50.0 % |
| 0.70 | 86.1 % | 80.6 % | 62.5 % |
| 0.75 | 83.3 % | 83.3 % | 62.5 % |
| 0.80 | 80.6 % | 86.2 % | 62.5 % |
| 0.85 | 79.2 % | 86.0 % | 62.5 % |
| 0.90 | 73.6 % | 90.6 % | 75.0 % |
| 0.95 | 61.1 % | 95.5 % | 87.5 % |
| 0.99 | 44.4 % | 100.0 % | 100.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / nano v1.2.1 Q8_0 cpu** (ECE 0.028)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 20 | 0.532 | 0.500 |
| 0.6-0.7 | 6 | 0.619 | 0.667 |
| 0.7-0.8 | 5 | 0.757 | 0.800 |
| 0.8-0.9 | 12 | 0.870 | 0.917 |
| 0.9-1.0 | 43 | 0.960 | 0.977 |

**gate / mini v1.2.1 Q8_0 cpu** (ECE 0.063)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 20 | 0.528 | 0.450 |
| 0.6-0.7 | 4 | 0.638 | 0.750 |
| 0.7-0.8 | 5 | 0.738 | 1.000 |
| 0.8-0.9 | 5 | 0.856 | 1.000 |
| 0.9-1.0 | 52 | 0.974 | 1.000 |

**label / nano v1.2.1 Q8_0 cpu** (ECE 0.110)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 7 | 0.558 | 0.571 |
| 0.6-0.7 | 7 | 0.669 | 0.714 |
| 0.7-0.8 | 8 | 0.748 | 0.125 |
| 0.8-0.9 | 9 | 0.848 | 0.778 |
| 0.9-1.0 | 41 | 0.972 | 0.927 |

**label / mini v1.2.1 Q8_0 cpu** (ECE 0.154)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 3 | 0.571 | 0.667 |
| 0.6-0.7 | 7 | 0.640 | 0.429 |
| 0.7-0.8 | 4 | 0.754 | 0.000 |
| 0.8-0.9 | 5 | 0.859 | 0.400 |
| 0.9-1.0 | 53 | 0.982 | 0.906 |

## Input length buckets (tokens of the caller's text)

**gate / nano v1.2.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 31 | 87.0 % | 89.5 % | 82.6 % | 267 ms | 332 ms |
| 129-256 | 31 | 82.8 % | 87.0 % | 79.3 % | 422 ms | 689 ms |
| 257-512 | 38 | 79.4 % | 86.2 % | 85.3 % | 897 ms | 1215 ms |

**gate / mini v1.2.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 31 | 87.0 % | 85.0 % | 87.0 % | 691 ms | 863 ms |
| 129-256 | 31 | 89.7 % | 92.0 % | 86.2 % | 1104 ms | 1730 ms |
| 257-512 | 38 | 82.4 % | 84.4 % | 94.1 % | 2263 ms | 3076 ms |

**label / nano v1.2.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 76.4 % | 76.4 % | 100.0 % | 231 ms | 334 ms |

**label / mini v1.2.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 76.4 % | 91.5 % | 65.3 % | 582 ms | 842 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
