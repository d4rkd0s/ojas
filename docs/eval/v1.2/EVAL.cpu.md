# Ojas evaluation

> Quick sample: at most 100 items per task.

Generated 2026-11-30 01:12 UTC by `scripts/eval/run_eval.py --gold data/v1.2/probe.jsonl --no-haiku --limit 100 --run 'label=nano v1.2 Q8_0 cpu,model=models/ojas-gate-nano,backend=llamacpp,role=trained,size=nano' --run 'label=mini v1.2 Q8_0 cpu,model=models/ojas-gate-mini,backend=llamacpp,role=trained,size=mini' --out-json data/eval/cpu.json --out-md data/eval/EVAL.cpu.md` (commit ?).

- Gold set: `data/v1.2/probe.jsonl`, 180 items, sha256 `8b73204e6eb5c5c1...`
- Items per task: gate 100 (14 ambiguous), label 80 (8 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R13 Processor, NVIDIA L4
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, nano v1.2 Q8_0 cpu | 90-95 % | 85.0 % of 60 answered (coverage 69.8 % of 86 clear) | below the 90%-95% band |
| Accuracy on answered gate questions, mini v1.2 Q8_0 cpu | 90-95 % | 85.3 % of 75 answered (coverage 87.2 % of 86 clear) | below the 90%-95% band |
| Abstain rate (gate), nano v1.2 Q8_0 cpu | no number set; read with accuracy | 30.0 % overall; 28.6 % of designed-ambiguous items; precision 13.3 % | reported (no target to judge against) |
| Abstain rate (gate), mini v1.2 Q8_0 cpu | no number set; read with accuracy | 15.0 % overall; 28.6 % of designed-ambiguous items; precision 26.7 % | reported (no target to judge against) |
| Calibration (gate), nano v1.2 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.062, Brier 0.301 | ECE above 0.05; ~0.9-confidence answers right 89 % (within 5 points) |
| Calibration (gate), mini v1.2 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.049, Brier 0.198 | ECE within 0.05; ~0.9-confidence answers right 100 % (off by more than 5 points) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R13 Processor) | < 1 s per decision, any machine | p50 252 ms, p95 829 ms | meets (<1 s) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R13 Processor) | < 1 s per decision, any machine | p50 631 ms, p95 2075 ms | misses (>=1 s) |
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
| nano v1.2 Q8_0 cpu | trained | 0.63 | 75.6 % | 85.0 % | 69.8 % | 30.0 % | 28.6 % | 13.3 % | 0.062 | 0.301 | 0.090 | 388 ms | 906 ms |
| mini v1.2 Q8_0 cpu | trained | 0.52 | 80.2 % | 85.3 % | 87.2 % | 15.0 % | 28.6 % | 26.7 % | 0.049 | 0.198 | 0.052 | 1014 ms | 2266 ms |

### label (72 clear + 8 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano v1.2 Q8_0 cpu | trained | 1.00 | 75.0 % | n/a | 0.0 % | 100.0 % | 100.0 % | 10.0 % | 0.113 | 0.359 | 0.065 | 188 ms | 271 ms |
| mini v1.2 Q8_0 cpu | trained | 1.00 | 77.8 % | 86.4 % | 30.6 % | 72.5 % | 100.0 % | 13.8 % | 0.140 | 0.350 | 0.101 | 473 ms | 682 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| nano v1.2 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R13 Processor) | 180 | 252 ms | 829 ms | 346 ms | 1029 ms | 0.7 s |
| mini v1.2 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R13 Processor) | 180 | 631 ms | 2075 ms | 870 ms | 2522 ms | 0.5 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / nano v1.2 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 75.6 % | 0.0 % |
| 0.50 | 100.0 % | 75.6 % | 0.0 % |
| 0.55 | 86.0 % | 78.4 % | 14.3 % |
| 0.60 | 70.9 % | 83.6 % | 21.4 % |
| 0.65 | 67.4 % | 87.9 % | 42.9 % |
| 0.70 | 62.8 % | 90.7 % | 50.0 % |
| 0.75 | 55.8 % | 89.6 % | 64.3 % |
| 0.80 | 51.2 % | 93.2 % | 92.9 % |
| 0.85 | 46.5 % | 92.5 % | 100.0 % |
| 0.90 | 31.4 % | 100.0 % | 100.0 % |
| 0.95 | 15.1 % | 100.0 % | 100.0 % |
| 0.99 | 2.3 % | 100.0 % | 100.0 % |

**gate / mini v1.2 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 80.2 % | 0.0 % |
| 0.50 | 100.0 % | 80.2 % | 0.0 % |
| 0.55 | 75.6 % | 92.3 % | 64.3 % |
| 0.60 | 72.1 % | 95.2 % | 85.7 % |
| 0.65 | 70.9 % | 95.1 % | 85.7 % |
| 0.70 | 67.4 % | 98.3 % | 85.7 % |
| 0.75 | 67.4 % | 98.3 % | 92.9 % |
| 0.80 | 66.3 % | 98.2 % | 92.9 % |
| 0.85 | 64.0 % | 98.2 % | 100.0 % |
| 0.90 | 60.5 % | 98.1 % | 100.0 % |
| 0.95 | 58.1 % | 98.0 % | 100.0 % |
| 0.99 | 19.8 % | 100.0 % | 100.0 % |

**label / nano v1.2 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 75.0 % | 0.0 % |
| 0.50 | 97.2 % | 75.7 % | 25.0 % |
| 0.55 | 90.3 % | 80.0 % | 25.0 % |
| 0.60 | 86.1 % | 82.3 % | 50.0 % |
| 0.65 | 80.6 % | 84.5 % | 62.5 % |
| 0.70 | 76.4 % | 89.1 % | 62.5 % |
| 0.75 | 68.1 % | 89.8 % | 62.5 % |
| 0.80 | 63.9 % | 91.3 % | 62.5 % |
| 0.85 | 54.2 % | 97.4 % | 100.0 % |
| 0.90 | 45.8 % | 100.0 % | 100.0 % |
| 0.95 | 38.9 % | 100.0 % | 100.0 % |
| 0.99 | 22.2 % | 100.0 % | 100.0 % |

**label / mini v1.2 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 77.8 % | 0.0 % |
| 0.50 | 97.2 % | 77.1 % | 37.5 % |
| 0.55 | 93.1 % | 79.1 % | 37.5 % |
| 0.60 | 90.3 % | 81.5 % | 37.5 % |
| 0.65 | 88.9 % | 82.8 % | 37.5 % |
| 0.70 | 84.7 % | 83.6 % | 37.5 % |
| 0.75 | 83.3 % | 83.3 % | 37.5 % |
| 0.80 | 79.2 % | 84.2 % | 62.5 % |
| 0.85 | 72.2 % | 88.5 % | 75.0 % |
| 0.90 | 59.7 % | 93.0 % | 75.0 % |
| 0.95 | 55.6 % | 92.5 % | 87.5 % |
| 0.99 | 45.8 % | 90.9 % | 100.0 % |

## Reliability (10 equal-width confidence bins, clear items)

**gate / nano v1.2 Q8_0 cpu** (ECE 0.062)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 25 | 0.556 | 0.560 |
| 0.6-0.7 | 7 | 0.659 | 0.286 |
| 0.7-0.8 | 10 | 0.752 | 0.800 |
| 0.8-0.9 | 17 | 0.869 | 0.824 |
| 0.9-1.0 | 27 | 0.950 | 1.000 |

**gate / mini v1.2 Q8_0 cpu** (ECE 0.049)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 24 | 0.526 | 0.417 |
| 0.6-0.7 | 4 | 0.662 | 0.500 |
| 0.7-0.8 | 1 | 0.783 | 1.000 |
| 0.8-0.9 | 5 | 0.854 | 1.000 |
| 0.9-1.0 | 52 | 0.981 | 0.981 |

**label / nano v1.2 Q8_0 cpu** (ECE 0.113)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 2 | 0.457 | 0.500 |
| 0.5-0.6 | 8 | 0.537 | 0.250 |
| 0.6-0.7 | 7 | 0.649 | 0.286 |
| 0.7-0.8 | 9 | 0.742 | 0.778 |
| 0.8-0.9 | 13 | 0.857 | 0.692 |
| 0.9-1.0 | 33 | 0.977 | 1.000 |

**label / mini v1.2 Q8_0 cpu** (ECE 0.140)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 1 | 0.350 | 1.000 |
| 0.4-0.5 | 1 | 0.464 | 1.000 |
| 0.5-0.6 | 5 | 0.544 | 0.200 |
| 0.6-0.7 | 4 | 0.663 | 0.500 |
| 0.7-0.8 | 4 | 0.767 | 0.750 |
| 0.8-0.9 | 14 | 0.851 | 0.571 |
| 0.9-1.0 | 43 | 0.989 | 0.930 |

## Input length buckets (tokens of the caller's text)

**gate / nano v1.2 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 31 | 78.3 % | 100.0 % | 69.6 % | 213 ms | 268 ms |
| 129-256 | 31 | 69.0 % | 76.2 % | 72.4 % | 337 ms | 558 ms |
| 257-512 | 38 | 79.4 % | 82.6 % | 67.6 % | 727 ms | 983 ms |

**gate / mini v1.2 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 31 | 82.6 % | 85.7 % | 91.3 % | 551 ms | 689 ms |
| 129-256 | 31 | 75.9 % | 79.2 % | 82.8 % | 879 ms | 1388 ms |
| 257-512 | 38 | 82.4 % | 90.0 % | 88.2 % | 1813 ms | 2463 ms |

**label / nano v1.2 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 75.0 % | n/a | 0.0 % | 188 ms | 271 ms |

**label / mini v1.2 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 80 | 77.8 % | 86.4 % | 30.6 % | 473 ms | 682 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
