# Ojas evaluation

> Quick sample: at most 100 items per task.

Generated 2026-11-26 22:31 UTC by `scripts/eval/run_eval.py --gold /home/ubuntu/ojas-data/v1.1/probe.jsonl --no-haiku --limit 100 --run 'label=nano v1.1 Q8_0 cpu,model=/home/ubuntu/ws-v11/models/ojas-gate-nano,backend=llamacpp,role=trained,size=nano' --run 'label=mini v1.1 Q8_0 cpu,model=/home/ubuntu/ws-v11/models/ojas-gate-mini,backend=llamacpp,role=trained,size=mini' --out-json data/eval/cpu.json --out-md data/eval/EVAL.cpu.md` (commit ?).

- Gold set: `/home/ubuntu/ojas-data/v1.1/probe.jsonl`, 100 items, sha256 `a994313fd70fe110...`
- Items per task: gate 100 (0 ambiguous)
- Hosts: Linux x86_64, AMD EPYC 7R32, NVIDIA A10G
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

## Release bar (MISSION.md targets, read together)

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, nano v1.1 Q8_0 cpu | 90-95 % | 92.5 % of 67 answered (coverage 67.0 % of 100 clear) | in band |
| Accuracy on answered gate questions, mini v1.1 Q8_0 cpu | 90-95 % | 89.0 % of 91 answered (coverage 91.0 % of 100 clear) | below the 90%-95% band |
| Abstain rate (gate), nano v1.1 Q8_0 cpu | no number set; read with accuracy | 33.0 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Abstain rate (gate), mini v1.1 Q8_0 cpu | no number set; read with accuracy | 9.0 % overall; n/a of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), nano v1.1 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.080, Brier 0.221 | ECE above 0.05; ~0.9-confidence answers right 96 % (off by more than 5 points) |
| Calibration (gate), mini v1.1 Q8_0 cpu | 0.9 confidence = right 9 in 10 | ECE 0.041, Brier 0.160 | ECE within 0.05; ~0.9-confidence answers right 100 % (off by more than 5 points) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 538 ms, p95 1225 ms | misses (>=1 s) |
| Speed, llama.cpp ? CPU (AMD EPYC 7R32) | < 1 s per decision, any machine | p50 1416 ms, p95 3115 ms | misses (>=1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | safe maximum in docs/INPUT_SIZE.md (workstream A) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 100 gold items; mean teacher agreement 1.00; min teachers per item n/a | teacher-agreed |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (100 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano v1.1 Q8_0 cpu | trained | 0.74 | 87.0 % | 92.5 % | 67.0 % | 33.0 % | n/a | 0.0 % | 0.080 | 0.221 | 0.046 | 538 ms | 1225 ms |
| mini v1.1 Q8_0 cpu | trained | 0.56 | 87.0 % | 89.0 % | 91.0 % | 9.0 % | n/a | 0.0 % | 0.041 | 0.160 | 0.022 | 1416 ms | 3115 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| nano v1.1 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 100 | 538 ms | 1225 ms | 668 ms | 1308 ms | 1.3 s |
| mini v1.1 Q8_0 cpu | llama.cpp ? CPU (AMD EPYC 7R32) | 100 | 1416 ms | 3115 ms | 1706 ms | 3324 ms | 0.6 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / nano v1.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 87.0 % | n/a |
| 0.50 | 100.0 % | 87.0 % | n/a |
| 0.55 | 88.0 % | 88.6 % | n/a |
| 0.60 | 79.0 % | 91.1 % | n/a |
| 0.65 | 76.0 % | 92.1 % | n/a |
| 0.70 | 70.0 % | 92.9 % | n/a |
| 0.75 | 64.0 % | 92.2 % | n/a |
| 0.80 | 56.0 % | 94.6 % | n/a |
| 0.85 | 50.0 % | 98.0 % | n/a |
| 0.90 | 37.0 % | 100.0 % | n/a |
| 0.95 | 24.0 % | 100.0 % | n/a |
| 0.99 | 7.0 % | 100.0 % | n/a |

**gate / mini v1.1 Q8_0 cpu**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 87.0 % | n/a |
| 0.50 | 100.0 % | 87.0 % | n/a |
| 0.55 | 93.0 % | 87.1 % | n/a |
| 0.60 | 88.0 % | 92.0 % | n/a |
| 0.65 | 83.0 % | 95.2 % | n/a |
| 0.70 | 80.0 % | 96.2 % | n/a |
| 0.75 | 76.0 % | 97.4 % | n/a |
| 0.80 | 75.0 % | 97.3 % | n/a |
| 0.85 | 68.0 % | 100.0 % | n/a |
| 0.90 | 59.0 % | 100.0 % | n/a |
| 0.95 | 48.0 % | 100.0 % | n/a |
| 0.99 | 15.0 % | 100.0 % | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / nano v1.1 Q8_0 cpu** (ECE 0.080)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 21 | 0.547 | 0.714 |
| 0.6-0.7 | 9 | 0.650 | 0.778 |
| 0.7-0.8 | 14 | 0.753 | 0.857 |
| 0.8-0.9 | 19 | 0.861 | 0.842 |
| 0.9-1.0 | 37 | 0.959 | 1.000 |

**gate / mini v1.1 Q8_0 cpu** (ECE 0.041)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 12 | 0.544 | 0.500 |
| 0.6-0.7 | 8 | 0.644 | 0.500 |
| 0.7-0.8 | 5 | 0.736 | 0.800 |
| 0.8-0.9 | 16 | 0.856 | 0.875 |
| 0.9-1.0 | 59 | 0.970 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / nano v1.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 17 | 76.5 % | 100.0 % | 41.2 % | 293 ms | 333 ms |
| 129-256 | 42 | 90.5 % | 92.6 % | 64.3 % | 477 ms | 696 ms |
| 257-512 | 41 | 87.8 % | 90.9 % | 80.5 % | 1057 ms | 1284 ms |

**gate / mini v1.1 Q8_0 cpu**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 17 | 70.6 % | 71.4 % | 82.4 % | 762 ms | 866 ms |
| 129-256 | 42 | 92.9 % | 94.9 % | 92.9 % | 1249 ms | 1755 ms |
| 257-512 | 41 | 87.8 % | 89.5 % | 92.7 % | 2682 ms | 3255 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
