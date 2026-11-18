# Ojas evaluation

> **FIXTURE RUN, NOT RESULTS.** This file was produced from a tiny hand-written code fixture (`tests/fixtures/`) to prove the eval pipeline runs end to end. None of its numbers say anything about Ojas's quality or speed. `make eval` on the v1 gold set replaces it.

Generated 2026-11-18 10:26 CST by `scripts/eval/run_eval.py --gold tests/fixtures/eval_gold_fixture.jsonl --fixture --sizes nano --out-md docs/EVAL.md --out-json data/eval/results.fixture.json` (commit c758c19).

- Gold set: `tests/fixtures/eval_gold_fixture.jsonl`, 17 items, sha256 `6bd54ab85b4313b9...`
- Items per task: gate 7 (2 ambiguous), change-type 4 (0 ambiguous), risk-level 3 (0 ambiguous), issue-kind 3 (0 ambiguous)
- Hosts: Darwin arm64, Apple A18 Pro
- Thresholds: each model's own (its `ojas.json`, tuned on validation data by workstream C; engine defaults for base models). Never tuned on this gold set.

Not measured in this run:

- [Darwin arm64] ojas-gate-nano: no trained model installed; trained rows not measured

## Release bar (MISSION.md targets, read together)

No trained model was measured, so this reads the **base models** only; it says nothing about whether v0.1 meets the bar.

| Target | MISSION.md | Measured | Verdict |
|---|---|---|---|
| Accuracy on answered gate questions, nano base zero-shot (mlx) | 90-95 % | 100.0 % of 2 answered (coverage 40.0 % of 5 clear) | above the band (good; check the set is not too easy) |
| Abstain rate (gate), nano base zero-shot (mlx) | no number set; read with accuracy | 42.9 % overall; 0.0 % of designed-ambiguous items; precision 0.0 % | reported (no target to judge against) |
| Calibration (gate), nano base zero-shot (mlx) | 0.9 confidence = right 9 in 10 | ECE 0.441, Brier 0.445 | ECE above 0.05; no answers near 0.9 confidence to check |
| Speed, MLX Mac GPU (Apple A18 Pro) [eval shim] | < 1 s per decision, any machine | p50 101 ms, p95 414 ms | meets (<1 s) |
| Speed on an SSE-only Celeron | < 1 s | only measured when a run on such a CPU is merged in (--merge) | open |
| Input size | measured safe maximum | not yet measured (docs/INPUT_SIZE.md missing) | see the length table below |
| Agreement with a Haiku-class baseline | read alongside accuracy | not measured: no API key | not measured |
| Ground truth | open teachers agree; never Claude/GPT | 17 gold items; mean teacher agreement n/a (no teacher fields); min teachers per item n/a | not a teacher-labelled set |
| Go public | gate meets the bar and the CLI works end to end | not a metric | owners' call on all rows above |

Verdict rules: accuracy band 90%-95% on clear items the model answered; speed uses p95 over every gold item; calibration reads ECE <= 0.05 and the accuracy of answers given with 0.85-0.95 confidence within 5 points of that confidence (MISSION.md gives no tolerance; these two cut-offs are the eval's reading).

## Side by side, per task

### gate (5 clear + 2 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano base zero-shot (mlx) | base | 0.70 | 40.0 % | 100.0 % | 40.0 % | 42.9 % | 0.0 % | 0.0 % | 0.441 | 0.445 | 0.287 | 80 ms | 98 ms |

### change-type (4 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano base zero-shot (mlx) | base | 0.50 | 25.0 % | 0.0 % | 50.0 % | 50.0 % | n/a | 0.0 % | 0.685 | 1.200 | 0.938 | 402 ms | 435 ms |

### risk-level (3 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano base zero-shot (mlx) | base | 0.50 | 66.7 % | 66.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.295 | 0.563 | 0.611 | 106 ms | 127 ms |

### issue-kind (3 clear + 0 ambiguous items)

| model | role | threshold | acc (no abstain) | acc answered | coverage | abstain (all) | ambiguous abstained | abstain precision | ECE | Brier | AURC | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano base zero-shot (mlx) | base | 0.50 | 66.7 % | 66.7 % | 100.0 % | 0.0 % | n/a | n/a | 0.330 | 0.548 | 0.111 | 101 ms | 102 ms |

## Latency per tier (every gold item, after one warm-up decision)

| model | tier | n | p50 | p95 | mean | max | load |
|---|---|---|---|---|---|---|---|
| nano base zero-shot (mlx) | MLX Mac GPU (Apple A18 Pro) [eval shim] | 17 | 101 ms | 414 ms | 166 ms | 440 ms | 0.3 s |

Latency is wall time of one full decision (input guard, prompt, option scoring) as the engine reports it in `Decision.ms`.

## Risk-coverage (accuracy when answering vs coverage, by threshold)

**gate / nano base zero-shot (mlx)**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 40.0 % | 0.0 % |
| 0.50 | 100.0 % | 40.0 % | 0.0 % |
| 0.55 | 80.0 % | 50.0 % | 0.0 % |
| 0.60 | 60.0 % | 66.7 % | 0.0 % |
| 0.65 | 40.0 % | 100.0 % | 0.0 % |
| 0.70 | 40.0 % | 100.0 % | 0.0 % |
| 0.75 | 40.0 % | 100.0 % | 0.0 % |
| 0.80 | 0.0 % | n/a | 50.0 % |
| 0.85 | 0.0 % | n/a | 100.0 % |
| 0.90 | 0.0 % | n/a | 100.0 % |
| 0.95 | 0.0 % | n/a | 100.0 % |
| 0.99 | 0.0 % | n/a | 100.0 % |

**change-type / nano base zero-shot (mlx)**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 25.0 % | n/a |
| 0.50 | 50.0 % | 0.0 % | n/a |
| 0.55 | 50.0 % | 0.0 % | n/a |
| 0.60 | 50.0 % | 0.0 % | n/a |
| 0.65 | 50.0 % | 0.0 % | n/a |
| 0.70 | 50.0 % | 0.0 % | n/a |
| 0.75 | 50.0 % | 0.0 % | n/a |
| 0.80 | 25.0 % | 0.0 % | n/a |
| 0.85 | 0.0 % | n/a | n/a |
| 0.90 | 0.0 % | n/a | n/a |
| 0.95 | 0.0 % | n/a | n/a |
| 0.99 | 0.0 % | n/a | n/a |

**risk-level / nano base zero-shot (mlx)**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 66.7 % | n/a |
| 0.50 | 100.0 % | 66.7 % | n/a |
| 0.55 | 100.0 % | 66.7 % | n/a |
| 0.60 | 100.0 % | 66.7 % | n/a |
| 0.65 | 66.7 % | 50.0 % | n/a |
| 0.70 | 66.7 % | 50.0 % | n/a |
| 0.75 | 33.3 % | 0.0 % | n/a |
| 0.80 | 0.0 % | n/a | n/a |
| 0.85 | 0.0 % | n/a | n/a |
| 0.90 | 0.0 % | n/a | n/a |
| 0.95 | 0.0 % | n/a | n/a |
| 0.99 | 0.0 % | n/a | n/a |

**issue-kind / nano base zero-shot (mlx)**

| threshold | coverage | acc answered | ambiguous abstained |
|---|---|---|---|
| 0.00 | 100.0 % | 66.7 % | n/a |
| 0.50 | 100.0 % | 66.7 % | n/a |
| 0.55 | 100.0 % | 66.7 % | n/a |
| 0.60 | 100.0 % | 66.7 % | n/a |
| 0.65 | 66.7 % | 100.0 % | n/a |
| 0.70 | 66.7 % | 100.0 % | n/a |
| 0.75 | 33.3 % | 100.0 % | n/a |
| 0.80 | 33.3 % | 100.0 % | n/a |
| 0.85 | 33.3 % | 100.0 % | n/a |
| 0.90 | 33.3 % | 100.0 % | n/a |
| 0.95 | 0.0 % | n/a | n/a |
| 0.99 | 0.0 % | n/a | n/a |

## Reliability (10 equal-width confidence bins, clear items)

**gate / nano base zero-shot (mlx)** (ECE 0.441)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.5-0.6 | 2 | 0.560 | 0.000 |
| 0.6-0.7 | 1 | 0.610 | 0.000 |
| 0.7-0.8 | 2 | 0.763 | 1.000 |

**change-type / nano base zero-shot (mlx)** (ECE 0.685)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.3-0.4 | 1 | 0.359 | 1.000 |
| 0.4-0.5 | 1 | 0.494 | 0.000 |
| 0.7-0.8 | 1 | 0.755 | 0.000 |
| 0.8-0.9 | 1 | 0.850 | 0.000 |

**risk-level / nano base zero-shot (mlx)** (ECE 0.295)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 1 | 0.600 | 1.000 |
| 0.7-0.8 | 2 | 0.742 | 0.500 |

**issue-kind / nano base zero-shot (mlx)** (ECE 0.330)

| confidence bin | n | mean confidence | accuracy |
|---|---|---|---|
| 0.6-0.7 | 1 | 0.631 | 0.000 |
| 0.7-0.8 | 1 | 0.736 | 1.000 |
| 0.9-1.0 | 1 | 0.905 | 1.000 |

## Input length buckets (tokens of the caller's text)

**gate / nano base zero-shot (mlx)**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 7 | 40.0 % | 100.0 % | 40.0 % | 80 ms | 98 ms |

**change-type / nano base zero-shot (mlx)**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 4 | 25.0 % | 0.0 % | 50.0 % | 402 ms | 435 ms |

**risk-level / nano base zero-shot (mlx)**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 66.7 % | 66.7 % | 100.0 % | 106 ms | 127 ms |

**issue-kind / nano base zero-shot (mlx)**

| tokens | n | acc (no abstain) | acc answered | coverage | p50 | p95 |
|---|---|---|---|---|---|---|
| 1-128 | 3 | 66.7 % | 66.7 % | 100.0 % | 101 ms | 102 ms |

## Definitions

- *Clear* items have a gold option; *ambiguous* items were built to have none (gold `Ambiguous Input`), so abstaining is right there.
- **acc answered**: correct / answered, clear items, at the model's threshold. **coverage**: answered / clear items. **abstain (all)**: abstentions / all items.
- **ambiguous abstained**: share of designed-ambiguous items the model abstained on. **abstain precision**: share of all abstentions that were on ambiguous items.
- **ECE**: 10 equal-width bins of top-option probability, weighted |accuracy - confidence|. **Brier**: mean of sum over options of (p - truth)^2. **AURC**: mean error rate over every coverage level when answering most-confident first (lower is better). All three use clear items and no threshold.
- The Haiku-class baseline, when measured, is scored against the same gold labels only; its answers are never used as labels, as a judge, or for tuning.
