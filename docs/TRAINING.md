# Training the Ojas gate

> **From v1.3, every Ojas model is trained with [Soup](https://github.com/MakazhanAlpamys/Soup)
> (`soup train`), and nothing else** (Logan, 2026-12-01). The pipeline is in
> [scripts/soup/README.md](../scripts/soup/README.md). `scripts/train/train_gate.py`, described below,
> trained v1 to v1.2.1. It refuses to run unless `OJAS_LEGACY_TRAINER=1` is set, and is kept only to
> reproduce those releases. Its calibration and model-writing code still runs: `scripts/soup/finalize.py`
> calls `train_gate.finalize` on the model Soup trained.

Workstream C of v0.1 (docs/V01_CONTRACT.md). Code: `scripts/train/`. Tests: `tests/test_c_train.py`,
`tests/test_c_mlx_smoke.py`.

## What gets trained

One model per size is trained on all three tasks at once: the yes/no `gate`, and the `change-type` and
`risk-level` label packs. It is a full fine-tune (every weight) of

| name | base | params |
|---|---|---|
| `ojas-gate-nano` | `HuggingFaceTB/SmolLM2-135M-Instruct` | 134.5M |
| `ojas-gate-mini` | `HuggingFaceTB/SmolLM2-360M-Instruct` | 361.8M |

## Method

**Same prompt, same truncation, same scoring as serving.** Every row is cut with the engine's own input
guard (`ojas.engine.fit_input`, 512 tokens of caller text by default, matching docs/INPUT_SIZE.md),
prompted with `ojas.prompt.build_prompt(text, options, pack)` (pack = `None` for the gate, the task
name for packs, as `Engine.gate` / `Engine.label(pack=)` do), and each option is the token ids of
`ojas.prompt.continuation(option)`, split from the prompt by the MLX backend's own `_split`. An option's
score is the **sum** of its continuation token log-probs, which is the engine's scoring for the gate
and the built-in packs (`scoring="auto"`). `train_gate.py --stage finalize` reloads the saved model
through `ojas.engine.Engine` and fails if the engine's scores differ from training's by more than 1e-2
(the pilot measured a difference below 1e-4).

**Batched scoring with gradients** (`tscore.py`). Stage 1 runs B prompts, left-padded to one length,
through the model with a boolean mask (real tokens never see pads). RoPE is relative, so padding does not
change real tokens. Every prompt ends at the same position, so one vocabulary projection gives each
option's first-token log-prob. Stage 2 runs each option's remaining continuation tokens against its
row's stage-1 keys and values, gathered per option so gradients reach the prompt. This is the engine's
KV-cache scoring with gradients added. A prompt is evaluated once per row, not once per option, which
matters for the 9-label pack. The forward is written over mlx_lm's own Llama modules (projections, RoPE,
norms, MLP). Only the mask and key/value plumbing are new. Each layer can be wrapped in `mx.checkpoint`
(`--grad-checkpoint`, on by default).

**Loss.** Softmax over a row's option scores, then cross-entropy against the target: one-hot on the
answer, or **uniform over the options for `Ambiguous Input`**. The model therefore learns to spread
its probability when an item has no answer, and the abstain threshold catches it. The loss is a mean
over rows. Mixed tasks share batches.

**Optimiser.** AdamW (weight decay 0.01), linear warmup from 1 % of lr, cosine decay to 10 % of lr,
global grad-norm clip 1.0, gradient accumulation over `--accum` micro-batches (weighted by rows).
Micro-batches hold at most `--batch` rows and `--max-batch-tokens` padded prompt tokens. Rows are
shuffled per epoch (seeded) and length-sorted within windows of 50 batches, so batches pad little.

**Validation and early stopping.** Every `--eval-every` updates (and at the start, so the base model is
the floor) the val option-NLL (the training loss on val) is computed. The best weights are kept in
`<work>/best/`. Training stops after `--patience` evals with no gain above `--min-delta`, or at the end
of `--epochs`.

**Determinism and resume.** The seed fixes the data order. There is no dropout in SmolLM2. GPU
float reductions are not bitwise reproducible, so two runs from scratch match exactly at update 1 and
then drift slightly (pilot, bf16: update-10 loss 1.025 vs 0.959). A resumed run reproduces the
checkpointed run exactly: in the pilot the update after resuming had loss 0.60467 and grad-norm 8.125,
identical to the run that was killed. A checkpoint
(`<work>/ckpt/`: weights, AdamW state, data position, best-so-far, history) is written atomically
every `--ckpt-every` updates and at every eval. `--resume` continues from it at the same micro-batch.
Tokenised splits are cached in `<work>/enc/`, keyed by file hash, input limit and base.

**Calibration and threshold (val only; test is never read).**
1. Per-task temperature T: minimise the option NLL of the gold option over the task's clear val items.
   A task with fewer than `--temp-min-n` (20) clear val items uses one global T.
2. Threshold sweep per task: every distinct top probability on val is a candidate (answer when
   conf >= t, as `ojas.core.decide` does). Metrics are `ojas.eval.metrics.selective` (workstream D's
   definitions: accuracy over answered *clear* items, coverage = answered / clear, ambiguous abstain
   recall), plus a strict accuracy that counts an answered ambiguous item as wrong. The chosen threshold
   is the one with the **most coverage whose answered-accuracy >= 0.92** (`--target-acc`, and
   `--pack-target-acc` for packs). It is moved to the midpoint of the gap below the last answered val
   item. If no threshold reaches the target, the best-accuracy one is kept and `met` is false.
3. The sweep runs twice: on raw scores (what the engine does today), giving ojas.json `threshold`, and
   on temperature-scaled scores, giving `threshold_calibrated`. The full risk-coverage tables are in
   `calibration.json`.

## Output

`models/<name>/` (gitignored), readable by `mlx_lm.load` and `ojas.engine.Engine`:

| file | what |
|---|---|
| `config.json`, `tokenizer*.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json`, `generation_config.json` | copied from the base model |
| `model.safetensors` | best weights (float32) |
| `ojas.json` | `name`, `base`, `threshold` ({gate, change-type, risk-level}, raw scores), `threshold_calibrated`, `temperature` ({task: T}), `scoring: "sum"`, `max_input_tokens: 512`, `packs`, `trained_on` (paths, sha256, rows, updates), `license`, `metrics` (val NLL, per-task threshold row, ECE before/after T, `engine_score_maxdiff`), `hyperparameters` |
| `LICENSE`, `NOTICE` | Apache-2.0 (SmolLM2's licence) and what we changed. The weights are a derivative of SmolLM2, so they stay Apache-2.0. Code, data and ojas.json are CC0. |
| `calibration.json` | temperature fit details and the full val risk-coverage tables |
| `train_log.jsonl` | every update (loss, grad norm, s, tokens, peak GB) and every eval |

Checkpoints, logs and the token cache stay in `models/.runs/<name>/`.

### What the engine must change to apply calibration (follow-up for workstream E)

The engine does not read `temperature` today. ojas.json `threshold` is therefore tuned on **raw** scores
and is correct for the current engine as is. To turn calibration on, `Engine._score` (or `_decide`)
should divide each option score by `config["temperature"][task]` before the softmax. `task` is `"gate"`
for `gate()`, or the pack name for `label(pack=)`; caller labels are untouched, since no model is
trained on them. The engine should then use `config["threshold_calibrated"]` in place of
`config["threshold"]`.
For the gate the two give identical decisions (T is monotonic on a 2-way softmax), and only the
reported confidence changes, becoming better calibrated. For packs the answered set can differ
slightly.

## Running it

Mac (nano only, 8 GB RAM; the pilot):

```
cd <worktree>
PYTHONPATH=src perl -e 'alarm shift; exec @ARGV' 900 ~/Projects/ojas/.venv/bin/python \
  scripts/train/train_gate.py --data data/pilot-v1 --size nano --name ojas-gate-nano-pilot \
  --out ~/Projects/ojas/models/ojas-gate-nano-pilot --work ~/Projects/ojas/models/.runs/ojas-gate-nano-pilot \
  --dtype bfloat16 --cache-limit-gb 0.5 --batch 2 --max-batch-tokens 1200 --accum 4 --epochs 2 \
  --eval-every 4 --ckpt-every 4 --warmup 4 --temp-min-n 5 --verify-n 8 > /tmp/pilot.log 2>&1
```

Box (T4, full data; only when the orchestrator says the GPU is free):

```
# from the Mac: send the code and the data
cd ~/Projects/ojas/.claude/worktrees/ws-c
rsync -az -e "ssh -i ~/.ssh/ojas-ec2" --exclude .venv --exclude .git --exclude data ./ ubuntu@$(~/Projects/ojas/bin/ojas-box ip):ws-c/
# on the box (data/v1 is ~/ojas-data/v1; read-only use)
ssh -i ~/.ssh/ojas-ec2 ubuntu@$(~/Projects/ojas/bin/ojas-box ip)
cd ~/ws-c && source ~/ojas/.venv/bin/activate
systemd-run --user --unit=ojas-train-nano -p RuntimeMaxSec=6h --working-directory=$HOME/ws-c \
  -E PYTHONPATH=src -E LD_LIBRARY_PATH="$LD_LIBRARY_PATH" -E PATH="$PATH" \
  bash -c 'python scripts/train/train_gate.py --data ~/ojas-data/v1 --size nano --resume 2>&1 | head -c 50m > ~/ws-c/train-nano.log'
# after nano finishes:
systemd-run --user --unit=ojas-train-mini -p RuntimeMaxSec=10h --working-directory=$HOME/ws-c \
  -E PYTHONPATH=src -E LD_LIBRARY_PATH="$LD_LIBRARY_PATH" -E PATH="$PATH" \
  bash -c 'python scripts/train/train_gate.py --data ~/ojas-data/v1 --size mini --epochs 2 --batch 4 --max-batch-tokens 2048 --accum 4 --resume 2>&1 | head -c 50m > ~/ws-c/train-mini.log'
```

Follow with `tail -f ~/ws-c/train-nano.log`. If the box powers off (4 h after boot, and at 02:00
Chicago), start it again and run the same command: `--resume` picks up from the last checkpoint (at most
`--ckpt-every` = 200 updates are lost). Run one size at a time, because both share the T4. Copy the
result back with
`rsync -az -e "ssh -i ~/.ssh/ojas-ec2" ubuntu@$(~/Projects/ojas/bin/ojas-box ip):ws-c/models/ojas-gate-nano/ ~/Projects/ojas/models/ojas-gate-nano/`.

Defaults (full data): lr 5e-5, 3 epochs, batch 8 rows / 4096 prompt tokens, accum 2 (~16 rows per
update), warmup 100, eval every 400 updates (val is ~1.8k rows, about 15 % of the train cost per eval), checkpoint every 200, patience 5, float32, grad checkpointing on.
On the T4, a ~30-update probe with `--no-grad-checkpoint --max-updates 30` tells whether there is enough
memory to skip recomputation, which is about 25 % faster.

## Pilot results (2026-11-19, Mac, nano)

Data `pilot-v1`: 129 train rows (98 gate yes/no, 17 gate Ambiguous Input, 9 change-type, 5 risk-level),
8 val rows (gate only, no ambiguous), 7 test rows (not read). This is far too little to learn from. The
pilot proves the loop works, not that the model is good.

Command: the Mac pilot command above. A first attempt in float32 with batch 4 peaked at
4.25 GB, pushed the shared 8 GB Mac into swap (26 to 88 s per update) and was stopped.

| | |
|---|---|
| updates | 34 (2 epochs, 8 rows per update) |
| train loss | 1.09 (update 1), spiking to 3.2 at update 4 (grad-norm up to 69 before clipping), 0.57 to 0.59 at updates 30 to 34 |
| val option-NLL | 0.916 at the start, 0.687 best (update 24), 0.703 at the end |
| val accuracy | 0.50 at every eval (8 items; the run killed for the resume test reached 0.75 at update 12) |
| time per update (Mac A18 Pro, bf16, grad checkpointing) | 3.1 to 4.6 s, 640 to 870 prompt tokens/s |
| peak MLX memory | 2.06 GB |
| tokenising | 129 rows in 0.4 s (cached afterwards) |
| finalize | gate T = 1.026; raw threshold 0.5625 answers 2 of 8 val items, both right (coverage 0.25, target 0.92 met on 2 items, meaningless); ECE 0.056 to 0.054; packs have no val rows, so no pack thresholds (the engine falls back to 0.5) |
| serving check | `Engine(models/ojas-gate-nano-pilot)` scores of the 8 val rows equal the training scores to 2.3e-5 |
| reload | `mlx_lm.load` and `Engine.gate` / `Engine.label(pack="change-type")` load and run the saved directory |

Memory test before the pilot (float32, 4 rows x 468 tokens, one forward and backward, no optimiser):
1.97 GB and 3.7 s with gradient checkpointing, against 4.76 GB and 75 s without (swapping).

### Projection for the full data on the T4 (an estimate, not measured)

Pilot rows average 390 prompt tokens. 25k to 40k rows over 3 epochs is 29M to 47M tokens. With
checkpointing, training costs about 1.08 GFLOP per token for nano and 2.9 GFLOP for mini. The Mac
reached about 0.85 TFLOPS. If MLX-CUDA on the T4 in float32 gets about 40 % of its 8.1 TFLOPS (about
3 TFLOPS):

| model | tokens/s | 25k rows x 3 epochs | 40k rows x 3 epochs | memory (estimate) |
|---|---|---|---|---|
| nano, batch 8 / 4096 tokens | ~2,800 | ~3 h | ~5 h | ~6 GB |
| mini, batch 4 / 2048 tokens, accum 4 | ~1,050 | ~8 h | ~13 h (use `--epochs 2`: ~8.5 h) | ~11 to 12 GB |

Add about 15 % for evals. Both runs outlast the box's 4-hour power-off, so they will need `--resume`
after each restart. Early stopping may end them sooner. Before committing to these times, run a
30-update probe on the box (`--max-updates 30 --work /tmp/probe --out /tmp/probe-model --stage train`)
and read `s` and `peak_gb` in its train_log.jsonl. Also try `--no-grad-checkpoint`, which is about 25 %
faster if memory allows.

