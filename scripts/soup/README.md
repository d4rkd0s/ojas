# Training Ojas with Soup

From v1.3, every Ojas model is trained with [Soup](https://github.com/MakazhanAlpamys/Soup)
(`soup train`) and nothing else. Soup is Apache-2.0, pinned here at **0.78.1**.

Soup's layer streaming is the reason to use it for bigger models. The frozen base model stays in host
RAM (or on NVMe), and one decoder layer at a time is copied into GPU memory, so peak VRAM is about one
layer plus the LoRA adapters. Soup reports an 8B model training in about 3.3 GB of VRAM. Each step
reads every layer twice (forward pass, then again in the backward pass), so streaming buys capacity,
not speed.

## The pipeline

| Step | Tool | What it does |
|---|---|---|
| 1. Pairs | `scripts/soup/make_data.py` | Ojas rows to Soup preference pairs, with the engine's exact prompt |
| 2. Train | `soup train --config scripts/soup/configs/<size>.yaml --yes` | ORPO with LoRA; layer streaming on CUDA |
| 3. Finalize | `scripts/soup/finalize.py` | fuse each checkpoint, keep the most accurate on Ojas val, calibrate, write the model dir |
| 4. Evaluate and release | `scripts/eval/run_eval.py`, `scripts/eval/release_gate.py`, `scripts/release/build_assets.py` | unchanged |

**Objective.** Ojas scores the answer options and trains on cross-entropy over them. Soup's closest
task is a preference loss. `orpo` is the default: the likelihood of the right option plus a push away
from each wrong option, with no reference model, and layer streaming supports it. Each clear row
becomes one pair per wrong option. Each Ambiguous Input row becomes every ordered pair of its options,
so the contrasts cancel and the model learns to stay unsure, as the uniform target did before.

**Prompt.** The pairs carry the engine's own system and user turns (`ojas.prompt`).
`make_data.py --check-tokenizer <base>` proves the base model's chat template renders exactly the text
the engine scores, and stops if it does not. The engine's prompt is ChatML, so a base model must use
a ChatML template. These pass: SmolLM2 (135M, 360M, 1.7B), Qwen2.5-7B-Instruct.

**What Ojas still decides.** Picking the checkpoint (best clear-item accuracy on Ojas val), per-task
temperature, thresholds, `ojas.json` and the engine self-check are the same code that shipped v1.2.1
(`train_gate.finalize`). The release gate compares at matched coverage, as before.

## Configs

| Config | Base | Where | Streaming |
|---|---|---|---|
| `smoke-mac.yaml` | SmolLM2-135M-Instruct | Apple Silicon, MLX backend | no (CUDA only) |
| `large-1.7b.yaml` | SmolLM2-1.7B-Instruct | CUDA box | yes |
| `xl-7b.yaml` | Qwen2.5-7B-Instruct (Apache-2.0) | CUDA box | yes |

All set `quantization: none`. Soup defaults to 4-bit, and Ojas trains against the same bf16 base the
merged model is built from. Layer streaming runs as one process, with batch 1 plus gradient
accumulation.

## Running it

On the Mac (free; proves the pipeline, not a release model):

```sh
.venv-soup/bin/pip install "soup-cli[mlx]==0.78.1"          # once, in its own venv
.venv/bin/python scripts/soup/make_data.py --data data/v1.2.1 --out data/soup-smoke --limit 400 \
    --check-tokenizer HuggingFaceTB/SmolLM2-135M-Instruct
.venv-soup/bin/soup train --config scripts/soup/configs/smoke-mac.yaml --yes
.venv/bin/python scripts/soup/finalize.py --run models/.soup/smoke-mac --data data/v1.2.1 \
    --config scripts/soup/configs/smoke-mac.yaml --name ojas-gate-smoke --out models/.soup/smoke-mac-model
```

On the GPU box: `ops/box/install-soup.sh` once (venv `~/ojas-soup`, checks CUDA). Then:

1. Point `data/current` at the dataset.
2. Run `soup train --config scripts/soup/configs/large-1.7b.yaml --yes`.
3. Run `finalize.py --merge-backend transformers`.

Run the whole chain through `bin/ojas-box queue`, so it goes on to the eval and report without the
session and powers off when done.

## Verified (2026-12-01, Mac)

The smoke config trained 152 steps (loss 2.50 to 1.62). `finalize.py` then:

- fused 4 checkpoints with `soup merge` and chose step 150 by val accuracy;
- calibrated and wrote the model;
- passed the engine self-check (max score difference 4.2e-05).

`ojas gate --model` then loaded the model and answered. Both CUDA configs pass `soup train --dry-run`.
The SmolLM2-1.7B and Qwen2.5-7B templates match the engine prompt.

**Not yet run on a GPU.** Layer streaming, the CUDA merge and model quality are untested until the
first box run (no training before January 2027).

## Upgrading Soup

Soup ships often. Change the pin only on purpose:

1. Re-vet the release (changelog, maintainers, dependencies).
2. Re-run the Mac smoke test.
3. Bump `SOUP_VERSION` in `ops/box/install-soup.sh`, together with this file.
