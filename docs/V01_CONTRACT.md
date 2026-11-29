# Ojas v0.1 build contract

Shared rules for the parallel workstreams that build v0.1 (docs/MISSION.md roadmap steps 1–6).
Written by the orchestrator on 2026-11-18. Every worker and verifier reads this first.

## Shared code (already on main; change only by asking the orchestrator)
- `src/ojas/core.py`: `Decision`, `Backend` protocol (`continuation_logprobs(prefix, continuations)`,
  `count_tokens(text)`), `decide(options, scores, threshold)`, `AMBIGUOUS = "Ambiguous Input"`.
- `src/ojas/prompt.py`: `build_prompt(text, options, pack)`, `continuation(option)`, `GATE_OPTIONS`.
  The one prompt format for training and serving (ChatML, option scored as `option<|im_end|>`).

## File ownership (only touch your own; anything else, report it instead)
| WS | Owns |
|---|---|
| A input size | `scripts/input_size/`, `docs/INPUT_SIZE.md` |
| B gate data | `scripts/data/`, `docs/DATASET.md`, data on the box under `~/ojas-data/` |
| C train | `scripts/train/`, `docs/TRAINING.md` |
| D eval | `src/ojas/eval/`, `scripts/eval/`, `Makefile` target `eval`, `docs/EVAL.md` |
| E labels + engine | `src/ojas/engine.py`, `src/ojas/packs/` (pack JSON), `src/ojas/backends/__init__.py`, `src/ojas/backends/mlx_backend.py` |
| F ship | `src/ojas/cli.py`, `src/ojas/api.py`, `src/ojas/mcp_server.py`, `src/ojas/backends/llamacpp_backend.py`, `scripts/export/`, `docs/USAGE.md` |
| all | own tests under `tests/test_<ws>_*.py`; `pyproject.toml` only by adding optional-dependency groups |

## Interfaces
- **Engine (E):** `ojas.engine.Engine(model: str | Path | None = None, backend: str = "auto")`
  with `.gate(text, threshold=None) -> Decision`, `.label(text, labels=None, pack=None,
  threshold=None) -> Decision`, `.score(text, options, pack=None) -> list[float]`.
  `backend="auto"` picks MLX on Apple Silicon, llama.cpp elsewhere.
  `ojas.backends.load(model_dir, backend)` returns a `Backend`.
- **API (F):** `ojas.gate(text, **kw)` and `ojas.label(text, labels=None, pack=None, **kw)` in
  `ojas/api.py`, re-exported from `ojas/__init__.py` lazily (importing `ojas` must not import MLX).
- **CLI (F):** `ojas gate "<text>"`, `ojas label --pack change-type "<text>"`,
  `ojas label --labels bug,feature,docs "<text>"`; text from stdin when `-`; `--json` for machine
  output; human output `yes 0.94` or `Ambiguous Input (yes 0.52, no 0.48)`. Exit code 0 on a
  decision, 3 on Ambiguous Input, 2 on usage errors.
- **MCP (F):** stdio server `ojas mcp` with tools `gate` and `label`; returns the Decision dict.

## Models
- Model dir = Hugging Face layout that `mlx_lm.load` reads (config.json, tokenizer, safetensors)
  plus `ojas.json`: `{"name", "base", "threshold", "packs", "trained_on", "license"}`.
  GGUF files sit beside it: `<name>-Q8_0.gguf`, `<name>-Q4_0.gguf`.
- Lookup order: explicit path, `$OJAS_MODEL`, `$OJAS_HOME/models/<name>`
  (default `~/.cache/ojas/models`), then the repo's `models/`, then (v1.1) download of a released
  name into `$OJAS_HOME/models` (`src/ojas/download.py`, manifest `src/ojas/models.json`).
- Names: `ojas-gate-nano` (SmolLM2-135M-Instruct base), `ojas-gate-mini` (SmolLM2-360M-Instruct).
  Until C ships, use the base instruct models from the Hugging Face cache for development.
- Built-in packs (E defines labels and short descriptions in `src/ojas/packs/*.json`):
  `change-type`: feature, bugfix, refactor, docs, test, build, chore, perf, security.
  `risk-level`: low, medium, high.
  B generates training items for both packs; C trains one model on gate + packs together.

## Data (B)
JSONL on the box at `~/ojas-data/v1/`, copied to the Mac at `data/v1/` (gitignored). One row:
`{"id", "task": "gate"|"change-type"|"risk-level", "text", "options", "answer",
"ambiguous": bool, "teachers": {"name": answer}, "agree": float, "kind", "source"}`.
Splits `train`, `val`, `test`; `test` is never trained on or used to tune anything. Ambiguous items
carry `"answer": "Ambiguous Input"`.

## Compute and process rules
- Heavy compute only on the EC2 box (`bin/ojas-box`). The orchestrator starts and stops it; do not
  stop it yourself. If you find it stopped (it powers off 4 h after boot and at 02:00 Chicago),
  run `bin/ojas-box start` and carry on. Long box jobs must be resumable.
- On the box, work in `~/ws-<letter>/` (rsync your worktree there with
  `rsync -az -e "ssh -i ~/.ssh/ojas-ec2" --exclude .venv --exclude .git ./ ubuntu@$(bin/ojas-box ip):ws-<letter>/`).
  Do not use `bin/ojas-box push` (it writes `~/ojas`, which other workers share). The shared MLX CUDA
  venv is `~/ojas/.venv` (source its activate for LD_LIBRARY_PATH); put vLLM or other heavy stacks
  in their own venv. Run box jobs as `systemd-run --user --unit=ojas-<role>` or under `timeout`,
  logs capped (`| head -c 50m`), and say in your handoff what you left running (should be nothing).
- On the Mac (8 GB RAM, shared): only 135M/360M models, one at a time, never a teacher model.
  Every process has a hard limit (`perl -e 'alarm shift; exec @ARGV' 600 cmd`), capped output,
  and is gone before you finish. Mac Python: `~/Projects/ojas/.venv/bin/python` with
  `PYTHONPATH=src` from your worktree.
- Licence: CC0-1.0 on everything. No Claude or GPT outputs in data, and never as a judge or labeler.
  Open teachers only (Qwen, gpt-oss, DeepSeek, OLMo, Granite).

## Git
One branch and worktree per workstream: `git -C ~/Projects/ojas worktree add .claude/worktrees/ws-<letter> -b ws-<letter> main`.
Commit there; do not push, merge or delete it. The orchestrator merges after the verifier passes.
Tests: `PYTHONPATH=src ~/Projects/ojas/.venv/bin/python -m pytest -q` must pass in your worktree.
