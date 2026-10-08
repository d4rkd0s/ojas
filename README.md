# Ojas

A small, open, local text model that always answers in two or three terse sentences.

Ojas (ओजस्) is the Sanskrit word for vigour and vital essence. The model is meant to carry that:
short, dense, useful, and light enough to run on an old Celeron laptop or a Raspberry Pi,
not just on Apple Silicon.

Status: research complete, nothing trained yet. See [PLAN.md](PLAN.md) and `docs/research/`.

## Goals
- Every answer is 2–3 sentences, at most ~60 tokens, no markdown.
- Three tiers: `ojas-nano` (135M, SSE-only Celerons), `ojas-mini` (360M), `ojas` (0.6–0.8B).
- `pip install ojas` then `ojas "your question"`. First run picks the right weights for your CPU.
- Trained only on data whose outputs may legally be released as CC0. No Claude or GPT outputs anywhere in the pipeline.

## Development
Python 3.12, MLX on the Mac for training, llama.cpp (GGUF) for inference everywhere.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ojas --help
```

## License
- Code: [0BSD](LICENSES/0BSD.txt) (SPDX `0BSD`).
- Datasets and model weights created by this project: [CC0-1.0](LICENSES/CC0-1.0.txt) (SPDX `CC0-1.0`).
- Fine-tuned weights that start from a third-party base model also carry that base model's license
  (SmolLM2 and Qwen3 are Apache-2.0); the upstream LICENSE and NOTICE ship alongside those weights.
- Third-party datasets keep their own licenses; see each dataset card.
