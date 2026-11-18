<p align="center">
  <img src="assets/ojas-logo.svg" width="440" alt="ओजस् — Ojas, in gold Devanagari">
</p>

<h1 align="center">Ojas</h1>

<p align="center"><b>Ojas gives any program or agent a fast, honest yes, no, or label, with its confidence, on any machine, free forever.</b></p>


Ojas is a small local **decision engine**,
inspired by Jev: it never writes prose. Give it a packed technical question and it answers yes or no,
or picks a label, with a probability. When it isn't sure it says **Ambiguous Input** instead of guessing.
It is meant to answer in under a second on anything from Apple Silicon to an old Celeron laptop.

Status: first models trained, decision engine in design. See [docs/MISSION.md](docs/MISSION.md) for the
mission and roadmap, [PLAN.md](PLAN.md) for decisions and test results, `docs/research/` for background.

## The name

**Ojas** (ओजस्, *ojas*) is Sanskrit for vigour, strength and radiance. In Ayurveda it is the
**vital golden essence of life**: the finest essence distilled from all of the body's tissues, said to
dwell in the heart. The Charaka Samhita describes it as the colour of ghee, golden, with the taste of
honey. When ojas is full, life is strong, protected and luminous; when it is spent, life weakens.

The project carries that intent. Ojas is meant to be a small golden essence that **augments and expands
life**: it takes the many small decisions off people and machines, quickly, honestly and for free, so
their energy goes to what matters.

## What it decides
- **Yes/no gates** (primary): "Does this diff change a public API?" -> `yes 0.94`
- **Labels** (secondary): built-in packs or your own label list -> `refactor 0.81`
- **Ambiguous Input**: abstains when confidence is too low, so the caller thinks harder.

Called the same way by AI agents (MCP), developers (CLI), and scripts or CI (CLI or Python API).
Trained only on data whose answers may be released as CC0. No Claude or GPT outputs anywhere in training.

## Development
Python 3.12, MLX on the Mac for training, llama.cpp (GGUF) for inference everywhere.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ojas --help
```

## License
Everything in this project is dedicated to the public domain under [CC0-1.0](LICENSE)
(SPDX `CC0-1.0`): code, datasets, and model weights. No permission needed, no attribution
required, no strings. Use it for anything.

- Fine-tuned weights that start from a third-party base model also carry that base model's license
  (SmolLM2 and Qwen3 are Apache-2.0); the upstream LICENSE and NOTICE ship alongside those weights.
- Third-party datasets keep their own licenses; see each dataset card.
