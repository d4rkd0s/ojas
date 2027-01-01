<p align="center">
  <img src="https://raw.githubusercontent.com/d4rkd0s/ojas/main/assets/ojas-logo.svg" width="440" alt="ओजस्, Ojas, in gold Devanagari">
</p>

<h1 align="center">Ojas</h1>

<p align="center"><b>A fast, honest yes, no, or label, with its confidence, on any machine, free forever.</b></p>

<p align="center">
  <a href="https://github.com/d4rkd0s/ojas/blob/main/assets/ojas-intro.mp4"><img src="https://raw.githubusercontent.com/d4rkd0s/ojas/main/assets/ojas-intro.webp" width="720" alt="Ojas intro clip: the Sanskrit logo, what Ojas does, its three features, and how to try it"></a>
  <br><sub>Click the clip to watch it full size with sound (<a href="https://github.com/d4rkd0s/ojas/blob/main/assets/ojas-intro.mp4">ojas-intro.mp4</a>).</sub>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/d4rkd0s/ojas/main/docs/progress/progress-dark.svg">
    <img src="https://raw.githubusercontent.com/d4rkd0s/ojas/main/docs/progress/progress-light.svg" width="720" alt="How Ojas improved, version by version: mini's accuracy on every clear question rose from 50.6 % (untrained base) to 88.3 % (v1, 2026-11-20), then v1.1.0 (2026-11-29, +22.6 points on average) and v1.2.1 (2026-12-01, +5.9 points), reaching 84.8 to 96.7 % across the five fixed test sets">
  </picture>
  <br><sub>Every version on the same fixed test sets, with its date and its average gain. Numbers: <a href="https://github.com/d4rkd0s/ojas/blob/main/docs/progress/PROGRESS.md">docs/progress/PROGRESS.md</a>.</sub>
</p>

Ojas is a tiny AI that makes **one decision at a time**. Ask it a technical question, and it answers
**yes** or **no**, or picks a **label**, and tells you how sure it is. When it isn't sure, it says
**Ambiguous Input** instead of guessing. It runs on your own computer and never writes essays.

**Size: 362 million parameters** (fine-tuned from SmolLM2-360M). Download: **386 MB** on Windows, Linux and
Intel Macs (8-bit; a 229 MB 4-bit version is used on very old PCs), or **1.3 GB** on Apple Silicon (full
precision, 1.45 GB on disk).

> **Status: v1.2.1 released, on PyPI (`pip install "ojas[mlx]"` or `"ojas[cpu]"`). The mini model downloads on first use.** See [SETUP.md](https://github.com/d4rkd0s/ojas/blob/main/SETUP.md).

## What it does

| Ask | Ojas answers |
|---|---|
| `git diff \| ojas gate "Does this diff change a public API?"` (a diff that adds a parameter) | `yes 0.90` |
| `ojas gate "Does this migration rename a column?" < 0042.sql` | `yes 1.00` |
| `ojas gate "Is this migration safe to run during peak traffic?" < 0042.sql` | `Ambiguous Input (yes 0.49, no 0.51)` |
| `ojas label --labels "bug report,feature request,question" "Checkout button does nothing on Safari after the last update"` | `bug report 1.00` |
| `ojas label --pack change-type "Fix typo in the README install section"` | `docs 0.99` |

The number is the confidence, from 0 to 1. These are real answers from the mini model, v1.2.1.

## How fast is it?

<p align="center">
  <img src="https://raw.githubusercontent.com/d4rkd0s/ojas/main/assets/ojas-speed.svg" width="760" alt="Measured time per decision with the mini model for a short question: 0.07 seconds on an NVIDIA GPU, 0.12 seconds on an Apple Silicon Mac, 0.9 seconds on an everyday 4-core Intel or AMD computer, 3.9 seconds on an old pre-2011 PC without AVX.">
</p>

| Computer | Short question (~130 tokens) | Typical question (~400 tokens) |
|---|---|---|
| Gaming PC or cloud GPU (NVIDIA) | 0.07 s | 0.04 to 0.1 s |
| Apple Silicon Mac | 0.12 s | about 0.3 s |
| Everyday Intel or AMD computer, 4 cores | 0.9 s | about 2.6 s |
| Old PC, pre-2011, no AVX (Celeron-class) | 3.9 s | about 14 s |

Measured with the mini model on stand-in machines (see [docs/EVAL.md](https://github.com/d4rkd0s/ojas/blob/main/docs/EVAL.md) and
[docs/INPUT_SIZE.md](https://github.com/d4rkd0s/ojas/blob/main/docs/INPUT_SIZE.md)). Your speed will vary. Ojas reads up to about 470 tokens of
your text (roughly 350 words); longer input is trimmed. A speed update for CPUs is planned.

## Quick start

**The easy way: let your AI agent do it.** Paste this into Claude Code, Cursor or any coding agent:

```
clone d4rkd0s/ojas and read SETUP.md
```

**Or do it yourself** (Python 3.10 or newer):

```
python3 -m venv .venv && . .venv/bin/activate
pip install "ojas[mlx]"   # Apple Silicon Mac
pip install "ojas[cpu]"   # Windows, Linux or Intel Mac
ojas gate "Is the sky blue?"     # the first run downloads the model (390 MB, or 1.3 GB on a Mac)
```

## Use it

**From the terminal**

```
ojas gate "Does this change need a database migration? <paste the diff>"
git diff | ojas gate -                       # read the text from a pipe
ojas label --pack risk-level "<diff>"        # low, medium or high
ojas gate --json "..."                       # machine-readable output
```

Exit code **0** means it decided, **3** means Ambiguous Input. So in a script:
`if ojas gate "Is this safe to deploy? $(git diff)"; then deploy; fi`

**From Python**

```python
import ojas

d = ojas.gate("Does this migration drop a column? <sql>")
print(d.answer, d.confidence)          # yes 0.93
ojas.label("<issue text>", labels=["bug", "feature request", "docs"])
```

**From an AI agent (MCP)**

```
claude mcp add ojas -- ojas mcp
```

Your agent then has two tools, `gate` and `label`, for quick decisions it doesn't need to think hard about.

Built-in label packs: `change-type` (feature, bugfix, refactor, docs, test, build, chore, perf, security)
and `risk-level` (low, medium, high). Or pass any 2 to 20 labels of your own.

## The name

**Ojas** (ओजस्, *ojas*) is Sanskrit for vigour, strength and radiance. In Ayurveda it is the
**vital golden essence of life**: the finest essence distilled from all of the body's tissues, said to
dwell in the heart. The Charaka Samhita describes it as the colour of ghee, golden, with the taste of
honey. When ojas is full, life is strong, protected and luminous; when it is spent, life weakens.

The project carries that intent. Ojas is meant to be a small golden essence that **augments and expands
life**: it takes the many small decisions off people and machines, quickly, honestly and for free, so
their energy goes to what matters.

## Learn more

- [SETUP.md](https://github.com/d4rkd0s/ojas/blob/main/SETUP.md): step-by-step setup (written so an AI agent can follow it)
- [docs/USAGE.md](https://github.com/d4rkd0s/ojas/blob/main/docs/USAGE.md): every option, models, tiers, old-PC builds
- [docs/MISSION.md](https://github.com/d4rkd0s/ojas/blob/main/docs/MISSION.md): what Ojas is for, and what it will never do
- [docs/EVAL.md](https://github.com/d4rkd0s/ojas/blob/main/docs/EVAL.md): how well it decides, measured
- [docs/INPUT_SIZE.md](https://github.com/d4rkd0s/ojas/blob/main/docs/INPUT_SIZE.md): how input length affects speed and accuracy

## License

Everything here is public domain under [CC0-1.0](https://github.com/d4rkd0s/ojas/blob/main/LICENSE): code, data and model weights. No permission
needed, no attribution required. Use it for anything.

Models fine-tuned from a third-party base model also carry that base model's license (SmolLM2 is
Apache-2.0), and its NOTICE ships alongside them. Ojas never trains on Claude or GPT outputs.
