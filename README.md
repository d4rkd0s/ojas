<p align="center">
  <img src="assets/ojas-logo.svg" width="440" alt="ओजस्, Ojas, in gold Devanagari">
</p>

<h1 align="center">Ojas</h1>

<p align="center"><b>A fast, honest yes, no, or label, with its confidence, on any machine, free forever.</b></p>

<p align="center">
  <a href="assets/ojas-intro.mp4"><img src="assets/ojas-intro.webp" width="720" alt="Ojas intro clip: the Sanskrit logo, what Ojas does, its three features, and how to try it"></a>
  <br><sub>Click the clip to watch it full size with sound (<a href="assets/ojas-intro.mp4">ojas-intro.mp4</a>).</sub>
</p>

Ojas is a tiny AI that makes **one decision at a time**. Ask it a technical question, and it answers
**yes** or **no**, or picks a **label**, and tells you how sure it is. When it isn't sure, it says
**Ambiguous Input** instead of guessing. It runs on your own computer and never writes essays.

> **Status: v1 trained, not public yet (2026-11-25).** Both models are right 91-92 % of the time they
> answer on our held-out test set ([docs/EVAL.md](docs/EVAL.md)), but hand tests show they do not yet
> reason about what a code change does; v1.1 fixes that before release. The trained models are not
> downloadable yet, so a fresh install runs the untrained base model on Macs and Windows and Linux wait
> for the release. See [SETUP.md](SETUP.md).

## What it does

| Ask | Ojas answers |
|---|---|
| `ojas gate "Does this diff change a public API?"` | `yes 0.94` |
| `ojas label --pack change-type "Fix typo in README"` | `docs 0.88` |
| `ojas label --labels "bug,feature request,docs" "App crashes on save"` | `bug 0.91` |
| `ojas gate "Is this migration reversible?"` | `Ambiguous Input (yes 0.52, no 0.48)` |

The number is the confidence, from 0 to 1. (These outputs are examples of the format.)

## How fast is it?

<p align="center">
  <img src="assets/ojas-speed.svg" width="760" alt="Measured time per decision for a typical question: 0.03 seconds on an NVIDIA GPU, 0.2 seconds on an Apple Silicon Mac, 1 second on an everyday 4-core Intel or AMD computer, 4.6 seconds on an old pre-2011 PC without AVX.">
</p>

| Computer | Typical question (~400 tokens) | Short question (~100 tokens) |
|---|---|---|
| Gaming PC or cloud GPU (NVIDIA) | 0.03 s | 0.03 s |
| Apple Silicon Mac | 0.2 s | 0.07 s |
| Everyday Intel or AMD computer, 4 cores | 1 s | 0.12 s |
| Old PC, pre-2011, no AVX (Celeron-class) | 4.6 s | about 1 s |

Measured with the small model on stand-in machines (see [docs/EVAL.md](docs/EVAL.md) and
[docs/INPUT_SIZE.md](docs/INPUT_SIZE.md)). Your speed will vary. Ojas reads up to about 470 tokens of
your text (roughly 350 words); longer input is trimmed. A speed update for CPUs is planned.

## Quick start

**The easy way: let your AI agent do it.** Paste this into Claude Code, Cursor or any coding agent:

```
clone d4rkd0s/ojas and read SETUP.md
```

**Or do it yourself** (Python 3.10 or newer):

```
git clone https://github.com/d4rkd0s/ojas && cd ojas
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[mlx]'     # Apple Silicon Mac
pip install -e '.[cpu]'     # Windows, Linux or Intel Mac
ojas gate "Is the sky blue?"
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

- [SETUP.md](SETUP.md): step-by-step setup (written so an AI agent can follow it)
- [docs/USAGE.md](docs/USAGE.md): every option, models, tiers, old-PC builds
- [docs/MISSION.md](docs/MISSION.md): what Ojas is for, and what it will never do
- [docs/EVAL.md](docs/EVAL.md): how well it decides, measured
- [docs/INPUT_SIZE.md](docs/INPUT_SIZE.md): how input length affects speed and accuracy

## License

Everything here is public domain under [CC0-1.0](LICENSE): code, data and model weights. No permission
needed, no attribution required. Use it for anything.

Models fine-tuned from a third-party base model also carry that base model's license (SmolLM2 is
Apache-2.0), and its NOTICE ships alongside them. Ojas never trains on Claude or GPT outputs.
