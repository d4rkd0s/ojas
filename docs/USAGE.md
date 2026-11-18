# Using Ojas

Ojas answers a packed technical question with `yes`, `no` or a label, plus its confidence, or
says **Ambiguous Input** when it is unsure. It runs locally: MLX on Apple Silicon, llama.cpp (GGUF)
on any other CPU, down to SSE-only x86. CC0.

## Install

```
pip install ojas                 # CLI, Python API and MCP server; no model runtime yet
pip install 'ojas[cpu]'          # + llama.cpp backend (llama-cpp-python), for Linux/Windows/Intel
pip install mlx-lm               # + MLX backend, for Apple Silicon
```

Until the package is on PyPI, install from a checkout: `pip install -e '.[cpu]'`.

**Old CPUs (no AVX).** The llama-cpp-python wheel is a generic build. On an SSE-only machine (old
Celerons, Atoms), build it without AVX so it never executes an instruction the CPU lacks:

```
CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
  -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
  -DGGML_BACKEND_DL=OFF" FORCE_CMAKE=1 \
  pip install --no-binary llama-cpp-python --no-cache-dir llama-cpp-python
```

## Command line

```
ojas gate "Does this diff change a public API? <diff>"        # yes 0.94
ojas label --pack change-type "<commit message and diff>"      # refactor 0.81
ojas label --pack risk-level "<diff>"                          # low 0.88
ojas label --labels "bug,feature request,docs" "<issue text>"  # bug 0.77
git diff | ojas gate --json -                                  # text from stdin
ojas --tier                                                    # model and quant this machine runs
```

- Text is one argument; `-` reads it from stdin (`git diff | ojas gate -`). Put the question
  first, then the context.
- Human output: `yes 0.94`, or when unsure `Ambiguous Input (yes 0.52, no 0.48)` (top three
  options for labels).
- `--json` prints the decision: `{"answer", "confidence", "probs", "abstained", "threshold", "ms"}`.
- `--threshold 0.8` abstains below that confidence (default: the model's tuned value from its
  `ojas.json`). `--model` takes a name, model dir or `.gguf` file; `--backend auto|mlx|llamacpp`.
- Exit codes: **0** a decision, **3** Ambiguous Input, **2** usage error, **1** runtime error
  (no model, no backend). So a shell gate is `if ojas gate "..."; then ...`, with 3 meaning "ask a
  human or a bigger model".
- Built-in packs: `change-type` (feature, bugfix, refactor, docs, test, build, chore, perf,
  security) and `risk-level` (low, medium, high). Your own labels: 2 to 20, comma-separated,
  distinct, multi-word allowed; every label is scored in full against one cached prompt.

To pipe a diff in with a question, put both in the text:
`{ echo "Is this change safe to deploy?"; echo; git diff; } | ojas gate -`.

## Python

```python
import ojas

d = ojas.gate("Does this migration drop a column? <sql>")
d.answer, d.confidence, d.probs       # 'yes', 0.93, {'yes': 0.93, 'no': 0.07}
d.abstained                            # True when d.answer == 'Ambiguous Input'

ojas.label("<commit and diff>", pack="change-type")
ojas.label("<issue>", labels=["bug", "feature request", "docs"], threshold=0.6)
ojas.gate(text, model="ojas-gate-mini", backend="llamacpp")
d.to_dict()                            # the same dict the CLI prints with --json
```

`import ojas` loads nothing heavy; the model loads on the first call and stays loaded (one engine
per model and backend, shared across threads). `ojas.api.clear_cache()` frees it. For more
control use `ojas.engine.Engine` directly.

## MCP (agents)

`ojas mcp` is a stdio MCP server with two tools, `gate` and `label`. Each returns the decision
dict as structured content (and as JSON text). The model loads on the first call.

Claude Code:

```
claude mcp add ojas -- ojas mcp
claude mcp add ojas -- ojas mcp --model ojas-gate-mini --backend llamacpp
```

Any client with a JSON config (Claude Desktop, Cursor, and others):

```json
{
  "mcpServers": {
    "ojas": { "command": "ojas", "args": ["mcp"] }
  }
}
```

If `ojas` is in a virtualenv, give the full path to its `bin/ojas`. Tool arguments:
`gate {text, threshold?}`, `label {text, pack? | labels?, threshold?}`.
`scripts/export/mcp_smoke.py` is a handshake-and-call smoke test with the official MCP SDK client.

## Models

Names: `ojas-gate-nano` (SmolLM2-135M base, default) and `ojas-gate-mini` (SmolLM2-360M base).
A model is a Hugging Face style dir (what `mlx_lm.load` reads) plus `ojas.json`
(`name`, `base`, `threshold`, `packs`, `trained_on`, `license`); its GGUF files sit beside it as
`<name>-Q8_0.gguf` and `<name>-Q4_0.gguf` (inside the dir also works).

Lookup order: `--model` / `model=` (a path), `$OJAS_MODEL`, `$OJAS_HOME/models/<name>`
(default `~/.cache/ojas/models`), then the repo's `models/`. Until trained models ship, the names
fall back to their base instruct models (development only; accuracy near chance).

Make the GGUFs from a model dir with llama.cpp (needs a llama.cpp checkout with `llama-quantize`
built, and a Python with torch, transformers and llama.cpp's `gguf-py`;
`scripts/export/box_setup.sh` sets both up on Linux):

```
python scripts/export/export_gguf.py models/ojas-gate-nano      # writes models/ojas-gate-nano-{Q8_0,Q4_0}.gguf
```

Environment: `OJAS_MODEL`, `OJAS_HOME`, `OJAS_QUANT` (force `Q8_0`/`Q4_0`), `OJAS_THREADS`,
`OJAS_CTX` (llama.cpp context, default 4096).

## Tiers

`ojas --tier` prints what this machine runs:

| Machine | Model | Backend | Quant |
|---|---|---|---|
| Apple Silicon Mac | ojas-gate-mini | MLX | (float) |
| x86 with AVX2, or 64-bit ARM, 4 GB+ RAM | ojas-gate-mini | llama.cpp | Q8_0 |
| x86 with AVX2, or 64-bit ARM, under 4 GB | ojas-gate-nano | llama.cpp | Q8_0 |
| SSE-only x86 (old Celerons, Atoms) | ojas-gate-nano | llama.cpp | Q4_0 |

CPU features come from `/proc/cpuinfo` on Linux, `sysctl` on Intel Macs and
`IsProcessorFeaturePresent` on Windows (AVX2 detection needs Windows 10 21H1 or later), with
numpy's CPU feature table as a fallback. When nothing can be detected, an x86 machine is
treated as AVX2 (Q8_0): Q8_0 still runs on an SSE-only CPU, only slower. `ojas --tier` says
"unknown, assumed AVX2" in that case, and `OJAS_QUANT=Q4_0` forces the SSE-only quant.

Q4_0 is the only common quant with a fast SSSE3 kernel in ggml, so it is the SSE-only choice;
everywhere else Q8_0 keeps quality (4-bit hurts 135M/360M models). The input-size study
(docs/INPUT_SIZE.md) sets how much text fits in the 1-second goal per tier. The tier is the
recommended model and quant for the machine; the engine's default model is `ojas-gate-nano`, so
pass `--model ojas-gate-mini` (or set `OJAS_MODEL`) to run the larger one; `ojas --tier` prints
that hint as a second line whenever the recommended model differs from the default. `OJAS_QUANT`
overrides the quant.

## Measured (2026-11-18, base SmolLM2 models, not yet trained)

Backend agreement, same probe set (gate, both packs, multi-word labels, up to ~1k tokens;
`scripts/export/score_dump.py`), MLX float32 versus llama.cpp, worst difference in any option's
probability (the normalized probabilities over the options, which decide the answer):

| Model | F16 GGUF | Q8_0 | Q4_0 |
|---|---|---|---|
| SmolLM2-135M | 0.001 (0 top flips) | 0.25 (0 flips) | 0.73 (2 of 9 flips) |
| SmolLM2-360M | n/a | 0.03 (0 flips) | 0.31 (1 flip) |

The llama.cpp scorer itself is exact (F16 matches MLX to 0.001 in probability; cached scoring
equals scoring from an empty cache). The raw summed log-probabilities can differ more: on 135M F16
the worst |d logprob| is 0.36, on one gate probe where both options moved by the same amount
(yes -5.663 vs -6.024, no -6.189 vs -6.551). A shift shared by every option cancels when the
options are normalized, so that probe's probabilities still agree to 0.0001; the other eight
probes differ by at most 0.014 in log-probability. The drift is quantization, and the 135M model is the sensitive one. The
eval (docs/EVAL.md) must measure the trained models at the quant each tier ships; if Q8_0 hurts
nano's calibration, ship nano as F16 on AVX2 machines (270 MB).

Indicative latency, one gate decision of about 80 tokens with the system prompt already cached,
on the shared 4-vCPU EC2 box while other jobs ran (p50): AVX-512 build 135M Q8_0 130 ms,
Q4_0 110 ms, 360M Q8_0 310 ms; SSE-only build 135M Q4_0 830 ms, 360M Q4_0 1.4 s. Under
`qemu-x86_64 -cpu Westmere` (emulated, so only proof that it runs) one CLI call takes 55 to 80 s
wall clock, of which about 26 s is the decision itself and the rest is Python start-up and
model load under emulation.
docs/INPUT_SIZE.md has the real latency study.
