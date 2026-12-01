# Ojas — Research & Build Plan

> **Mission and current scope live in [docs/MISSION.md](docs/MISSION.md) (interview, 2026-11-18).** Ojas is now a decisions-only engine: yes/no gates first, labels second, Ambiguous Input when unsure. Sections below that describe the 2–3 sentence text mode are kept as research history.

*Ojas* (Sanskrit ओजस्, IAST *ojas*): vigour, vitality; in Ayurveda, the vital essence.
A small, open, locally-run text model that **always answers in two or three terse sentences**.
Haiku-like usefulness, scaled to run from Apple Silicon down to SSE-only Celeron laptops.

Status: research done 2026-10-08 (four reports in `docs/research/`). Nothing trained yet.

## Decisions (made 2026-10-08, revisable)

| Topic | Decision | Why |
|---|---|---|
| Name | **Ojas** | Correct IAST transliteration; "Ojus" is a Hindi pronunciation. `pip install ojas` and crates.io are free; GitHub/HF handles `ojas` are taken, so the org/repo is `d4rkd0s/ojas` and HF weights go under Logan's account. |
| License | **CC0-1.0 on everything**: code, data, weights | Logan's call 2026-10-09: wide open, public domain, no strings. Known trade-off accepted: CC0 grants no patent rights, so some corporate contributors (Google, Fedora policy) may not contribute code. |
| Third-party material | Keeps its upstream license | Prompt datasets and base models are never relabelled; dataset cards list each source. |
| Base models (phase 1) | SmolLM2-135M (nano), SmolLM2-360M (mini), Qwen3-0.6B (full); Qwen3.5-0.8B as the later upgrade | All Apache-2.0, all load in mlx_lm 0.31.1, all have GGUF paths. |
| Fully CC0 weights | **Planned phase: Ojas-pico from scratch** (promoted 2026-10-09) | Fine-tunes of Apache bases (SmolLM2, Qwen) must ship the Apache license + NOTICE beside the weights, so only a from-scratch model is pure CC0. Needs a rented GPU (~5 days per 1.2B tokens at 60M params on this Mac). |
| Inference engine | **llama.cpp (GGUF)** everywhere; MLX optional on Mac | Only engine with runtime CPU dispatch down to SSE4.2 and ARM without dot-product. ONNX Runtime crashes on pre-AVX2; torch is too fat for 2 GB. |
| Quant per tier | Q8_0 where AVX2/ARM exists; **Q4_0 only on SSE-only Celerons** | Q4_0 is the only common quant with an SSSE3 kernel; K/IQ quants fall back to scalar. 4-bit measurably hurts 135M/360M. |
| Teacher models for synthetic data | Qwen3 / Qwen3.5, OLMo, gpt-oss, Granite (Apache-2.0); DeepSeek, GLM, Phi-4-mini (MIT) | **No Claude or GPT outputs, ever**, including as judges. Both vendors' terms forbid training competing models on outputs (quoted in `docs/research/research-training.md`). Llama and Gemma outputs carry naming/derivative strings. |
| Behaviour method | Strict SFT on 2–3 sentence, ≤60-token answers → ORPO/DPO pairs (terse-wrong as rejected) → sentence-count stop as a rarely-firing backstop | Measured with the guard off; target ≥98 % compliance. |
| Capability target | Between Haiku-class and Sonnet-class *helpfulness per word* at ≤1B params | Logan wrote "between JEV and Sonnet"; "JEV" unparsed, read as Haiku-tier. Correct this line if wrong. |

## Tiers

| Tier | Base | Target hardware | Quant | Est. 60-token answer |
|---|---|---|---|---|
| ojas-nano | SmolLM2-135M | Celeron N2840/N3350, 2 GB, SSE only | Q4_0 | 4–8 s |
| ojas-mini | SmolLM2-360M | J4125, Pi 4, 4 GB | Q4_0 / Q8_0 | 5–8 s |
| ojas | Qwen3-0.6B → Qwen3.5-0.8B | Pi 5, AVX2 laptops, Macs | Q8_0 | ≤2.5 s, <0.5 s on M-series |
| ojas-pico (phase 2) | from scratch, ~60M, CC0 | anything | Q8_0 | — |

All speed numbers are estimates; run `llama-bench` on real hardware before publishing any.

## Phases

### 0. Claim and scaffold (now)
- [x] Private repo `d4rkd0s/ojas`, licenses split, research filed.
- [ ] Publish a placeholder `ojas` 0.0.1 to PyPI to hold the name (Logan's call; PyPI publish is outward-facing).
- [ ] Build llama.cpp locally; install `mlx-lm-lora` for ORPO/DPO.

### 1. Data (CC0 output)
- Prompt sources: OASST1/2 (Apache, human), Cosmopedia (Apache), FineWeb-Edu passages (ODC-By, attribution kept), Dolci/Nemotron prompts filtered by source. **Exclude** OpenHermes, Open-Orca, alpaca-cleaned, UltraFeedback, LIMA, Magpie-Pro, SmolTalk v1, Dolly-15k (CC-BY-SA share-alike).
- Generate answers locally with Qwen3-4B-Instruct-2507 4-bit via `mlx_lm.batch_generate`; or rent a GPU for Qwen3-235B / gpt-oss-120b.
- Filters: 2–3 sentences, ≤60 tokens, no markdown, open-model fact check, self-consistency, grounding check.
- Target: 50k–200k SFT pairs + 5–10k preference pairs, released as CC0 JSONL with a dataset card (per-source licenses, PII handling, opt-out contact).

**Pilot results (2026-10-08, 48 OASST2 prompts, Qwen3-4B-Instruct-2507 4-bit on the 8 GB Mac):**

| Run | Prompts passing | Speed | Peak memory |
|---|---|---|---|
| Greedy, 1 answer per prompt | 27 % | 23 prompts/min | 2.9 GB |
| 40-word budget, best of 3 sampled | 69 % | 6.3 prompts/min | 3.1 GB |

- Prompt pool: 4,756 clean English single-turn OASST2 prompts. Full run ≈ 12.5 h, yielding ≈ 3,300 SFT pairs plus rejected candidates for preference pairs.
- Main remaining failures: one-sentence answers, newlines, over 60 tokens.
- Format is good; facts are not reliable. Example: it said broken mayonnaise cannot be saved (it can, with a fresh yolk). The fact-check stage or a larger rented teacher is required before training.
- 50k+ pairs needs more prompt sources (Cosmopedia, FineWeb-Edu grounded questions) and likely a rented GPU.

**Overnight run (2026-10-09 → 10, launchd `ojas-datagen`, same settings): complete.**

| Result | Value |
|---|---|
| Prompts answered | 4,756 / 4,756 |
| Prompts with a passing answer (SFT pairs) | 3,384 (71 %) |
| Rejected candidates kept | 5,812 |
| Prompts with both chosen and rejected (preference pairs) | 1,172 |
| Throughput / peak memory | ~10 prompts/min / 3.8 GB |

- Output: `data/sft.oasst2.jsonl` (gitignored, 4 MB). Finished ~6.5 h after the last restart.
- The job restarted twice with no error logged (likely sleep or login); `--resume` picked up cleanly each time.
- Next: fact-check pass, dataset card, then SFT ojas-nano.

### 2. Train (8 GB Mac, MLX)
- 135M: full fine-tune (~2.5 GB). 360M: LoRA (~2–2.5 GB). Qwen3-0.6B: LoRA/DoRA all layers (~3–4.5 GB, or 4-bit base). Seq len 256, `--mask-prompt`, `--grad-checkpoint`.
- Thinking mode off for Qwen. Time 50 iterations first; est. ~1 h per 50k-example epoch at 135M.
- Export: `mlx_lm.fuse --dequantize` → llama.cpp `convert_hf_to_gguf.py` → quantize Q8_0 / Q4_0. (`--export-gguf` only handles llama/mistral; fine for SmolLM2, not Qwen.)

### 3. Eval (`make eval` gates a release)
- Format compliance, guard off: 700 normal + adversarial prompts, ≥98 %.
- Factual QA: TriviaQA/NQ/SQuAD slices (eval only) + a CC0 hand-written set.
- IFEval via lm-eval-harness; position-swapped pairwise judge vs base with an open judge model.
- Latency: `mlx_lm.benchmark` and `llama-bench` per tier.

### 4. Ship
- `pip install ojas`; CLI `ojas "question"`. First run detects CPU flags (AVX2 / SSE-only / NEON) and RAM, picks tier + quant, downloads SHA-pinned GGUF from HF Hub.
- Wheels via cibuildwheel (manylinux x86_64 + aarch64, old glibc; macOS arm64 with Metal; Windows). llama-cpp-python's prebuilt index only ships a "basic CPU" wheel and cannot load runtime-dispatched builds (issue #2069), so plan a thin ctypes binding or a fork.
- PyInstaller `--onedir` for a no-Python binary; Termux uses `pkg install llama-cpp`.
- Inference defaults: max_tokens 80, context 512–1024, system prompt baked into weights (or state cached), separate thread counts for prefill and decode, mmap on, mlock off, no speculative decoding.

### 5. Open it up
- Flip the repo public once nano + mini have eval numbers and cards. Model card: license + base-model metadata, intended use, limits, data summary, compute/FLOPs, evals. EU AI Act GPAI duties start at 10²³ FLOPs; not in scope.

## Decided 2026-10-09
- License: CC0 on everything.
- PyPI: hold the `ojas` name with a placeholder release.
- Data: overnight local run now (first ojas-nano), rented GPU with a larger teacher later for the 50k+ dataset.

## First trained models (2026-11-18, EC2 g5.xlarge A10G, MLX CUDA)

Full fine-tune on 3,086 overnight examples, 380 steps (2 epochs), lr 3e-5, no system prompt.
Format compliance on 200 held-out prompts the models never saw, guard off:

| Model | Compliant 2–3 sentences | Mean answer tokens | Training time |
|---|---|---|---|
| SmolLM2-135M + Ojas system prompt | 6 % | 98 | — |
| **ojas-nano** (135M fine-tuned) | **70 %** | 48 | ~25 s |
| SmolLM2-360M + Ojas system prompt | 15.5 % | 54 | — |
| **ojas-mini** (360M fine-tuned) | **71.5 %** | 48 | ~45 s |

- Fine-tuning lifts compliance 5–12× and halves answer length. Target is ≥98 %, so next: more data, more epochs or a higher learning rate, then ORPO with the 1,172 preference pairs.
- Val loss barely moved (2.09 → 2.07 nano), so lr 3e-5 is likely too low.
- Weights live on the box (`~/ojas/models/`, 217 MB and 601 MB). Eval outputs copied to `data/eval/`.
- Content is still shallow; style is right. Fact-check stage still required.

## New direction: Ojas as a decision engine for other AI models (Logan, 2026-11-18)

Inspired by **Jev** (TypeSafe AI's "System One" model, https://typesafe.ai/blog/introducing-system-one-models-and-jev):
a model that never generates text. It takes a question plus the allowed choices and returns a calibrated
probability per choice in one pass, so it cannot answer outside the set and is far faster than generation.

**Ojas decide** = the same idea, local and CC0, tuned for **software-development decisions**, offered as a
**tool other AI models call** to offload quick choices (MCP server + CLI + Python API):
`decide(question, options) -> {option: probability}`.

First measurement (zero-shot, untrained base models, 300 items each, A10G):

| Task | Model | Choice mode accuracy | Generate accuracy | Generate invalid answers | Choice speedup |
|---|---|---|---|---|---|
| Sentiment (2 labels) | 360M | 53.7 % | 54.0 % | 0 | 1.1× |
| News topic (4 labels) | 360M | 36.7 % | 37.0 % | 22 | 3.5× |
| Sentiment (2 labels) | 135M | 53.7 % | 7.0 % | 253 | 4.8× |
| News topic (4 labels) | 135M | 28.7 % | 8.7 % | 244 | 4.8× |

- Choice mode is 3.5–4.8× faster and never gives an invalid answer; the 135M model, generating, gives an invalid answer 81–84 % of the time.
- Accuracy is near chance zero-shot: base models lean on one label (360M said "negative" 100/100). Contextual calibration lifts news to 52–53 % but not sentiment.
- Conclusion: the engine has to be **trained to decide**, like Jev, not prompted.

Design for the decision engine:
1. **Open option sets.** Options arrive per call and can be multi-token (`pnpm` vs `npm`, `git rebase` vs `git merge`). Prefill the question once, then score each full option against the cached prefix in one batch (sum or mean log-prob), softmax across options. The first-token shortcut only works when first tokens differ.
2. **Train on decisions.** CC0 synthetic software-dev decision set: question, options, correct choice, generated and cross-checked by open teachers (Qwen3, gpt-oss, DeepSeek; never Claude or GPT). Train with a cross-entropy over the option scores so probabilities are calibrated.
3. **Return probabilities, not prose.** Expose `abstain` when the top probability is below a threshold, so the calling model knows to think harder itself.
4. **Many questions at once.** Batch several decisions per call, as Jev does.
5. **Ship as a tool.** `ojas decide` CLI, Python API, and a tiny MCP server, all running the nano or mini model locally (GGUF via llama.cpp on weak CPUs).

## Test box (EC2)
- `bin/ojas-box start|stop|status|ssh|push|pull` drives the test instance (g5.xlarge, us-east-1; its ID lives in `~/.config/ojas/box.env`, outside the repo).
- ~$1.02/h running, ~$6/month stopped (75 GB disk). Three auto-offs: EventBridge nightly stop 02:00 Chicago, 30-min idle alarm, 4-hour boot cap.
- On the box, MLX CUDA needs the venv's NVIDIA libs on `LD_LIBRARY_PATH` (set in `.venv/bin/activate`).
- Full test run: `scripts/run_tests_ec2.sh`.

## Open questions for Logan
1. GPU budget for larger dataset runs and from-scratch Ojas-pico (EC2 box exists; ~$1/h).

## v1 results (2026-11-25)
Dataset v1: 21,494 items kept of 41,265 (four open models agree), test split 1,826. Training on the box
(MLX CUDA): nano 3 epochs on a T4 (~14 h), mini 2 epochs on an A10G (~6 h; about 4x faster than the T4).
Held-out gate accuracy when answering: mini 91.6 % (coverage 91 %), nano 91.0 % (coverage 77 %); base
models about 50 %. Calibration error 0.015-0.019 (GPU), about 0.06 for Q8_0 on CPU. CPU Q8_0 keeps accuracy.
Speed per decision on full-length input: GPU 34-42 ms, 4-vCPU CPU about 1.0 s (nano) and 2.6 s (mini).
Hand tests found the models do not reason about what a diff changes; v1.1 adds code-labelled data
(NEXT.md). GPU cost for v0.1 to v1: about $21.55 (T4 25.3 h, A10G 6.6 h, disk), under the $50 cap.
Process lesson: post-training steps waited five days for this session; box-side jobs now run to the report.

## v1.1 results (2026-11-26)
Continued training from v1 on dataset v1.1 (26,053 rows: 14,000 program-labelled gate items, 2,502 program
change-type items, 9,000 v1 replay), lr 2e-5, A10G; mini 1 epoch (3.7 h), nano 2 epochs (2.8 h), run one after
the other (side by side ran out of GPU memory under MLX). Probe (held-out formats): mini 90.8 %, nano 87.7 %
answered; v1 test held (90.8 % both). GPU cost for v1.1 about $7.85; total about $29.40 of the $50 cap.
Lessons: the idle guard powered the box off mid-download (file copies look idle), so pull results inside the
box job's lifetime or pause the guard; the trainer's serving check now compares raw scores (4808d66).

## v1.2 results (2026-11-30)
Trained on an NVIDIA L4 (g6.xlarge, $0.80/h) as one unattended box chain (ops/box); it resumed nothing,
finished, and powered itself off; results stayed on the box disk because no GitHub write key was approved.
Mixed outcome (docs/EVAL.md v1.2): new families +20 points, caller labels +18 points at a sane threshold, but
v1 test 88.9 %, a 1.00 label threshold, and nano kept an early checkpoint. Held; v1.2.1 plan in NEXT.md.
GPU cost about $6.80 (L4 8.5 h) plus small collection starts; total about $37 of the $50 cap.

## v1.2.1 results (2026-11-30)
Same chain with fixes (accuracy-based checkpoints, guarded thresholds, more v1 replay). The box disk filled
during nano (crash), was cleaned, and the chain now removes finished checkpoints and checks free space.
mini v1.2.1 is level with v1.1 on the v1 test at matched coverage and better on every newer set, but fails
the own-threshold gate by 0.2 points; nano fails. Decision on the gate rule is the owner's (NEXT.md).

