# Ojas — Research & Build Plan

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

## Open questions for Logan
1. Which GPU provider and budget for the rented run and for from-scratch Ojas-pico?
2. What did "JEV" mean in "between JEV and Sonnet"?
