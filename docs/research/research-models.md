# Ojas — base model research (2026-10-08)

Scope: permissively licensed open-weight LLMs from 50M to 1B parameters, the option of pretraining from scratch on an 8 GB A18 Pro, and the memory math for both. I verified specs against the live Hugging Face API and config.json files on 2026-10-08. I checked mlx_lm support against the installed `mlx_lm 0.31.1` package (`site-packages/mlx_lm/models/`). Figures marked *est.* are my own calculations, not measurements.

## 1. Landscape (permissive, ≤ ~1B)

| Model | Params (total) | License | Ctx | Vocab | Quality signal | mlx_lm arch | GGUF |
|---|---|---|---|---|---|---|---|
| **SmolLM2-135M-Instruct** (HF, 2024-10) | 135M (28M of it embeddings), 30L, d576, tied | Apache-2.0 | 8,192 | 49,152 | Coherent short answers. No published instruct table | `llama` ✅ | many (unsloth, bartowski) |
| **SmolLM2-360M-Instruct** | 362M, 32L, d960 | Apache-2.0 | 8,192 | 49,152 | IFEval 41.0 (beats Qwen2.5-0.5B's 31.6), HellaSwag 52.1, ARC 43.7, MMLU-cloze 32.8, GSM8K 7.4 | `llama` ✅ | official + many |
| **Qwen3-0.6B** (2025-04) | ~0.6B listed (safetensors 752M); 0.44B non-embedding; 28L | Apache-2.0 | 32,768 (cfg 40,960) | 151,936 | AA Intelligence Index 6.5. Thinking mode can be switched off (`enable_thinking=False`) | `qwen3` ✅ | official Qwen GGUF |
| **Qwen3.5-0.8B** (2026-03-02) | 873M incl. vision tower; 24L, d1024, hybrid Gated DeltaNet + gated attention | Apache-2.0 | 262,144 | 248,320 | Non-thinking: MMLU-Redux 48.5, MMLU-Pro 29.7, **IFEval 52.1**. AA index 9 (best sub-1B) | `qwen3_5` ✅ (training uses the slow pure-ops path, `use_kernel=not self.training`) | unsloth, ggml-org, bartowski |
| **Granite-4.0-350M** (IBM, 2025-10) | 352M, 28L, d1024 | Apache-2.0 | 32,768 | 100,352 | IBM reports strong IFEval/BFCL for its size. Independent MMLU-Pro is low | `granitemoehybrid` ✅ | IBM + unsloth |
| Granite-4.0-1B | **1.63B** actual | Apache-2.0 | 131k | 100,352 | MMLU-Pro ~33 | ✅ | yes |
| OLMo-2-0425-1B-Instruct (AI2) | 1.48B, 16L, d2048 | Apache-2.0, fully open data | 4,096 | 100,352 | Solid. Over budget for Celerons | `olmo2` ✅ | yes (AI2, unsloth) |
| ERNIE-4.5-0.3B (Baidu) | 361M | Apache-2.0 | 131k | 103,424 | Mostly Chinese/English base | `ernie4_5` ✅ | bartowski |
| **PleIAs Monad** (2025-11) | **56.7M**, 64L × d256 | Apache-2.0 (trained only on SYNTH, CC-BY-4.0) | 2,048 | **8,192** | ~30% MMLU, 8% GSM8K. Thinking-trace style. Single-turn only | `llama` ✅ | — |
| PleIAs Baguettotron / baguettotron-600m | 321M / 608M | Apache-2.0 | 4k / 2k | 65,536 | SYNTH-trained reasoning SLMs | `llama` ✅ | Baguettotron-GGUF |
| HF **nanowhale-100m** (2026-04) | 110M (DeepSeek-V4-style MoE+MLA) | Apache-2.0 | 2,048 | 129,280 | 2.6B-token research toy, perplexity 12.9 | ❌ (deepseek_v4 not in 0.31.1) | — |
| Pythia-70M…1B (EleutherAI) | 70M–1B | Apache-2.0 | 2,048 | 50,304 | Base-only and weak. Useful for research, not as a product base | `gpt_neox` ✅ | yes |
| TinyLlama-1.1B-Chat | 1.1B | Apache-2.0 | 2,048 | 32,000 | Clearly behind SmolLM2/Qwen3 | `llama` ✅ | yes |

Out of scope, or notes on the exclusion list:
- **SmolLM3** is 3B only. There is no small SmolLM3 and no SmolLM4. The newest HuggingFaceTB release is nanowhale (2026-04).
- **Qwen3.8** (Aug 2026) has no sub-1B text model. The smallest new Qwen releases are ASR and aligner models.
- **Gemma 4 moved to Apache-2.0** (2026-04-02), so the "no Gemma" rule no longer applies to it on license grounds. Its smallest model is E2B (~2.3B effective, ~5B with embeddings), which is too big here anyway. **Gemma 3 270M is still under the Gemma license**, so it stays excluded.
- LFM2/2.5 (LFM Open license) and Llama 3.2 1B are excluded by license.

## 2. Option B: pretraining 30M–150M from scratch on this Mac

**Measured on this Mac** (MLX 0.31.1, bf16, GPT-style block, seq 512, AdamW; benchmark script in `tmp/bench/train_bench.py`). The machine was under memory pressure during the runs, with 4.6–6.3 GB of swap already in use, so treat these as floor numbers:

| Model | Batch | tok/s | Peak MLX mem |
|---|---|---|---|
| 59M (25M non-embedding, vocab 32k) | 8×512 | **~2,800** | 3.7 GB |
| 135M (85M non-embedding, GPT-2-small shape) | 2×512 | **~1,400** | 2.2 GB |
| 135M at batch 8, and 220M at batch 4 | — | did not finish 11 steps in 240 s (swapping) | — |

Effective throughput was about 1.0–1.1 TFLOP/s. Time per token budget, *est.*:
- **60M model**: 1.2B tokens (Chinchilla-optimal) takes ~120 h (5 days). Monad-style over-training at 20B+ tokens is out of reach (~80 days).
- **135M model**: 2.7B tokens takes ~22 days. 1B tokens takes ~8 days.

For comparison, SmolLM2-135M was trained on about 2T tokens. The A18 Pro can afford roughly a thousandth of that. Sustained multi-day runs may also throttle thermally.

Reference points:
- nanochat-mlx reports d12 (~125M) at about 1 h on an M3 Pro for a *short* speedrun budget, and lists d4 as the only depth suitable for 8 GB machines.
- A d4 (37M) run on an M4 Max reached 17k tok/s pretraining but was "incoherent" ("the the the…").
- Monad (56M, 200B tokens) needed 16 H100s for 6 h.

**Achievable quality:** a ~60M model trained on ~1–2B tokens of FineWeb-Edu plus SYNTH/SmolTalk produces fluent but frequently wrong English, near TinyStories/GPT-2-small level. It cannot match SmolLM2-135M, which saw about 1000× the data.

**Open datasets** (licenses read from the HF API):

| Dataset | License |
|---|---|
| FineWeb-Edu / smollm-corpus / karpathy fineweb-edu-100b-shuffle | ODC-By |
| PleIAs SYNTH | CC-BY-4.0 |
| smol-smoltalk | Apache-2.0 |
| TinyStories | CDLA-Sharing-1.0 (share-alike, so avoid it for a CC0 goal) |

**Verdict:** pretraining from scratch on the Mac is a viable research track or a cloud-rented track for a fully CC0 "Ojas-pico", for example renting H100 hours to train a Monad-sized model. As the primary path it is not realistic. **Fine-tune SmolLM2 or Qwen instead.**

**License caveat that matters for "CC0":** a fine-tune of an Apache-2.0 base is a derivative work. You can dedicate your own *deltas*, data and code to CC0, but the distributed weights must still carry the Apache-2.0 license and its NOTICE. Only a from-scratch model trained on permissive data can be called CC0 end to end, and even then ODC-By and CC-BY data carry attribution expectations.

## 3. Recommendation and tiers

| Tier | Base | Why |
|---|---|---|
| **Ojas-nano** (~135M): Celeron N2840 class, 2 GB, SSE-only | **SmolLM2-135M-Instruct** | Plain Llama architecture, so llama.cpp builds anywhere, including non-AVX builds. Small 49k vocab means only ~21% of parameters are embeddings. 8k context. A full fine-tune fits on the Mac. Terse 2–3-sentence answers are a style the model can learn, and a small model handles a narrow style better than broad knowledge. |
| **Ojas-mini** (~360M): J4125 / N3350, 4 GB | **SmolLM2-360M-Instruct** (alt: Granite-4.0-350M) | Best IFEval among sub-500M models with a mature toolchain, and the same tokenizer and chat template as nano, so one SFT dataset serves both. Granite-350M has a longer context and stronger tool-calling claims, but a 100k vocab. |
| **Ojas** (~0.6–0.8B): any modern laptop or Apple Silicon | **Qwen3-0.6B** now, **Qwen3.5-0.8B** as the upgrade | Qwen3-0.6B fine-tunes easily within 8 GB and has an official GGUF. Qwen3.5-0.8B is clearly smarter (IFEval 52, AA 9 vs 6.5, MMLU-Redux 48.5) but carries a 248k vocab (254M embedding params), vision weights to strip, and a slow DeltaNet training path in MLX. Run a short pilot before committing to it. |

Disable thinking mode for all Qwen tiers. Ojas wants direct answers, so train on non-thinking chat format with 2–3-sentence targets.

## 4. Memory math

Assumptions: the MLX budget on an 8 GB Mac is roughly 4–5 GB after macOS and apps, and this machine already swaps. LoRA is rank 8–16 on attention+MLP, with batch×seq = 4×512 unless noted. `--grad-checkpoint` should be used for the 0.6B+ models. The fp32 logits tensor (B×T×V×4 bytes) is a hidden cost of large vocabularies: 0.4 GB at a 49k vocab, 1.25 GB at 152k, 2.0 GB at 248k.

| Model | LoRA, bf16 base (*est.*) | QLoRA, 4-bit base (*est.*) | Full fine-tune | Q8_0 RAM (weights + 2k KV + runtime) | Q4_K_M RAM |
|---|---|---|---|---|---|
| SmolLM2-135M | ~1.0–1.5 GB | not needed | ✅ ~2.5 GB | ~0.15 GB weights → **~0.25 GB** | ~0.10 GB → ~0.2 GB (Q4 hurts tiny models; prefer Q8) |
| SmolLM2-360M | ~2.0–2.5 GB | ~1.5 GB | tight (~5 GB) | ~0.39 GB → **~0.55 GB** (KV ~40 KB/token) | ~0.27 GB → ~0.4 GB |
| Granite-4.0-350M | ~2.5 GB | ~1.8 GB | tight | ~0.37 GB → ~0.55 GB | ~0.25 GB → ~0.4 GB |
| Qwen3-0.6B | ~3.5–4.5 GB (B=2: ~3 GB) | ~2–2.5 GB | ✗ | ~0.64 GB → **~0.9 GB** (KV ~112 KB/token fp16) | ~0.40 GB → ~0.65 GB |
| Qwen3.5-0.8B (text only) | ~4.5–5.5 GB; use B=1–2, T≤512 | ~2.5–3.5 GB | ✗ | ~0.8 GB → **~1.0 GB** (only 1/4 of layers keep a KV cache) | ~0.5 GB → ~0.7 GB |

**CPU speed on Celerons** (*est.*). Generation is bound by memory bandwidth on these chips: the N2840 has single-channel DDR3L (~10 GB/s peak), the J4125 dual-channel DDR4 (~38 GB/s).
- 135M Q8: ~5–15 tok/s on an N2840. Reference: SmolLM2-135M Q8 ran at 5.5 tok/s on a Pi 3B with a NEON C++ engine.
- 360M Q8: ~2–6 tok/s.
- 0.6B Q4: ~1–3 tok/s on an N2840, ~2–3× faster on a J4125.

At 2–3 sentences (~60 tokens), the 135M and 360M tiers respond in roughly 5–20 s on the worst hardware. Build llama.cpp with `GGML_NATIVE=OFF` and AVX/AVX2 off (SSE4.2 path) for Silvermont/Goldmont targets, and verify the build on real hardware early.

## Sources
- SmolLM2 models: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct · https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct · paper https://arxiv.org/html/2502.02737v1
- SmolLM3 (3B): https://huggingface.co/HuggingFaceTB/SmolLM3-3B · https://github.com/huggingface/smollm
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B · GGUF https://huggingface.co/Qwen/Qwen3-0.6B-GGUF
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B · https://artificialanalysis.ai/articles/qwen3-5-small-models · https://deepinfra.com/blog/qwen-3-5-0-8b-via-deepinfra-api-benchmarks
- Granite 4.0 Nano: https://huggingface.co/blog/ibm-granite/granite-4-nano · https://opper.ai/ibm/granite-4-0-nano-1b · https://benchlm.ai/md/models/granite-4-0-350m.md
- OLMo 2 1B: https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct
- Pythia, TinyLlama, ERNIE: https://huggingface.co/EleutherAI/pythia-160m · https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0 · https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT
- PleIAs Monad, Baguettotron, SYNTH: https://huggingface.co/PleIAs/Monad · https://huggingface.co/PleIAs/Baguettotron · https://huggingface.co/datasets/PleIAs/SYNTH
- nanowhale: https://huggingface.co/HuggingFaceTB/nanowhale-100m
- Gemma 4 license change: https://the-decoder.com/googles-gemma-4-is-now-available-with-apache-2-0-licensing-for-the-first-time/
- Small-model roundups: https://github.com/xigh/open-weight-models · https://www.bentoml.com/blog/the-best-open-source-small-language-models
- nanochat on MLX: https://github.com/scasella/nanochat-mlx · https://huggingface.co/tjdoomer/nanochat-mlx-d4-experiment
- Datasets: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu · https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk · https://huggingface.co/datasets/roneneldan/TinyStories
- CPU and legacy hardware: https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html · https://github.com/Foadsf/vc4llm
- Local evidence: mlx_lm 0.31.1 model list (`kokoro-env/lib/python3.12/site-packages/mlx_lm/models`); HF API/config.json pulls on 2026-10-08; MLX benchmark at `/Users/loganschmidt/.claude/jobs/446f84c6/tmp/bench/train_bench.py`
