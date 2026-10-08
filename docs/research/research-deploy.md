# Ojas: Deployment and Inference Stack for Weak Devices

*Research date: 2026-10-08. "Measured" means a cited benchmark. "Est." means my extrapolation from those benchmarks and from memory-bandwidth/compute scaling. Run `llama-bench` on real hardware before you publish any number.*

## 0. Two facts that drive every other choice

1. **The target Celerons have no AVX at all, so they are not "AVX without AVX2".** Intel ARK lists only SSE4.2 for the J4125 [1]. The N2840 (Bay Trail) and N3350 (Apollo Lake) are the same Atom-core class. All three are 64-bit capable. Treat 32-bit OS installs as unsupported, because no mainstream engine ships i686 builds.
2. **On SSE-only x86, ggml has SIMD for Q4_0 and nothing else that matters.** In `ggml-cpu/arch/x86/quants.c`, `ggml_vec_dot_q4_0_q8_0` has an SSSE3 path. `q8_0`, `q4_1`, `q5_*` and every K-quant (`q2_K`–`q5_K`) have only AVX/AVX2 branches, so on those Celerons they fall back to scalar loops [2]. **Q4_0 is the right quant for the no-AVX tier.** Q8_0 and Q4_K_M will run there, but on scalar code. IQ-quants have the same problem and also cost more to decode, so skip them on weak CPUs.

## 1. Inference engines compared

| Engine | Runs on SSE-only x86? | ARM (Pi/Termux) | Mac | Python packaging | Verdict |
|---|---|---|---|---|---|
| **llama.cpp (GGUF)** | Yes. Official Linux and Windows x64 releases are built with `GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON` and include `x64` (no flags) and `sse42` variants, chosen at runtime [3][4] | Yes. The Linux and Android builds carry `armv8.0_1` (Pi 4, A72) through `armv8.2_1` DOTPROD (Pi 5, A76) [3][4] | Metal | Via llama-cpp-python, or your own ctypes binding | **Best single path** |
| llama-cpp-python 0.3.36 | The PyPI sdist compiles with `-march=native`. The prebuilt index `whl/cpu` gives only "basic CPU support" [5] | Builds from source | `whl/metal` index | Its bindings do **not** expose `ggml_backend_load_all()`, so an all-variants wheel fails with "no backends are loaded". Issue #2069 has been open since 2025-09 with no maintainer reply [6] | Usable but a dependency risk |
| ONNX Runtime + onnxruntime-genai | Uncertain. One third-party project reports that ORT 1.20.x builds crash on pre-AVX2 CPUs with "invalid opcode" and that Microsoft ships no pre-AVX2 build [7] | aarch64 wheels need manylinux_2_28 (glibc ≥2.28) [8] | arm64 wheel | Heavy (~tens of MB), not available on Termux | Secondary option |
| CTranslate2 | Built with runtime ISA dispatch (`ENABLE_CPU_DISPATCH=ON` by default) [9] | Linux AArch64 wheels | x86-64/ARM64 wheels, no Metal | pip, Python ≥3.9 [9] | Good int8 fallback, smaller ecosystem |
| ExecuTorch | No pip-CLI story | Aimed at Android/iOS apps (XNNPACK) | n/a | Not a `pip install` fit | Skip |
| MLX / mlx-lm | n/a | n/a | Apple Silicon only | pip | Optional Mac accelerator. llama.cpp+Metal is already enough at this size |
| numpy / torch | numpy runs anywhere | numpy runs anywhere | yes | torch wheels are hundreds of MB, wrong for 2 GB machines | numpy only as a last-resort fallback for the ~100M model |

**Recommendation.** Use llama.cpp as the single engine and ship it the way upstream releases do: `libllama` plus every `libggml-cpu-<variant>.so` loaded with `GGML_BACKEND_DL`, with a runtime pick of x64 / sse42 / sandybridge / haswell / ... on x86 and armv8.0 / armv8.2-dotprod / ... on ARM [3]. Either fork llama-cpp-python's wheel build so it calls `ggml_backend_load_all()` (a few lines of ctypes, which is what #2069 asks for), or write a thin ctypes binding of your own. One wheel per OS/arch then covers every CPU tier, with no AVX2/no-AVX2 split in the wheels themselves.

## 2. Speed and memory

**Real data points**
- **Raspberry Pi 5** (4×A76 at 2.4 GHz, 2 GB), Qwen2.5-0.5B Q4_0, llama.cpp CPU [10]:

  | Threads | pp512 (t/s) | tg128 (t/s) |
  |---|---|---|
  | 1 | 93.5 | 32.4 |
  | 2 | 173.7 | **33.8** |
  | 4 | 289.9 | 27.3 |

  Generation is fastest at 2 threads and prompt processing at 4.
- **Pi 5**, TinyLlama-1.1B Q4_0: 14.4 t/s generation, ~108 t/s prompt [11]. Qwen2.5-1.5B Q4_K_M (Ollama): 9.97 t/s [12]. Qwen2.5-0.5B (Ollama): 19.4 t/s [13].
- **Raspberry Pi 4** (2 GB), qwen2.5:0.5b via Ollama: 8.0 t/s, average reply 9.7 s [14].
- **AVX-only laptops** (i7-2640M / i5-3470T), 7B Q4_0: 1.9–2.5 t/s generation [15]. Scaling by size puts a 0.5B model at roughly 20–30 t/s on those chips (est.).
- I found no published benchmark of any LLM on N/J-series Celerons.

**Weight sizes** (GGUF, approximate): ~100M is 60 MB at Q4_0 and 110 MB at Q8_0. SmolLM2-360M is ~230 MB at Q4_0 and ~390 MB at Q8_0. Qwen2.5-0.5B is ~350 MB at Q4_0 and ~530 MB at Q8_0. The KV cache is small: SmolLM2-360M at n_ctx=1024 in f16 takes 2·32 layers·5 kv-heads·64·1024·2 B ≈ 42 MB. Qwen2.5-0.5B takes ≈ 12.6 MB.

**Estimated decode speed (tokens/s)** (est., Q4_0 unless noted)

| Device | ~100M | ~360M | ~600M |
|---|---|---|---|
| Celeron N2840 (2c Silvermont, SSSE3) | 8–15 | 3–5 | 1.5–3 |
| Celeron N3350 (2c Goldmont) | 10–20 | 4–7 | 2–4 |
| Celeron J4125 (4c Goldmont+) | 20–35 | 8–14 | 5–8 |
| Pi 4 (4×A72, no dotprod) | 25–40 | 10–15 | 6–9 (≈8 measured at 0.5B [14]) |
| Pi 5 (4×A76, dotprod) | 80–120 | 40–55 | ~30–34 (measured [10]) |
| M1/M2 8 GB (Metal) | 300+ | 200+ | 150+ |

Q8_0 decodes about 1.5–2× slower than Q4_0 when memory bandwidth is the limit (Pi 4/5, Mac). On SSE-only Celerons it is worse, because Q8_0 runs on scalar code there (see §0).

**Small-model quality caveat.** The SmolLM model cards warn that 4-bit quantization degrades the 135M and 360M models [16]. Use Q8_0 wherever you have AVX2 or ARM, and use Q4_0 only on the SSE-only tier. If Ojas is trained from scratch, quantization-aware training for Q4_0 is worth it.

## 3. Packaging: `pip install ojas` → `ojas "question"`

- **Wheel matrix** (cibuildwheel): `manylinux_2_17_x86_64` (old glibc for old distros on Celeron laptops), `manylinux_2_17_aarch64` (Pi OS 64-bit), `macosx_11_0_arm64` (Metal), `win_amd64`. Optionally add `musllinux`. Build the native code once per platform with `-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON` and ship cp3-abi3 wheels so one wheel covers Python 3.9–3.14. Build without LTO on the feature-detection code, because upstream had SIGILLs on older CPUs when LTO was on [17].
- **Termux / Android**: manylinux wheels do not install on bionic. Use the fallback path: `pkg install llama-cpp`, then have Ojas drive that `llama-cli` binary or build from the sdist. Upstream's Android build already uses all CPU variants [4].
- **Weights on Hugging Face Hub**: put every quant in one repo (`ojas-360m-Q4_0.gguf`, `-Q8_0.gguf`, `ojas-100m-...`). Fetch with `huggingface_hub.hf_hub_download` (or `Llama.from_pretrained` [5]), pinned to a revision SHA and checked by sha256.
- **Auto-select logic** at first run:

  | Platform | Detected features | Download |
  |---|---|---|
  | x86 | `avx2` (from `/proc/cpuinfo` or cpuid via `py-cpuinfo`) | Q8_0 |
  | x86 | `avx` only | Q8_0 for ≤360M, else Q4_0 |
  | x86 | none | Q4_0 |
  | ARM | any | Q8_0 for ≤360M, or Q4_0, which ggml repacks for NEON at load (IQ4_NL also repacks [18]) |
  | Mac | — | Q8_0 |

  Pick model size from RAM (`psutil`): <3 GB gets 100M–360M, ≥4 GB gets up to 600M.
- **PyInstaller**: ship a `--onedir` build for each OS/arch with the `libggml-cpu-*` variants as `binaries`. Don't use `--onefile`: it unpacks to /tmp on every run, which costs seconds on eMMC Celerons. Expect ~30–60 MB plus weights.

## 4. Tricks for terse output on weak CPUs

1. **Stop early.** The main lever is training: teach the model to emit EOS after 2–3 sentences. As a backstop, set `max_tokens≈80` and add a stopping criterion that counts `. ! ?` sentence ends outside quotes and stops at 3. llama-cpp-python accepts `stop=[...]` and `stopping_criteria`.
2. **Cache the system prompt.** Evaluate it once and save the KV state (`Llama.save_state()`/`load_state()`, or llama.cpp's `--prompt-cache`), keyed by model hash. Each call then only processes the user question (~20–40 tokens). Better still, bake the terse behavior into the weights and use no system prompt at all.
3. **Use a small context**: n_ctx 512–1024 and n_batch 64–128 on 2 GB machines.
4. **Pick a small vocabulary.** In small models the embedding and LM head dominate: Qwen2.5-0.5B's 151,936×896 embedding is about 136M of its 494M parameters. A 32k–49k vocabulary (as in SmolLM2) cuts the per-token LM-head matmul 3–5× and shrinks the files. This matters more than any runtime flag on Celerons.
5. **Split thread counts.** Generation is memory-bound and prompt processing is compute-bound, so use different counts for each. On Pi 5, decode peaked at 2 threads and prefill at 4 [10]. Defaults: `n_threads = max(1, physical_cores // 2)` on ARM and `physical_cores` on x86, with `n_threads_batch = physical_cores`. Never count hyperthreads. Let users override with `ojas --threads`.
6. **Use mmap and avoid mlock.** Keep mmap on (the default) so pages load lazily and are shared. Leave mlock off: on a 2 GB machine it risks OOM.
7. **Skip speculative decoding.** At 100M–600M there is no meaningfully smaller draft model, and with 60-token answers verification overhead eats the gains. n-gram/lookup decoding is free but rarely hits on novel short answers.
8. **Stream tokens.** Perceived latency is time to first token. Print tokens as they come.

## 5. Hardware tiers (60-token answer, cached system prompt, ~30-token question; all est.)

| Tier | Example | RAM | CPU features | Model / quant | TTFT | Total |
|---|---|---|---|---|---|---|
| T0 floor | Celeron N2840/N3350 | 2–4 GB | SSE4.2, no AVX | 100M Q4_0 | 0.5–1.5 s | 4–8 s |
| T1 | Celeron J4125, Pi 4 | 2–4 GB | SSE4.2 / NEON (no dotprod) | 360M Q4_0 | 0.5–1 s | 5–8 s |
| T2 | Pi 5, AVX2 laptops (2015+) | 4–8 GB | NEON+dotprod / AVX2 | 360M Q8_0 or 600M Q4_0 | 0.1–0.3 s | 1.5–2.5 s |
| T3 | Apple M-series 8 GB | 8 GB | Metal | 600M–1B Q8_0 | <0.1 s | <0.5 s |
| Phone (opt.) | Termux, SD 8xx | 4+ GB | NEON (+dotprod) | 360M Q4_0 | 0.2–0.5 s | 2–4 s |

## Sources
1. Intel ARK, Celeron J4125: https://www.intel.com/content/www/us/en/products/sku/197305/intel-celeron-processor-j4125-4m-cache-up-to-2-70-ghz/specifications.html
2. ggml x86 quant kernels: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c
3. ggml CPU variants (CMake): https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/CMakeLists.txt
4. llama.cpp release workflow: https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/release.yml
5. llama-cpp-python README: https://github.com/abetlen/llama-cpp-python
6. llama-cpp-python issue #2069: https://github.com/abetlen/llama-cpp-python/issues/2069
7. Pre-AVX2 ORT report (third party): https://cdn.jsdelivr.net/gh/syncable-dev/memtrace-public@main/docs/pre-avx2-cpus.md
8. onnxruntime-genai on PyPI: https://pypi.org/project/onnxruntime-genai/
9. CTranslate2 installation: https://opennmt.net/CTranslate2/installation.html
10. llama.cpp discussion #30069 (Arm CPUs, Pi 5): https://github.com/ggml-org/llama.cpp/discussions/30069
11. Pi 5 TinyLlama: https://tinyweights.dev/posts/run-llms-raspberry-pi-5/
12. Stratosphere Pi 5 study: https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html
13. DFRobot Pi 5: https://www.dfrobot.com/blog-15784.html
14. Pi 4/5 model survey: https://simeononsecurity.com/articles/ai-models-raspberry-pi-4-5/
15. llama.cpp on legacy hardware: https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html
16. SmolLM-360M-Instruct card (4-bit caveat): https://huggingface.co/mav23/SmolLM-360M-Instruct-GGUF
17. ggml LTO / SIGILL fix: https://app.semanticdiff.com/gh/ggml-org/llama.cpp/commit/6369be07359d03723f38c0a4a014ff0f698a0738
18. bartowski on IQ4_NL/Q4_0 ARM repacking: https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
