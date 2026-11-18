# Input size: how long can a question be?

Workstream A, pass 1, measured 2026-11-18. The MISSION target is under 1 second per decision on any
machine, with an input limit we measured rather than guessed. This page has the measurements and a
**provisional** safe maximum per tier. It stays provisional until pass 2 reruns accuracy with the
trained gate (workstream C); latency will not change much, since training changes the weights and
not the shape of the compute.

Raw numbers: `scripts/input_size/results/*.json`. Tables: `python scripts/input_size/report.py`.
How to rerun: [scripts/input_size/README.md](../scripts/input_size/README.md).

## Answer (provisional)

**Safe maximum input: 512 tokens** (whole prompt, about 470 tokens of question and context after
the 41-token template). On weak CPUs the 1-second goal sets a much lower limit than quality does.

| Tier | Under 1 s up to | Quality limit (pass 1) | **Provisional safe max** |
|---|---|---|---|
| GPU (T4, MLX fp16), nano and mini | 4k (nano 442 ms, mini 674 ms) | 512 | **512** (revisit 1k in pass 2) |
| Mac (A18 Pro, MLX), nano | 1k (511 ms) | 512 | **512** |
| Mac (A18 Pro, MLX), mini | 1k (904 ms, little headroom) | 512 | **512** |
| x86 CPU, AVX2/AVX-512, 2 cores, nano Q4_0, flash attention † | 256 (462 ms) | 512 | **256** (512 takes 1.4 s); maybe 512 with upstream llama.cpp ‡ |
| x86 CPU, 2 cores, mini Q4_0 † | 128 (639 ms) | 512 | **128** (256 takes 1.3 s) |
| x86 CPU, 1 core, nano Q4_0 † | 128 (559 ms) | 512 | **128** |
| SSE-only Celeron stand-in, 2 threads, nano Q4_0, flash attention † | none (128 takes 1.1 s) | 512 | **misses 1 s at every length** |

† **CPU limits are for llama-cpp-python 0.3.37, not for llama.cpp itself.** Every CPU number on this
page went through that binding. Upstream `llama-bench` (llama.cpp ff6b8d1, same host, same GGUF)
prefills nano Q4_0 at 560 tokens/s on 2 threads and 629 on 4 at 512 tokens
(`results/llama-bench-ref.md`), which is about 0.9 s and 0.8 s for our 505-token prompt. Through the
binding the same prompt took 1.59 s and 1.39 s, so the binding path is 1.7 to 1.9 times slower here.
‡ With upstream llama.cpp (or a binding that matches it) the 2-core nano Q4_0 tier would *probably*
reach 512 tokens just under 1 s (projected 0.9 s prefill plus about 25 ms of option scoring). That is
a projection from llama-bench prefill rates, not an end-to-end measurement; workstream F's runtime
should be timed with `run_study.py latency` before the limit is raised. The cause of the gap was
not isolated (batch size, thread pool, KV-cache handling and the Python call path are candidates).

**Why 512 for quality.** The untrained models cannot answer the yes/no probe at any length (they
answer "yes" or "no" to everything), so pass 1 uses the 4-way lookup probe as the proxy. Mini
finds the fact 80 % of the time at 128 tokens, 79 % at 256 and 75 % at 512. It then falls to 57 %
at 1k, 31 % at 2k and chance (25 %) from 4k. Facts in the middle of the context are lost first.
These are the rerun numbers after a probe fix (see "Lookup probe fix" below); the drop past 512
is a length effect, not a probe artifact.
Nano cannot do the lookup at any length, so its limit is inherited from mini until the trained
gate is measured.

**What this means for the mission.** "Under 1 second on any machine, old SSE-only Celerons
included" is not met by the 135M model through llama.cpp. On the SSE-only build the best case
(nano, Q4_0, 2 threads, flash attention) takes 1.1 s for a 128-token prompt on a 2.5 GHz Xeon
core. A real Celeron N2840 or N3350 is likely 2 to 4 times slower. Prefill is the cost (about
100 tokens per second there), not option scoring (about 50 to 100 ms). Ways to close the gap, roughly in
order of payoff:
1. **Cache the constant prompt prefix.** The system line is the same for every gate call, about 30
   of the 41 template tokens. Keeping its KV state removes about a quarter of the work at
   128 tokens.
2. **Turn on flash attention in the CPU backend.** It cut the SSE-only nano latency by 35 % at
   128 tokens and 51 % at 512. With AVX-512 it saved 11 to 26 % at most lengths (none for nano
   at 512).
3. **Prefer Q4_0 on CPUs.** It beat Q8_0 at every thread count (SSE-only: 1.7 s vs 2.6 s at
   128 tokens, 2 threads); Q8_0 is especially slow without AVX.
4. **Set the Celeron promise per call, not per machine.** On SSE-only hardware, answer short
   questions (one log line, a short diff hunk) and refuse longer ones with a clear message, or
   plan the from-scratch ~60M Ojas-pico (PLAN.md) for that tier.


## Method

**What one decision costs.** The served prompt (`ojas.prompt.build_prompt`: system line, question,
packed context, assistant header) is prefilled once into a KV cache. Each option is then scored as
`option<|im_end|>` against that cache, and the cache is rewound. For yes/no this is the prefill plus
two one-token forwards. Latency is wall time from tokenizing to having both log-probs: the median
of 3 (CPU) to 7 (GPU) repeats after one warm-up. Model load time is not included.
`selfcheck.py` confirms the cached scores equal a full uncached forward: max difference 1e-5 in
fp32, 0.04 nats in fp16 (T4) and 0.18 in bf16 (Mac). llama.cpp F16 gives the same normalised
p(yes) as MLX fp32 (0.69 vs 0.69 on one test prompt).

**Lengths** are whole-prompt token counts: 128, 256, 512, 1k, 2k, 4k and "8k" (8184, so the
prompt plus option tokens stays inside SmolLM2's 8192-position window).

**Tiers measured**

| Tier | Hardware | Runtime |
|---|---|---|
| GPU | EC2 g4dn.xlarge, Tesla T4 16 GB | MLX 0.31.3 CUDA, weights cast to fp16 (the T4 has no bf16) |
| Mac | Logan's MacBook (Apple A18 Pro, 8 GB) | MLX on Metal, bf16 |
| CPU | the same EC2 host: Xeon with AVX-512, 4 vCPU | llama-cpp-python 0.3.37 native build, GGUF Q8_0 and Q4_0, 1, 2 and 4 threads |
| Celeron stand-in | the same Xeon, 1 and 2 threads | llama-cpp-python 0.3.37 built SSE-only (`GGML_NATIVE=OFF`, AVX, AVX2, FMA, F16C, AVX-512 all off) |

GGUFs were converted from the Hugging Face weights with the `convert_hf_to_gguf.py` vendored in
llama-cpp-python 0.3.16 (F16), then quantised with that tree's `llama-quantize`.

**Accuracy probes** (CC0, generated by `probe.py` and labelled by construction, so no teacher model
and no Claude or GPT output is involved):

1. *Yes/no gate probe.* One decisive fact sits in packed context of one of three kinds: a config
   ("is `key` set to N?" or "greater than T?"), a journal log ("does it contain an ERROR-level line
   from `svc`?"; the no-case has a WARN line from that service), or a diff ("does it delete
   function `fn`?"; the no-case edits the function's body). Distractors of the same kind (other
   keys, other services' errors, other functions' hunks) pad the context to the target length, with
   the fact at depth 0.1, 0.5 or 0.9. Items are balanced: kind × depth × answer, 150 per length.
   Item *i* asks the same question at every length; only the padding changes. A test re-derives
   every label from the text with an independent oracle.
2. *4-way lookup probe.* "In this config, what is `key` set to?", with four 3-digit options. The
   true value and three decoys are each the value of a key somewhere in the same config, and every
   other value is non-numeric. The asked key and the three decoy keys each occur exactly once
   (a test checks this at 512 to 8k tokens). Untrained base models can solve this by copying, so it shows how
   length and depth erode *finding the fact* before any training. Chance is 0.25.

Base models score the yes/no probe at chance; that was expected. The harness exists so pass 2 can
rerun it on the trained gate (`--model`), and on real gate items (`--items data/v1/test.jsonl`).

## Results

Generated by `python scripts/input_size/report.py` from `scripts/input_size/results/`. A dash means
the sweep stopped climbing after a length passed 10 s (CPU) or was not run.

What the numbers say:
- **Prefill dominates.** Scoring the two one-token options costs 17 to 280 ms on CPU (it grows with
  context length and shrinks with threads) and 29 to 58 ms on the T4. Everything else is reading the prompt, which grows faster than linearly on CPU: nano Q4_0
  at 4 threads reads 370 tokens/s at 512 tokens but 220 at 2k, because attention cost grows with
  length. Flash attention recovers part of that.
- **This EC2 CPU is modest.** A g4dn.xlarge's 4 vCPUs are 2 physical Cascade Lake cores at
  2.5 GHz, so 4 threads gain little over 2. As a cross-check, upstream `llama-bench` (llama.cpp
  ff6b8d1) reads 204 tokens/s single-threaded for nano Q8_0 at 512 tokens, against 116 to 140
  through llama-cpp-python 0.3.37 here (`results/llama-bench-ref.md`); for nano Q4_0 at 2 and 4
  threads the gap is 1.7 to 1.9 times. So the binding, not only the hardware, sets the CPU numbers
  on this page; see the † note under the answer table. A modern 8-core laptop would also be several
  times faster.
- **Q4_0 is faster than Q8_0 on every CPU tier** but moves probabilities more (next table).
  F16 GGUF matches MLX fp16 to 0.001.
- **Intermittent GPU OOM at 8k.** On the T4, MLX-CUDA ran out of memory at 8k in several runs:
  nano's first yes/no and lookup runs (one ended with "illegal memory access", even with 14.9 GB
  free), and the fixed lookup rerun for mini (29 of 150 items, on an idle T4). Nano's fixed lookup
  rerun finished all 150 items at 8k. Since it hits both models and not every run, it looks like
  an MLX-CUDA allocator problem at 8k, not real memory pressure and not specific to nano's shape.
  The nano 8k yes/no points were measured on the Mac (n = 60). Anyone running 8k on the T4 should
  expect retries.
- **The yes/no probe is at chance for both base models.** They answer the same thing to almost
  everything (nano "yes" at every length; mini "no" up to 512 tokens, drifting to "yes" from 1k), so AUC stays near 0.5. Pass 2
  with the trained gate is what will show how gate accuracy decays with length.

### Latency (median of repeats; prompt prefill plus two option scores; bold = over 1 s)

| Tier | 128 | 256 | 512 | 1k | 2k | 4k | 8k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Xeon AVX512 mini Q8_0 4t, flash attn | 788 ms | **1.6 s** | **3.3 s** | **7.0 s** | **16.2 s** | — | — |
| Xeon AVX512 nano Q4_0 4t, flash attn | 217 ms | 462 ms | **1.4 s** | **2.8 s** | **7.8 s** | **26.7 s** | — |
| Xeon AVX512 mini Q4_0 1t | **1.4 s** | **2.7 s** | **6.8 s** | **16.1 s** | — | — | — |
| Xeon AVX512 mini Q4_0 2t | 739 ms | **1.5 s** | **3.6 s** | **8.5 s** | **22.7 s** | — | — |
| Xeon AVX512 mini Q4_0 4t | 639 ms | **1.3 s** | **3.1 s** | **7.3 s** | **19.2 s** | — | — |
| Xeon AVX512 mini Q8_0 1t | **1.9 s** | **3.8 s** | **8.8 s** | **20.1 s** | — | — | — |
| Xeon AVX512 mini Q8_0 2t | 990 ms | **2.0 s** | **4.6 s** | **10.4 s** | — | — | — |
| Xeon AVX512 mini Q8_0 4t | 888 ms | **1.8 s** | **4.1 s** | **9.4 s** | **24.7 s** | — | — |
| Xeon AVX512 nano Q4_0 1t | 559 ms | **1.1 s** | **3.0 s** | **7.4 s** | **20.9 s** | — | — |
| Xeon AVX512 nano Q4_0 2t | 310 ms | 614 ms | **1.6 s** | **4.0 s** | **11.0 s** | — | — |
| Xeon AVX512 nano Q4_0 4t | 284 ms | 544 ms | **1.4 s** | **3.4 s** | **9.4 s** | **29.0 s** | — |
| Xeon AVX512 nano Q8_0 1t | 784 ms | **1.6 s** | **4.4 s** | **8.9 s** | **26.5 s** | — | — |
| Xeon AVX512 nano Q8_0 2t | 399 ms | **1.3 s** | **2.1 s** | **4.6 s** | **14.4 s** | — | — |
| Xeon AVX512 nano Q8_0 4t | 347 ms | 686 ms | **1.6 s** | **4.0 s** | **10.4 s** | — | — |
| T4 MLX fp16 mini | 67 ms | 114 ms | 102 ms | 138 ms | 303 ms | 674 ms | **1.8 s** |
| T4 MLX fp16 nano | 67 ms | 59 ms | 85 ms | 100 ms | 200 ms | 442 ms | **1.1 s** |
| Mac MLX bf16 mini | 123 ms | 210 ms | 413 ms | 904 ms | **2.1 s** | **7.5 s** | **14.5 s** |
| Mac MLX bf16 nano | 70 ms | 177 ms | 251 ms | 511 ms | **1.2 s** | **2.8 s** | **7.0 s** |
| SSE-only build nano Q4_0 2t, flash attn | **1.1 s** | **2.3 s** | **4.6 s** | **10.1 s** | — | — | — |
| SSE-only build mini Q4_0 1t (Celeron stand-in) | **7.6 s** | **16.0 s** | — | — | — | — | — |
| SSE-only build mini Q4_0 2t (Celeron stand-in) | **3.9 s** | **8.1 s** | **20.5 s** | — | — | — | — |
| SSE-only build mini Q8_0 1t (Celeron stand-in) | **13.5 s** | — | — | — | — | — | — |
| SSE-only build mini Q8_0 2t (Celeron stand-in) | **6.8 s** | **14.2 s** | — | — | — | — | — |
| SSE-only build nano Q4_0 1t (Celeron stand-in) | **3.3 s** | **6.8 s** | **18.4 s** | — | — | — | — |
| SSE-only build nano Q4_0 2t (Celeron stand-in) | **1.7 s** | **3.5 s** | **9.4 s** | **23.8 s** | — | — | — |
| SSE-only build nano Q8_0 1t (Celeron stand-in) | **5.2 s** | **10.8 s** | — | — | — | — | — |
| SSE-only build nano Q8_0 2t (Celeron stand-in) | **2.6 s** | **5.4 s** | **14.1 s** | — | — | — | — | 

| Tier | prefill tok/s @512 | @2k | option scoring ms | peak mem MB | load avg at start |
|---|---:|---:|---:|---:|---|
| Xeon AVX512 mini Q8_0 4t, flash attn | 158 | 127 | 60 | 788 | 4.29 |
| Xeon AVX512 nano Q4_0 4t, flash attn | 446 | 264 | 21 | 412 | 1.77 |
| Xeon AVX512 mini Q4_0 1t | 76 | — | 83 | 823 | 2.26 |
| Xeon AVX512 mini Q4_0 2t | 143 | 90 | 50 | 855 | 3.86 |
| Xeon AVX512 mini Q4_0 4t | 168 | 107 | 39 | 855 | 1.34 |
| Xeon AVX512 mini Q8_0 1t | 58 | — | 115 | 805 | 3.02 |
| Xeon AVX512 mini Q8_0 2t | 112 | — | 67 | 805 | 4.45 |
| Xeon AVX512 mini Q8_0 4t | 123 | 83 | 51 | 838 | 1.16 |
| Xeon AVX512 nano Q4_0 1t | 173 | 98 | 38 | 441 | 3.55 |
| Xeon AVX512 nano Q4_0 2t | 323 | 187 | 23 | 441 | 4.18 |
| Xeon AVX512 nano Q4_0 4t | 370 | 220 | 20 | 480 | 3.3 |
| Xeon AVX512 nano Q8_0 1t | 116 | 78 | 68 | 435 | 3.64 |
| Xeon AVX512 nano Q8_0 2t | 247 | 143 | 31 | 435 | 4.21 |
| Xeon AVX512 nano Q8_0 4t | 314 | 198 | 24 | 434 | 3.38 |
| T4 MLX fp16 mini | 10,496 | 8,634 | 46 | 2,084 | 8.75 |
| T4 MLX fp16 nano | 11,405 | 14,666 | 29 | 1,622 | 9.15 |
| Mac MLX bf16 mini | 1,354 | 1,003 | 41 | 1,727 | 3.93 |
| Mac MLX bf16 nano | 2,390 | 1,848 | 45 | 1,025 | 14.85 |
| SSE-only build nano Q4_0 2t, flash attn | 111 | — | 58 | 352 | 3.88 |
| SSE-only build mini Q4_0 1t (Celeron stand-in) | — | — | — | 628 | 1.94 |
| SSE-only build mini Q4_0 2t (Celeron stand-in) | 25 | — | 109 | 639 | 1.32 |
| SSE-only build mini Q8_0 1t (Celeron stand-in) | — | — | — | 771 | 1.93 |
| SSE-only build mini Q8_0 2t (Celeron stand-in) | — | — | — | 778 | 1.21 |
| SSE-only build nano Q4_0 1t (Celeron stand-in) | 28 | — | 97 | 354 | 2.05 |
| SSE-only build nano Q4_0 2t (Celeron stand-in) | 54 | — | 54 | 364 | 1.34 |
| SSE-only build nano Q8_0 1t (Celeron stand-in) | — | — | — | 397 | 3.1 |
| SSE-only build nano Q8_0 2t (Celeron stand-in) | 36 | — | 77 | 404 | 3.35 | 

| Tier | longest measured input under 1 s |
|---|---:|
| Xeon AVX512 mini Q8_0 4t, flash attn | 128 |
| Xeon AVX512 nano Q4_0 4t, flash attn | 256 |
| Xeon AVX512 mini Q4_0 1t | none |
| Xeon AVX512 mini Q4_0 2t | 128 |
| Xeon AVX512 mini Q4_0 4t | 128 |
| Xeon AVX512 mini Q8_0 1t | none |
| Xeon AVX512 mini Q8_0 2t | 128 |
| Xeon AVX512 mini Q8_0 4t | 128 |
| Xeon AVX512 nano Q4_0 1t | 128 |
| Xeon AVX512 nano Q4_0 2t | 256 |
| Xeon AVX512 nano Q4_0 4t | 256 |
| Xeon AVX512 nano Q8_0 1t | 128 |
| Xeon AVX512 nano Q8_0 2t | 128 |
| Xeon AVX512 nano Q8_0 4t | 256 |
| T4 MLX fp16 mini | 4k |
| T4 MLX fp16 nano | 4k |
| Mac MLX bf16 mini | 1k |
| Mac MLX bf16 nano | 1k |
| SSE-only build nano Q4_0 2t, flash attn | none |
| SSE-only build mini Q4_0 1t (Celeron stand-in) | none |
| SSE-only build mini Q4_0 2t (Celeron stand-in) | none |
| SSE-only build mini Q8_0 1t (Celeron stand-in) | none |
| SSE-only build mini Q8_0 2t (Celeron stand-in) | none |
| SSE-only build nano Q4_0 1t (Celeron stand-in) | none |
| SSE-only build nano Q4_0 2t (Celeron stand-in) | none |
| SSE-only build nano Q8_0 1t (Celeron stand-in) | none |
| SSE-only build nano Q8_0 2t (Celeron stand-in) | none | 

### Accuracy versus length

**T4 MLX fp16 mini** (n per length = 150, threshold 0.6)

| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 128 | 0.500 | 0.00 | 0.564 | 0.503 | 0.385 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 76 |
| 256 | 0.500 | 0.00 | 0.481 | 0.496 | 0.351 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 72 |
| 512 | 0.493 | 0.06 | 0.496 | 0.502 | 0.343 | 0.46 / 0.48 / 0.54 | 0.50 / 0.50 / 0.48 | 80 |
| 1k | 0.500 | 0.32 | 0.487 | 0.498 | 0.347 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 132 |
| 2k | 0.520 | 0.69 | 0.515 | 0.504 | 0.294 | 0.46 / 0.56 / 0.54 | 0.52 / 0.54 / 0.50 | 470 |
| 4k | 0.513 | 0.99 | 0.534 | 0.508 | 0.329 | 0.52 / 0.50 / 0.52 | 0.50 / 0.54 / 0.50 | 1012 |
| 8k | 0.473 | 0.60 | 0.497 | 0.500 | 0.286 | 0.48 / 0.44 / 0.50 | 0.43 / 0.50 / 0.50 | 1774 |

**T4 MLX fp16 nano** (n per length = 150, threshold 0.6)

| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 128 | 0.500 | 1.00 | 0.458 | 0.493 | 0.343 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 93 |
| 256 | 0.500 | 1.00 | 0.498 | 0.499 | 0.344 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 103 |
| 512 | 0.500 | 1.00 | 0.526 | 0.503 | 0.346 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 106 |
| 1k | 0.500 | 1.00 | 0.511 | 0.503 | 0.373 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 164 |
| 2k | 0.500 | 1.00 | 0.496 | 0.500 | 0.383 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 258 |
| 4k | 0.500 | 1.00 | 0.429 | 0.497 | 0.448 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 693 |
| 8k | error: cudaMallocAsync(&data, size, stream) failed: out of memory |||||||

**Mac MLX bf16 nano, yes/no, 8k (T4 run crashed)** (n per length = 60, threshold 0.6)

| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 8k | 0.500 | 0.73 | 0.506 | 0.504 | 0.295 | 0.45 / 0.60 / 0.45 | 0.42 / 0.61 / 0.50 | 5082 |

**T4 MLX fp16 mini, 4-way lookup (unique keys)** (n per length = 150, threshold None)

| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 128 | 0.800 | — | — | 0.573 | 0.228 | 0.76 / 0.74 / 0.90 | — | 53 |
| 256 | 0.787 | — | — | 0.548 | 0.252 | 0.76 / 0.72 / 0.88 | — | 58 |
| 512 | 0.747 | — | — | 0.497 | 0.295 | 0.78 / 0.70 / 0.76 | — | 69 |
| 1k | 0.573 | — | — | 0.398 | 0.401 | 0.62 / 0.46 / 0.64 | — | 125 |
| 2k | 0.307 | — | — | 0.279 | 0.569 | 0.32 / 0.20 / 0.40 | — | 231 |
| 4k | 0.253 | — | — | 0.252 | 0.661 | 0.28 / 0.18 / 0.30 | — | 561 |
| 8k | 0.264 | — | — | 0.249 | 0.638 | 0.27 / 0.20 / 0.33 | — | 1658 |

**T4 MLX fp16 nano, 4-way lookup (unique keys)** (n per length = 150, threshold None)

| Length | accuracy | yes-rate | AUC p(yes) | mean p(correct) | Brier | acc @depth .1 / .5 / .9 | acc config / log / diff | median ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 128 | 0.273 | — | — | 0.278 | 0.586 | 0.18 / 0.28 / 0.36 | — | 49 |
| 256 | 0.207 | — | — | 0.224 | 0.653 | 0.14 / 0.18 / 0.30 | — | 49 |
| 512 | 0.200 | — | — | 0.219 | 0.659 | 0.14 / 0.18 / 0.28 | — | 54 |
| 1k | 0.193 | — | — | 0.214 | 0.657 | 0.16 / 0.24 / 0.18 | — | 78 |
| 2k | 0.160 | — | — | 0.179 | 0.736 | 0.20 / 0.04 / 0.24 | — | 141 |
| 4k | 0.220 | — | — | 0.228 | 0.683 | 0.30 / 0.12 / 0.24 | — | 327 |
| 8k | 0.340 | — | — | 0.343 | 0.557 | 0.42 / 0.30 / 0.30 | — | 1984 |

At 8k, mini scored 121 of 150 items: the other 29 hit MLX-CUDA out-of-memory on an otherwise idle
T4 (0 MiB used before the run). Nano completed all 150 at 8k this time.

### Quantisation agreement with fp16 (same 60 yes/no probe items at 512 tokens)

| GGUF run | length | items | same top answer as fp16 | mean abs diff p(yes) | max abs diff p(yes) |
|---|---:|---:|---:|---:|---:|
| CPU GGUF mini F16 | 512 | 60 | 1.00 | 0.001 | 0.007 |
| CPU GGUF mini Q4_0 | 512 | 60 | 1.00 | 0.068 | 0.275 |
| CPU GGUF mini Q8_0 | 512 | 60 | 0.98 | 0.024 | 0.079 |
| CPU GGUF nano F16 | 512 | 60 | 1.00 | 0.001 | 0.005 |
| CPU GGUF nano Q4_0 | 512 | 60 | 0.95 | 0.127 | 0.272 |
| CPU GGUF nano Q8_0 | 512 | 60 | 1.00 | 0.019 | 0.062 |


Nano scores 0.34 at 8k (n = 150, about two and a half standard errors above chance) while it is
at or below chance at every shorter length; the superseded Mac run saw the same (0.38, n = 60).
This was not investigated; read it as an option or position bias at extreme length, not as
retrieval, until the trained gate is measured.

**Lookup probe fix (2026-11-18).** The verifier found that the first lookup runs were
contaminated: the numeric-free padding drew keys without excluding the asked key, so some items
repeated it later with a text value, and under YAML last-wins those items had no correct option.
The share grew with length: 16 of 150 items at 512 tokens, 44 at 1k, 78 at 2k. On those runs mini
scored 0.56 / 0.41 / 0.26 on the contaminated items against 0.75 / 0.65 / 0.38 on the clean ones,
which suggested the length curve might be partly an artifact. `probe.py` now excludes the asked key
and the decoy keys from padding, and a test asserts each occurs once. The rerun on the T4 (same
seeds, same questions, 0 duplicated keys when regenerated with the real tokenizer, 0 id/answer/token
mismatches against the result files) gives mini 0.800 / 0.787 / 0.747 / 0.573 / 0.307 / 0.253 at
128 to 4k, against 0.800 / 0.787 / 0.727 / 0.580 / 0.313 / 0.253 before. Per item, the formerly
contaminated items stay hard once fixed (0.62 / 0.43 / 0.27 at 512 / 1k / 2k, against 0.56 / 0.41 /
0.26 before), and the always-clean items score as before (0.76 / 0.63 / 0.35). So the duplicate
key was not what made those items fail, and the old "clean subset" curve was not a fair sample of
the item set; why those particular items are harder was not investigated. The curve stands and the
512-token quality limit is unchanged. The old runs are kept in
`results/superseded/` and are not in these tables.

**Quantisation and the abstain threshold.** Q8_0 keeps p(yes) within 0.02 to 0.03 of fp16 on
average. Q4_0 shifts it by 0.07 (mini) to 0.13 (nano), and changes the top answer on 5 % of
nano items. A threshold tuned on fp16 will not abstain in the same places under Q4_0. Pass 2 and
workstream D should measure calibration and abstain rate per quantisation, and tune the Q4_0
threshold separately if they differ.


## Caveats

- **The box was shared.** Other workstreams ran vLLM teachers on the same T4 (up to 11 GB) and
  builds on the same 4 vCPUs. CPU timings hold `/tmp/ojas-cpu.lock`, so no two workers time at
  once, but untimed jobs still ran. Each result file records the load average at start and end.
  Where vLLM held most of the GPU, 8k runs hit out-of-memory; they were rerun when memory was free
  (`box_gpu_fill.sh`, merged by `report.py`).
- **The Mac was shared too.** The nano Mac run started at load average 14.9 (other workers), the
  mini run at 3.9. Treat Mac numbers as an upper bound.
- **The Celeron stand-in is indicative.** An SSE-only build on a modern Xeon core still has the
  Xeon's clock, caches and memory bandwidth. A Celeron N2840 at 2.16 GHz with single-channel
  DDR3L is likely 2 to 4 times slower again. Under `qemu-x86_64 -cpu Westmere` (SSE4.2, no AVX)
  the SSE-only build loads nano Q4_0 and scores a probe item, with cached and full scoring equal
  (`results/qemu-westmere-selfcheck.txt`), so the scoring path uses no AVX. That run used one
  ~70-token item; a first attempt with four 300-token items hit its 25-minute limit under
  emulation without an illegal-instruction fault. QEMU says nothing about speed.
- **The CPU latency sweeps ran on GGUFs that lacked `rope.freq_base`** (fixed afterwards, see
  `check_gguf.py`). The rope base is one scalar in the same computation, so timings are unaffected.
  All CPU probabilities in this page (the agreement table) come from the fixed files.
- **Accuracy here is the base model's.** The yes/no numbers carry no information about the trained
  gate; the lookup numbers are a proxy for "can the model still find the fact".
