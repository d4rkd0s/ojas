# Input-size study (workstream A)

Measures how decision latency and accuracy change with input length (128 to 8k tokens) for
`nano` (SmolLM2-135M-Instruct) and `mini` (SmolLM2-360M-Instruct). The findings are in
[docs/INPUT_SIZE.md](../../docs/INPUT_SIZE.md). Everything here is CC0-1.0.

| File | What it does |
|---|---|
| `probe.py` | CC0 probes labelled by construction (no teacher): yes/no gate items with one decisive fact in a config, log or diff, padded with realistic distractors to a target token length at depth 0.1, 0.5 or 0.9; a 4-way key-lookup probe; and padding for caller-supplied gate JSONL (contract schema). |
| `scorers.py` | One-pass option scoring: prefill once into a KV cache, score each `option<|im_end|>` against it, rewind. `MLXScorer` (Metal or CUDA) and `LlamaCppScorer` (llama-cpp-python, CPU). Both follow `ojas.core.Backend`. |
| `run_study.py` | `latency` and `accuracy` modes; writes one JSON per run to `results/`. |
| `selfcheck.py` | Checks cached option scores against a full uncached forward. Exact in fp32 (max diff 1e-5); fp16 and bf16 differ by up to about 0.04 and 0.18 nats. |
| `report.py` | Renders `results/*.json` as the Markdown tables in docs/INPUT_SIZE.md. |
| `check_gguf.py` | Fails if a GGUF's `rope.freq_base` differs from the HF config's `rope_theta`. An older converter under transformers 5.x silently drops it, and llama.cpp then uses 10000 instead of 100000; p(yes) was off by 0.18 on average at 512 tokens. Run it on every export. |
| `box_setup.sh` | Box (Linux): builds llama-cpp-python 0.3.37 twice (native, and SSE-only with no AVX/AVX2/FMA/F16C/AVX512), converts both models to F16/Q8_0/Q4_0 GGUF (converter pinned to transformers<5, each file checked by `check_gguf.py`). |
| `box_gpu.sh`, `box_gpu_fill.sh`, `box_lookup2.sh`, `box_cpu.sh`, `box_cpu_fa.sh` | The runs behind the results, resumable. CPU timings hold `/tmp/ojas-cpu.lock`. `box_cpu.sh` also runs the GGUF-vs-fp16 agreement runs and the QEMU Westmere self-check; `box_cpu_fa.sh` repeats three CPU tiers with flash attention; `box_lookup2.sh` runs the lookup probe on the T4 (results `lookup2-*`; the pre-fix runs are in `results/superseded/`). |

## Rerun it

Mac (MLX, one model at a time):

```
PYTHONPATH=src perl -e 'alarm shift; exec @ARGV' 1200 .venv/bin/python scripts/input_size/run_study.py \
  latency --backend mlx --model HuggingFaceTB/SmolLM2-135M-Instruct --out /tmp/lat-mac-nano.json
```

Box (from the Mac, in the worktree):

```
rsync -az -e "ssh -i ~/.ssh/ojas-ec2" --exclude .venv --exclude .git ./ ubuntu@$(bin/ojas-box ip):ws-a/
bin/ojas-box ssh 'cd ~/ws-a && timeout 3600 bash scripts/input_size/box_setup.sh 2>&1 | head -c 20m > setup.log'
bin/ojas-box ssh 'cd ~/ws-a && (setsid nohup timeout 5400 bash -c "bash scripts/input_size/box_gpu.sh 2>&1 | head -c 20m > gpu.log" </dev/null >/dev/null 2>&1 &)'
bin/ojas-box ssh 'cd ~/ws-a && (setsid nohup timeout 10800 bash -c "bash scripts/input_size/box_cpu.sh 2>&1 | head -c 20m > cpu.log" </dev/null >/dev/null 2>&1 &)'
```

Use `setsid nohup` or `timeout` rather than `systemd-run --user`: user lingering is off on the box,
so a `--user` unit is stopped when the SSH session that started it ends.

## Pass 2: rerun accuracy with the trained gate

The runner takes any model directory (`--backend mlx`) or GGUF file (`--backend llamacpp`), and
`--items` takes contract-schema gate JSONL. Each item's question stays first. Its own context is
kept whole and placed at depth 0.1, 0.5 or 0.9 among generic config, log and diff distractors:

```
python scripts/input_size/run_study.py accuracy --backend mlx --model models/ojas-gate-nano \
  --items data/v1/test.jsonl --n 300 --threshold <tuned> --keep-items \
  --label "T4 MLX fp16 ojas-gate-nano, gate test" --out scripts/input_size/results/acc2-gpu-nano.json
python scripts/input_size/run_study.py accuracy --probe yesno ...   # the CC0 probe, same flags
```

Items with `"answer": "Ambiguous Input"` are counted in the abstain rate and left out of accuracy.
Items already longer than a target length are kept unpadded and marked `over_target`.
