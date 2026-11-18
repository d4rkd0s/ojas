#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Follow-up to box_cpu.sh: the same CPU latency sweep with llama.cpp flash attention on, for the
# tiers where it matters most. Waits for box_cpu.sh; resumable; holds /tmp/ojas-cpu.lock.
set -uo pipefail
cd "$HOME/ws-a"
export PYTHONPATH=src
R=scripts/input_size/results
while pgrep -f "bash scripts/input_size/box_cpu.sh" >/dev/null; do sleep 20; done
run() {  # out venv gguf threads label
  [ -f "$R/$1.json" ] && grep -q '"complete": true' "$R/$1.json" && return
  flock /tmp/ojas-cpu.lock timeout 1500 "$2/bin/python" scripts/input_size/run_study.py latency \
    --backend llamacpp --flash-attn --model "gguf/$3" --threads "$4" --reps 3 --max-seconds 10 \
    --label "$5" --out "$R/$1.json"
}
run lat-cpu-fa-nano-Q4_0-t4 venv-cpu smollm2-135M-instruct-Q4_0.gguf 4 "Xeon AVX512 nano Q4_0 4t, flash attn"
run lat-cpu-fa-mini-Q8_0-t4 venv-cpu smollm2-360M-instruct-Q8_0.gguf 4 "Xeon AVX512 mini Q8_0 4t, flash attn"
run lat-sse-fa-nano-Q4_0-t2 venv-sse smollm2-135M-instruct-Q4_0.gguf 2 "SSE-only build nano Q4_0 2t, flash attn"
echo FA_DONE
