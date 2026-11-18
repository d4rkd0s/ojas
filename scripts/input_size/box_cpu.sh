#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# CPU tiers on the box (llama.cpp via llama-cpp-python), after box_setup.sh. Resumable: an
# existing result file is skipped. Every timing holds /tmp/ojas-cpu.lock so two workers never
# time at once. Run detached under a hard limit, log capped:
#   setsid nohup timeout 7200 bash scripts/input_size/box_cpu.sh 2>&1 | head -c 20m > cpu.log &
set -uo pipefail
cd "$HOME/ws-a"
export PYTHONPATH=src  # leave OMP_WAIT_POLICY unset: PASSIVE costs ~30% at 4 threads
R=scripts/input_size/results
MAXS="${MAXS:-10}"
# never time while this study's own GPU job runs (it keeps one host core busy)
while pgrep -f "bash scripts/input_size/box_gpu.sh" >/dev/null; do sleep 20; done   # stop climbing a tier once its median passes this many seconds
run() {  # out venv gguf threads label
  [ -f "$R/$1.json" ] && grep -q '"complete": true' "$R/$1.json" && return
  flock /tmp/ojas-cpu.lock timeout 1500 "$2/bin/python" scripts/input_size/run_study.py latency \
    --backend llamacpp --model "gguf/$3" --threads "$4" --reps 3 --max-seconds "$MAXS" \
    --label "$5" --out "$R/$1.json"
}
for tier in nano mini; do
  size=$([ $tier = nano ] && echo 135M || echo 360M)
  for q in Q8_0 Q4_0; do
    for t in 4 2 1; do
      run "lat-cpu-$tier-$q-t$t" venv-cpu "smollm2-$size-instruct-$q.gguf" $t "Xeon AVX512 $tier $q ${t}t"
    done
    for t in 2 1; do
      run "lat-sse-$tier-$q-t$t" venv-sse "smollm2-$size-instruct-$q.gguf" $t "SSE-only build $tier $q ${t}t (Celeron stand-in)"
    done
  done
done
# Quantization agreement: same probe items through each GGUF (4 threads), compared later with
# the GPU fp16 per-item probabilities (report.py). Not timed, but kept off the lock-free path.
for tier in nano mini; do
  size=$([ $tier = nano ] && echo 135M || echo 360M)
  for q in F16 Q8_0 Q4_0; do
    out="$R/acc-cpu-$tier-$q.json"
    [ -f "$out" ] && grep -q '"complete": true' "$out" && continue
    flock /tmp/ojas-cpu.lock timeout 1800 venv-cpu/bin/python scripts/input_size/run_study.py accuracy \
      --backend llamacpp --model "gguf/smollm2-$size-instruct-$q.gguf" --threads 4 \
      --lengths 512 --n 60 --threshold 0.6 --keep-items --label "CPU GGUF $tier $q" --out "$out"
  done
done

# Proof the SSE-only build has no AVX instructions on the scoring path: run the self-check
# under QEMU user-mode emulating a Westmere CPU (SSE4.2, no AVX). Timing under QEMU is meaningless.
if command -v qemu-x86_64 >/dev/null && [ ! -f "$R/qemu-westmere-selfcheck.txt" ]; then
  flock /tmp/ojas-cpu.lock timeout 1500 qemu-x86_64 -cpu Westmere venv-sse/bin/python \
    scripts/input_size/selfcheck.py --backend llamacpp --model gguf/smollm2-135M-instruct-Q4_0.gguf \
    --threads 2 --n 1 --target 64 --n-ctx 256 > "$R/qemu-westmere-selfcheck.tmp" 2>&1 \
    && mv "$R/qemu-westmere-selfcheck.tmp" "$R/qemu-westmere-selfcheck.txt"
fi
echo CPU_ALL_DONE
