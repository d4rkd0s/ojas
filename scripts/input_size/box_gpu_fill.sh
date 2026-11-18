#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Fill-in GPU runs for lengths that hit out-of-memory while another job held the shared T4.
# Writes *-fill.json beside the originals with the same label; report.py merges them.
# Waits for free GPU memory (>= NEED_MB) before each run.
set -uo pipefail
cd "$HOME/ws-a"
source "$HOME/ojas/.venv/bin/activate"
export PYTHONPATH=src
R=scripts/input_size/results
NEED_MB="${NEED_MB:-6000}"
# runs after box_gpu.sh; holds the CPU-timing lock while scoring so CPU timings stay clean
while pgrep -f "bash scripts/input_size/box_gpu.sh" >/dev/null; do sleep 20; done
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
fill() {  # src_json out_json extra-args...
  local src=$1 out=$2; shift 2
  [ -f "$out" ] && grep -q '"complete": true' "$out" && return
  local lens; lens=$(python3 -c "
import json; d=json.load(open('$src')); print(','.join(str(r['length']) for r in d['results'] if 'error' in r or r.get('errors')))")
  [ -n "$lens" ] || { echo "nothing to fill in $src"; return; }
  local label; label=$(python3 -c "import json; print(json.load(open('$src'))['label'])")
  local model; model=$(python3 -c "import json; print(json.load(open('$src'))['args']['model'])")
  for i in $(seq 1 90); do [ "$(free_mb)" -ge "$NEED_MB" ] && break; sleep 20; done
  echo "fill $src lengths=$lens free=$(free_mb)MB"
  flock /tmp/ojas-cpu.lock timeout 2400 python scripts/input_size/run_study.py accuracy --backend mlx --model "$model" \
    --dtype float16 --prefill-step 512 --n 150 --keep-items --lengths "$lens" --label "$label" \
    --out "$out" "$@"
}
fill $R/acc-gpu-nano.json $R/acc-gpu-nano-fill.json --threshold 0.6
fill $R/acc-gpu-mini.json $R/acc-gpu-mini-fill.json --threshold 0.6
fill $R/lookup-gpu-nano.json $R/lookup-gpu-nano-fill.json --probe lookup
fill $R/lookup-gpu-mini.json $R/lookup-gpu-mini-fill.json --probe lookup
echo FILL_DONE
