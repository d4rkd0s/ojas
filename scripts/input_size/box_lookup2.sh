#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Rerun the 4-way lookup probe on the T4 after the duplicate-key padding fix (verifier, 2026-11-18).
# Resumable; run detached under a hard limit with a capped log:
#   setsid nohup timeout 3000 bash scripts/input_size/box_lookup2.sh 2>&1 | head -c 20m > lookup2.log &
# LENGTHS and SUFFIX override the length list and output name (e.g. an 8k fill-in run).
set -uo pipefail
cd "$HOME/ws-a"
source "$HOME/ojas/.venv/bin/activate"
export PYTHONPATH=src
R=scripts/input_size/results
for size in 360M 135M; do
  tier=$([ $size = 135M ] && echo nano || echo mini)
  out=$R/lookup2-gpu-$tier${SUFFIX:-}.json
  M=$(ls -d "$HOME"/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-$size-Instruct/snapshots/*/ | head -1)
  [ -f "$out" ] && grep -q '"complete": true' "$out" || \
    timeout 1500 python scripts/input_size/run_study.py accuracy --probe lookup \
      --backend mlx --model "$M" --dtype float16 --prefill-step 1024 --n 150 --keep-items \
      --lengths "${LENGTHS:-128,256,512,1024,2048,4096}" \
      --label "T4 MLX fp16 $tier, 4-way lookup (unique keys)" --out "$out"
done
echo LOOKUP2_DONE
