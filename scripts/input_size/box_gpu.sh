#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# GPU tier (MLX CUDA, fp16 on the T4): accuracy then latency for nano and mini. Resumable:
# a result file that exists is skipped. Run detached under a hard limit, log capped:
#   setsid nohup timeout 5400 bash scripts/input_size/box_gpu.sh 2>&1 | head -c 20m > gpu.log &
set -uo pipefail
cd "$HOME/ws-a"
source "$HOME/ojas/.venv/bin/activate"
export PYTHONPATH=src
R=scripts/input_size/results
mkdir -p $R
for size in 135M 360M; do
  tier=$([ $size = 135M ] && echo nano || echo mini)
  M=$(ls -d "$HOME"/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-$size-Instruct/snapshots/*/ | head -1)
  [ -f $R/acc-gpu-$tier.json ] && grep -q '"complete": true' $R/acc-gpu-$tier.json || timeout 2400 python scripts/input_size/run_study.py accuracy \
    --backend mlx --model "$M" --dtype float16 --prefill-step 1024 --n 150 --threshold 0.6 --keep-items \
    --label "T4 MLX fp16 $tier" --out $R/acc-gpu-$tier.json
done
for size in 135M 360M; do
  tier=$([ $size = 135M ] && echo nano || echo mini)
  M=$(ls -d "$HOME"/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-$size-Instruct/snapshots/*/ | head -1)
  [ -f $R/lat-gpu-$tier.json ] && grep -q '"complete": true' $R/lat-gpu-$tier.json || flock /tmp/ojas-cpu.lock timeout 900 python scripts/input_size/run_study.py latency \
    --backend mlx --model "$M" --dtype float16 --prefill-step 1024 --reps 7 --label "T4 MLX fp16 $tier" --out $R/lat-gpu-$tier.json
done
# 4-way key lookup (retrieval) probe: base models can do it, so it shows length/depth decay now.
for size in 135M 360M; do
  tier=$([ $size = 135M ] && echo nano || echo mini)
  M=$(ls -d "$HOME"/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-$size-Instruct/snapshots/*/ | head -1)
  [ -f $R/lookup-gpu-$tier.json ] && grep -q '"complete": true' $R/lookup-gpu-$tier.json || \
    timeout 2400 python scripts/input_size/run_study.py accuracy --probe lookup \
    --backend mlx --model "$M" --dtype float16 --prefill-step 1024 --n 150 --keep-items \
    --label "T4 MLX fp16 $tier, 4-way lookup" --out $R/lookup-gpu-$tier.json
done
echo GPU_DONE
