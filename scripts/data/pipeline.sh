#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Ojas gate dataset v1, end to end, on the GPU box (T4 16 GB, ~30 GB free disk). Every step is
# resumable; rerun the same step after a power-off and it continues. Run steps one at a time:
#   scripts/data/pipeline.sh setup|write|answer|build
# Weights are downloaded just before use and deleted after, because the shared disk is small.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
M=~/ojas-data/models
HF=~/venv-vllm/bin/hf

dl() { [ -d "$M/$2" ] || timeout 1800 "$HF" download "$1" --local-dir "$M/$2" >/dev/null; }

# Answering teachers: three families (Qwen, AllenAI OLMo, IBM Granite), all Apache-2.0.
TEACHERS=(
  "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ|qwen25coder7b-awq|qcoder|Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
  "kaitchup/Olmo-3-7B-Instruct-gptq-w4a16-g128|olmo3-7b-gptq|olmo3|allenai/Olmo-3-7B-Instruct"
  "ibm-granite/granite-4.0-micro|granite4-micro|granite4|ibm-granite/granite-4.0-micro"
)

case "${1:-}" in
  setup)  # own venv for vLLM (never the shared MLX venv)
    [ -d ~/venv-vllm ] || python3 -m venv ~/venv-vllm
    ~/venv-vllm/bin/pip install -q -U pip uv
    VIRTUAL_ENV=~/venv-vllm ~/venv-vllm/bin/uv pip install vllm ;;
  write)  # writers, as actually run for v1:
    # 1) Qwen3-8B-AWQ (thinking off) wrote the pilot and the first ~2,200 groups at ~210 tok/s;
    # 2) Qwen2.5-7B-Instruct-AWQ wrote the rest at ~440 tok/s (4 KV heads: 2.6x the batch in the same KV).
    # Each raw row records its writer. To reproduce with one writer, run only the second command.
    # dl Qwen/Qwen3-8B-AWQ qwen3-8b-awq
    # "$here/job.sh" gen 21600 gen.py --jobs gate:0:5600,change-type:0:4000,risk-level:0:4000 \
    #   --no-thinking --chunk 1024 --model "$M/qwen3-8b-awq" --name Qwen/Qwen3-8B-AWQ
    dl Qwen/Qwen2.5-7B-Instruct-AWQ qwen25-7b-awq
    "$here/job.sh" gen 21600 gen.py --jobs gate:0:5600,change-type:0:4000,risk-level:0:4000 \
      --chunk 512 --max-seqs 96 --model "$M/qwen25-7b-awq" --name Qwen/Qwen2.5-7B-Instruct-AWQ ;;
  answer)  # one teacher at a time: download, answer every candidate, delete
    ~/venv-vllm/bin/python "$here/gen.py" parse
    for t in "${TEACHERS[@]}"; do
      IFS='|' read -r repo dir tag name <<<"$t"
      dl "$repo" "$dir"
      "$here/job.sh" "ans-$tag" 7200 answer.py --model "$M/$dir" --name "$name" --tag "$tag"
      while [ "$("$here/job.sh" status "ans-$tag")" = running ]; do sleep 30; done
      rm -rf "${M:?}/$dir"
    done ;;
  build)
    cd "$here" && HF_HUB_OFFLINE=1 ~/venv-vllm/bin/python build.py --teachers qcoder,olmo3,granite4 \
      --stats "$here/stats_v1.json" ;;
  *) echo "usage: pipeline.sh setup|write|answer|build" >&2; exit 2 ;;
esac
