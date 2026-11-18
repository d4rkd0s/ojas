#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Ojas gate dataset v1, end to end, on the GPU box (T4 16 GB, ~30 GB free disk). Every step is
# resumable; rerun the same step after a power-off and it continues. Run steps one at a time:
#   scripts/data/pipeline.sh setup|write|answer|build   (or: start = all of it, detached)
# Weights are downloaded just before use and deleted after, because the shared disk is small.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
M=~/ojas-data/models
HF=~/venv-vllm/bin/hf

free_gb() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
dl() {
  [ -d "$M/$2" ] && return 0
  if [ "$(free_gb)" -lt 7 ]; then  # 7-8B 4-bit weights are 5-6.5 GB; clear caches first
    echo "$(date +%T) only $(free_gb) GB free; clearing pip/uv/vLLM/HF caches" >&2
    rm -rf ~/.cache/pip ~/.cache/uv ~/.cache/vllm ~/.cache/huggingface/xet ~/.cache/huggingface/hub/.locks
  fi
  [ "$(free_gb)" -ge 7 ] || { echo "not enough disk for $1 ($(free_gb) GB free)" >&2; return 1; }
  timeout 1800 "$HF" download "$1" --local-dir "$M/$2" >/dev/null
}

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
  chain)  # the whole v1 run, unattended and resumable: rerun `pipeline.sh start` after a power-off.
    # Writer until $DEADLINE (unix time; default 70 min from now), then answer, then build.
    deadline=${DEADLINE:-$(( $(date +%s) + 4200 ))}
    cd "$here"
    if [ ! -f ~/ojas-data/.write-done ]; then
      dl Qwen/Qwen2.5-7B-Instruct-AWQ qwen25-7b-awq
      ./retry.sh 5 gen.py --jobs "${JOBS:-gate:0:4600,change-type:0:1700,risk-level:0:1600}" --chunk 256 \
        --max-seqs 96 --deadline "$deadline" --model "$M/qwen25-7b-awq" --name Qwen/Qwen2.5-7B-Instruct-AWQ
      touch ~/ojas-data/.write-done
    fi
    rm -rf "${M:?}/qwen25-7b-awq"
    [ -f ~/ojas-data/.parse-done ] || { ~/venv-vllm/bin/python gen.py parse && touch ~/ojas-data/.parse-done; }
    for t in "${TEACHERS[@]}"; do
      IFS='|' read -r repo dir tag name <<<"$t"
      if [ ! -f ~/ojas-data/.ans-$tag-done ]; then
        dl "$repo" "$dir"
        ./retry.sh 5 answer.py --model "$M/$dir" --name "$name" --tag "$tag" --chunk 2048
        touch ~/ojas-data/.ans-$tag-done
      fi
      rm -rf "${M:?}/$dir"
    done
    HF_HUB_OFFLINE=1 ~/venv-vllm/bin/python build.py --teachers qcoder,olmo3,granite4 --stats "$here/stats_v1.json"
    ~/venv-vllm/bin/python card.py ~/ojas-data/v1 > "$here/card_tables.md"
    touch ~/ojas-data/.chain-done
    echo "chain done $(date -u)" ;;
  start)  # launch `chain` detached with a hard 6 h limit and a capped log; safe to rerun (resumes)
    pgrep -f "pipeline.sh chain" >/dev/null && { echo "chain already running"; exit 1; }
    mkdir -p ~/ojas-data/logs
    cd "$here" && DEADLINE="${DEADLINE:-}" VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false \
      setsid nohup timeout --kill-after=60 21600 bash -c \
      "./pipeline.sh chain 2>&1 | stdbuf -o0 head -c 80m >> ~/ojas-data/logs/chain.log" </dev/null >/dev/null 2>&1 &
    echo "chain started; log ~/ojas-data/logs/chain.log" ;;
  build)
    cd "$here" && HF_HUB_OFFLINE=1 ~/venv-vllm/bin/python build.py --teachers qcoder,olmo3,granite4 \
      --stats "$here/stats_v1.json" ;;
  *) echo "usage: pipeline.sh setup|write|answer|chain|start|build" >&2; exit 2 ;;
esac
