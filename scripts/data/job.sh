#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Run one dataset pipeline step on the box, detached, with a hard time limit and a capped log.
#   scripts/data/job.sh <role> <max-seconds> <python args...>
#   e.g. scripts/data/job.sh gen 21600 gen.py --jobs gate:0:5600 --model ~/ojas-data/models/qwen25-7b-awq
#   scripts/data/job.sh status <role>      # prints running/stopped
# Log: ~/ojas-data/logs/<role>.log (capped at 50 MB); pid: ~/ojas-data/logs/<role>.pid.
#
# Why not `systemd-run --user`: lingering is off on the box, so the user manager (and every user
# unit) is stopped when the last SSH session closes. A setsid'd process under `timeout` survives
# logout (logind KillUserProcesses=no) and still has a hard limit.
set -euo pipefail
L=~/ojas-data/logs
mkdir -p "$L"
if [ "${1:-}" = status ]; then
  pid=$(cat "$L/$2.pid" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo running; else echo stopped; fi
  exit 0
fi
role=$1; max=$2; shift 2
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$(bash "$0" status "$role")" = running ]; then echo "ojas-b-$role already running" >&2; exit 1; fi
cd "$here"
VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
OJAS_DATA="${OJAS_DATA:-$HOME/ojas-data}" \
  setsid nohup timeout --kill-after=60 "$max" \
  bash -c "$here/retry.sh 30 $* 2>&1 | stdbuf -o0 head -c 50m > $L/$role.log" \
  </dev/null >/dev/null 2>&1 &
echo $! > "$L/$role.pid"
echo "started ojas-b-$role pid $(cat "$L/$role.pid") (limit ${max}s), log $L/$role.log"
