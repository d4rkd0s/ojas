#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Finish Ojas gate dataset v1 unattended on the box (Logan approved the overnight run, 2026-11-18).
# Stages, each skipped when its marker in ~/ojas-data exists, each resumable mid-way:
#   1. writer (gen.py, Qwen2.5-7B-Instruct-AWQ) to the full targets, stopping new chunks at WRITE_UNTIL
#   2. parse -> candidates.jsonl
#   3. answering teachers, one at a time (download, answer, delete): OLMo-3, Qwen2.5-Coder, Granite-4.0-micro
#   4. build.py: agreement filter, dedupe, balance, cell split -> ~/ojas-data/v1, stats_v1.json
#   5. card.py -> card_tables.md (numbers for docs/DATASET.md)
# Launch (one copy only; the unit name guards that):
#   systemd-run --user --unit=ojas-overnight -p RuntimeMaxSec=<s> ~/ws-b/scripts/data/overnight.sh
# Log: ~/ojas-data/logs/overnight.log, capped at 80 MB. The box powers itself off when the GPU idles.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/ojas-data/logs
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export JOBS="${JOBS:-gate:0:6400,change-type:0:3600,risk-level:0:3000}"
export DEADLINE="${WRITE_UNTIL:-$(date -d '2026-11-19 03:15 UTC' +%s)}"
"$here/pipeline.sh" chain 2>&1 | stdbuf -o0 head -c 80m >> ~/ojas-data/logs/overnight.log
