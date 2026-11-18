#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Prove the SSE-only path: an `ojas gate` decision under `qemu-x86_64 -cpu Westmere` (SSE4.2, no
# AVX/AVX2/FMA/F16C) with the SSE-only llama-cpp-python build (box_setup.sh, ~/ws-f/.venv-sse).
# QEMU 6.2's TCG has no AVX at all, so any AVX instruction would die with SIGILL; a control run of
# the native (AVX-512) build under the same emulation shows that the check bites.
# Timing under emulation is indicative only. Usage: sse_proof.sh [model.gguf]
set -uo pipefail
M="${1:-$HOME/.cache/ojas/models/smollm2-135m-instruct-Q4_0.gguf}"
Q="qemu-x86_64 -cpu Westmere"
export CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore
echo "qemu: $(qemu-x86_64 --version | head -1)"
echo "model: $M"
echo "== CPUID as seen under emulation (python reads /proc/cpuinfo of the host, so ask numpy):"
$Q "$HOME/ws-f/.venv-sse/bin/python" -c "
import numpy as np, numpy._core._multiarray_umath as m
print('numpy', np.__version__, 'cpu features on:', sorted(k for k, v in m.__cpu_features__.items() if v and k.startswith(('SSE','AVX','FMA','F16C'))))"
echo "== SSE-only build, ojas gate under Westmere:"
s=$(date +%s)
$Q "$HOME/ws-f/.venv-sse/bin/python" -m ojas.cli gate --model "$M" "Is 7 a prime number?"
echo "exit=$? wall=$(( $(date +%s) - s ))s"
echo "== SSE-only build, ojas label --labels under Westmere:"
s=$(date +%s)
$Q "$HOME/ws-f/.venv-sse/bin/python" -m ojas.cli label --json --model "$M" --labels "bug,feature request,docs" \
  "The app crashes when I click save"
echo "exit=$? wall=$(( $(date +%s) - s ))s"
echo "== control: native AVX-512 build under the same emulation (expect SIGILL, exit 132):"
$Q "$HOME/ws-f/.venv-cpu/bin/python" -m ojas.cli gate --model "$M" "Is 7 a prime number?" 2>&1 | tail -2
echo "exit=${PIPESTATUS[0]}"
