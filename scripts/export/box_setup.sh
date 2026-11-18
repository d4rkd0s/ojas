#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# One-time setup on the Linux box for workstream F (export + CPU path). Idempotent.
#   ~/ws-f/llama.cpp        llama.cpp source (convert_hf_to_gguf.py, gguf-py) + CPU llama-quantize
#   ~/ws-f/.venv-export     torch-cpu + transformers + gguf-py, for convert_hf_to_gguf.py
#   ~/ws-f/.venv-cpu        llama-cpp-python, CPU build with the default (native) flags
#   ~/ws-f/.venv-sse        llama-cpp-python, SSE-only build (no AVX/AVX2/AVX512/FMA/F16C)
# Run under a hard limit: systemd-run --user --unit=ojas-f-setup ... or timeout.
set -euo pipefail
cd "$HOME/ws-f"
LLAMA_REF="${LLAMA_REF:-}"   # empty = default branch; the commit is logged below
LCP_VER="${LCP_VER:-0.3.37}"

if [ ! -d llama.cpp ]; then
  git clone --depth 1 ${LLAMA_REF:+--branch "$LLAMA_REF"} https://github.com/ggml-org/llama.cpp llama.cpp
fi
git -C llama.cpp log --oneline -1

if [ ! -x llama.cpp/build/bin/llama-quantize ]; then
  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build llama.cpp/build -j4 --target llama-quantize llama-cli llama-bench
fi

if [ ! -x .venv-export/bin/python ]; then
  python3 -m venv .venv-export
  .venv-export/bin/pip install -q --upgrade pip
  .venv-export/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch
  .venv-export/bin/pip install -q "transformers>=4.45" sentencepiece numpy safetensors
  .venv-export/bin/pip install -q -e llama.cpp/gguf-py
fi

build_lcp() {  # $1 venv dir, $2 CMAKE_ARGS
  if [ ! -x "$1/bin/python" ] || ! "$1/bin/python" -c "import llama_cpp" 2>/dev/null; then
    python3 -m venv "$1"
    "$1/bin/pip" install -q --upgrade pip
    CMAKE_ARGS="$2" FORCE_CMAKE=1 "$1/bin/pip" install --no-cache-dir --no-binary llama-cpp-python \
      "llama-cpp-python==$LCP_VER" 2>&1 | tail -5
  fi
}
build_lcp .venv-cpu "-DGGML_CUDA=OFF"
build_lcp .venv-sse "-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF"

command -v qemu-x86_64 >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q qemu-user >/dev/null
qemu-x86_64 --version | head -1
echo SETUP_OK
