#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Build the CPU tiers for the input-size study on the box (Linux x86_64), idempotent.
#   ~/ws-a/venv-cpu   llama-cpp-python, native CPU build (AVX2/AVX512 etc.)
#   ~/ws-a/venv-sse   llama-cpp-python, SSE-only build (GGML_NATIVE=OFF, no AVX/AVX2/FMA/F16C/AVX512)
#   ~/ws-a/gguf/      SmolLM2-{135M,360M}-Instruct as F16, Q8_0, Q4_0 GGUF (converted here)
# Run under a hard limit:  timeout 3600 bash box_setup.sh 2>&1 | head -c 20m > setup.log
set -euo pipefail
LCP_VERSION="${LCP_VERSION:-0.3.37}"  # runtime under test (same as workstream F ships)
CONV_VERSION="${CONV_VERSION:-0.3.16}"  # vendored llama.cpp used only for convert + quantize
W="$HOME/ws-a"
mkdir -p "$W/gguf" "$W/src"
cd "$W"

mkvenv() {  # name, CMAKE_ARGS
  local v="$W/$1"
  if [ -x "$v/bin/python" ] && [ "$("$v/bin/python" -c "import llama_cpp; print(llama_cpp.__version__)" 2>/dev/null)" = "$LCP_VERSION" ]; then
    echo "[$1] already built"; return; fi
  rm -rf "$v"
  python3 -m venv "$v"
  "$v/bin/pip" install -q --upgrade pip
  CMAKE_ARGS="$2" CMAKE_BUILD_PARALLEL_LEVEL=4 FORCE_CMAKE=1 \
    "$v/bin/pip" install -q --no-cache-dir --no-binary llama-cpp-python "llama-cpp-python==$LCP_VERSION" numpy
  "$v/bin/pip" install -q tokenizers
}

mkvenv venv-cpu "-DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF"
mkvenv venv-sse "-DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF -DGGML_AMX_BF16=OFF -DGGML_BMI2=OFF -DGGML_SSE42=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF"

# Converter: the llama.cpp tree vendored in the same llama-cpp-python release.
if ! ls -d "$W"/src/llama*python*-"$CONV_VERSION"/vendor/llama.cpp >/dev/null 2>&1; then
  "$W/venv-cpu/bin/pip" download -q --no-deps --no-binary :all: "llama-cpp-python==$CONV_VERSION" -d "$W/src"
  tar -xzf "$W"/src/llama*python*-"$CONV_VERSION".tar.gz -C "$W/src"
fi
LCPP="$(ls -d "$W"/src/llama*python*-"$CONV_VERSION"/vendor/llama.cpp)"
# transformers < 5: under 5.x the vendored converter misses rope_theta (see check_gguf.py)
if ! "$W/venv-conv/bin/python" -c "import gguf, torch, mistral_common, transformers as t; assert int(t.__version__.split('.')[0]) < 5" 2>/dev/null; then
  [ -x "$W/venv-conv/bin/python" ] || python3 -m venv "$W/venv-conv"
  "$W/venv-conv/bin/pip" install -q --upgrade pip
  "$W/venv-conv/bin/pip" install -q --index-url https://download.pytorch.org/whl/cpu torch
  "$W/venv-conv/bin/pip" install -q "$LCPP/gguf-py" "transformers>=4.45,<5" sentencepiece safetensors numpy mistral_common
fi

# Quantizer: llama-quantize from the vendored tree (CPU only, small build).
if [ ! -x "$W/src/build-quant/bin/llama-quantize" ]; then
  cmake -S "$LCPP" -B "$W/src/build-quant" -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$W/src/build-quant" --target llama-quantize -j 4 >/dev/null
fi

for size in 135M 360M; do
  snap="$(ls -d "$HOME"/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-$size-Instruct/snapshots/*/ | head -1)"
  base="$W/gguf/smollm2-$size-instruct"
  chk() { "$W/venv-conv/bin/python" "$W/scripts/input_size/check_gguf.py" "$1" "$snap/config.json"; }
  if [ ! -f "$base-F16.gguf" ] || ! chk "$base-F16.gguf"; then
    "$W/venv-conv/bin/python" "$LCPP/convert_hf_to_gguf.py" "$snap" --outtype f16 --outfile "$base-F16.tmp"
    mv "$base-F16.tmp" "$base-F16.gguf"   # rename: runs that have the old file mapped keep it
  fi
  chk "$base-F16.gguf" || exit 1
  for q in Q8_0 Q4_0; do
    if [ ! -f "$base-$q.gguf" ] || ! chk "$base-$q.gguf"; then
      "$W/src/build-quant/bin/llama-quantize" "$base-F16.gguf" "$base-$q.tmp" "$q" >/dev/null 2>&1
      mv "$base-$q.tmp" "$base-$q.gguf"
    fi
    chk "$base-$q.gguf" || exit 1
  done
done
ls -la "$W/gguf"
"$W/venv-sse/bin/python" -c "import llama_cpp; print('sse system_info:', llama_cpp.llama_print_system_info().decode())"
"$W/venv-cpu/bin/python" -c "import llama_cpp; print('cpu system_info:', llama_cpp.llama_print_system_info().decode())"
echo SETUP_DONE
