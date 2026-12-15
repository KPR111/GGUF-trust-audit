#!/usr/bin/env bash
# Clone the PINNED llama.cpp release, build it (CUDA if a GPU is visible) and compile gguf_runner.
# Usage: bash scripts/setup_llamacpp.sh [install_dir]     (env: GGUF_CUDA=0|1, JOBS=n)
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${1:-$REPO_DIR/external}"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
TAG=b12900
COMMIT=441d0459869d534e94919e61c2193b4b7e8ef4a4
JOBS="${JOBS:-$(nproc)}"
if [ -z "${GGUF_CUDA:-}" ]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then GGUF_CUDA=1; else GGUF_CUDA=0; fi
fi
mkdir -p "$ROOT"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
HEAD="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
if [ "$HEAD" != "$COMMIT" ]; then
  echo "ERROR: llama.cpp is at $HEAD but the study pins $COMMIT" >&2; exit 1
fi
CUDA_FLAG=OFF; [ "$GGUF_CUDA" = "1" ] && CUDA_FLAG=ON
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=$CUDA_FLAG \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LLAMA_DIR/build" -j "$JOBS" --target llama llama-quantize llama-imatrix
g++ -O2 -std=c++17 "$REPO_DIR/cpp/gguf_runner.cpp" \
    -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" -I"$LLAMA_DIR/vendor" \
    -L"$LLAMA_DIR/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA_DIR/build/bin" \
    -o "$ROOT/gguf_runner"
echo "OK: llama.cpp $TAG (CUDA=$CUDA_FLAG) at $LLAMA_DIR ; runner at $ROOT/gguf_runner"
