#!/usr/bin/env bash
# Build a llama.cpp worktree for the Qwen4 speed investigation, with the same toolchain and flags as
# scripts/build-llama-cuda.sh (conda env llamacpp-cuda, Ninja, sm_75), but for a checkout that is already
# on a branch (that script refuses those). Adds llama-perplexity (KL checks) to the usual targets.
#
#   bash bench/qwen4-speed/build.sh ../llama.cpp-qwen4-laptop [extra cmake -D flags...]
#
# HF_UI_VERSION: the server build fetches its web UI by build number; we don't use the UI, but the build
# fails if the bucket lacks that number's files. Defaults to b<commit count>.
set -euo pipefail
SRC_DIR="$(cd "$1" && pwd)"; shift
ENV_NAME="${ENV_NAME:-llamacpp-cuda}"
JOBS="${JOBS:-$(nproc)}"
export HF_UI_VERSION="${HF_UI_VERSION:-b$(git -C "$SRC_DIR" rev-list --count HEAD)}"
ENV_PREFIX="$(mamba run -n "$ENV_NAME" printenv CONDA_PREFIX)"
HOST_CXX="$(mamba run -n "$ENV_NAME" printenv CXX 2>/dev/null || true)"
HOST_CXX="${HOST_CXX:-$ENV_PREFIX/bin/x86_64-conda-linux-gnu-g++}"
echo ">> $SRC_DIR at $(git -C "$SRC_DIR" log --oneline -1), UI $HF_UI_VERSION, jobs $JOBS"
mamba run --no-capture-output -n "$ENV_NAME" cmake -S "$SRC_DIR" -B "$SRC_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_RPATH="$ENV_PREFIX/lib" -DCMAKE_INSTALL_RPATH="$ENV_PREFIX/lib" "$@" \
  > "$SRC_DIR/configure.log" 2>&1 || { tail -20 "$SRC_DIR/configure.log"; exit 1; }
mamba run --no-capture-output -n "$ENV_NAME" cmake --build "$SRC_DIR/build" -j "$JOBS" \
  --target llama-server llama-cli llama-bench llama-perplexity > "$SRC_DIR/build.log" 2>&1 \
  || { grep -E "error|Error" "$SRC_DIR/build.log" | head -20; exit 1; }
ls -la "$SRC_DIR/build/bin/llama-server"
