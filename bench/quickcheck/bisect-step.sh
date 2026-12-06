#!/usr/bin/env bash
# One `git bisect run` step: build llama-server at the checked-out commit, start a model on it and run
# leakcheck.py --quick. Exit 0 = good (all clean), 1 = bad, 125 = skip (did not build or start).
#
#   cd ../llama.cpp-bisect && git bisect start BAD GOOD
#   git bisect run bash /path/to/8gb-vram-ai-agent-adventures/bench/quickcheck/bisect-step.sh
#
# MODEL (default gemma) and LLM_ARGS (default --static: upstream had no expert cache before 2026-11-08) pick
# what runs. Logs: bench/quickcheck/results/bisect/<commit>.txt. Used on 2026-12-05 to find which upstream
# commit of the 2026-11-08 merge makes Gemma 4 26B break in long replies (docs/llama-cpp-builds.md).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SRC="$(pwd)"
MODEL="${MODEL:-gemma}"
LLM_ARGS="${LLM_ARGS:---static}"
OUT="$HERE/results/bisect"; mkdir -p "$OUT"
c="$(git rev-parse --short=9 HEAD)"; f="$OUT/$c.txt"
echo "$(git log -1 --format='%h %cs %s') | $MODEL $LLM_ARGS" > "$f"
ENV_PREFIX="$(mamba run -n llamacpp-cuda printenv CONDA_PREFIX)"
# The server target downloads its web UI for this build number from Hugging Face; not used here, but it must build.
if ! nice -n 10 mamba run -n llamacpp-cuda bash -c "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_HOST_COMPILER=\$CXX -DLLAMA_CURL=OFF \
      -DCMAKE_BUILD_RPATH=$ENV_PREFIX/lib -DCMAKE_INSTALL_RPATH=$ENV_PREFIX/lib >/dev/null 2>&1 &&
      cmake --build build --target llama-server -j6" > "$OUT/.build.log" 2>&1; then
  { echo "SKIP: build failed"; grep -m3 -E "error|FAILED" "$OUT/.build.log" | cut -c1-200; } >> "$f"; exit 125
fi
cd "$REPO" || exit 125
scripts/llm stop >/dev/null 2>&1
# shellcheck disable=SC2086
if ! ADV_LLAMA="$SRC" LLM_LOG="$OUT/.server.log" timeout 900 scripts/llm "$MODEL" serve $LLM_ARGS > "$OUT/.llm.log" 2>&1; then
  { echo "SKIP: server did not start"; tail -3 "$OUT/.server.log"; } | cut -c1-200 >> "$f"; scripts/llm stop >/dev/null 2>&1; exit 125
fi
timeout 2400 python3 "$HERE/leakcheck.py" --quick >> "$f" 2>&1
scripts/llm stop >/dev/null 2>&1
sed -i "s#$REPO/##g" "$f"
r="$(grep -m1 '^== leakcheck' "$f")"
echo "$c $r" >> "$OUT/log.txt"
case "$r" in
  *" 8/8 clean") exit 0 ;;
  "== leakcheck: "*) exit 1 ;;
  *) exit 125 ;;
esac
