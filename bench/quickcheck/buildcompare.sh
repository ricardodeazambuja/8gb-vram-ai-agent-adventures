#!/usr/bin/env bash
# Same models, two llama.cpp builds: did a build change break them? Runs check.py (chat, tool round trip,
# image) and leakcheck.py (long replies, a big tool call, a pi chat) on each model with each build.
#
#   bash bench/quickcheck/buildcompare.sh                          # flint gemma thinkingcap, default vs premerge
#   MODELS="flint" BUILDS="../llama.cpp ../llama.cpp-premerge" bash bench/quickcheck/buildcompare.sh
#   LLM_ARGS=--static TAG=static MODELS=gemma BUILDS=../llama.cpp bash bench/quickcheck/buildcompare.sh
#
# LLM_ARGS go to `scripts/llm <model> serve` (--static: no expert cache); TAG is added to the results folder
# name so such a run does not overwrite the plain one. REPEATS: leakcheck rounds per model (default 2); QUICK=1:
# leakcheck --quick only, no check.py (8 replies, for A/B runs). Other environment variables (GGML_CUDA_* switches)
# reach the server.
#
# A build is a llama.cpp checkout with build/bin/llama-server; the launchers take it from ADV_LLAMA, so the
# default build is never touched. Results: bench/quickcheck/results/<date>-builds/<build>/<model>.txt.
# Stop any server on :8080 first.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO" || exit 1
MODELS="${MODELS:-flint gemma thinkingcap}"
BUILDS="${BUILDS:-../llama.cpp ../llama.cpp-premerge}"
REPEATS="${REPEATS:-2}"
OUT="${QUICK_OUT:-$HERE/results/$(date +%F)-builds}"
trap 'scripts/llm stop >/dev/null 2>&1' EXIT
for b in $BUILDS; do
  dir="$(cd "$REPO/$b" 2>/dev/null && pwd)" || { echo "no build at $b"; continue; }
  name="$(basename "$dir")${TAG:+-$TAG}"; mkdir -p "$OUT/$name"
  { echo "build $name${LLM_ARGS:+ ($LLM_ARGS)}: $(git -C "$dir" describe --tags --always 2>/dev/null) ($(git -C "$dir" log -1 --format='%h %cs'))"; } \
    | tee -a "$OUT/summary.txt"
  for m in $MODELS; do
    f="$OUT/$name/$m.txt"; : > "$f"
    scripts/llm stop >/dev/null 2>&1
    if ! ADV_LLAMA="$dir" LLM_LOG="$OUT/.server.log" timeout 900 scripts/llm "$m" serve ${LLM_ARGS:+"$LLM_ARGS"} > "$OUT/.llm.log" 2>&1; then
      { echo "FAILED to start"; tail -5 "$OUT/.llm.log"; tail -5 "$OUT/.server.log"; } | cut -c1-200 >> "$f"
    else
      { grep -m1 -E "build: [0-9]+" "$OUT/.server.log"
        if [ "${QUICK:-0}" = 1 ]; then timeout 2400 python3 "$HERE/leakcheck.py" --quick
        else timeout 1500 python3 "$HERE/check.py"; timeout 3600 python3 "$HERE/leakcheck.py" --repeats "$REPEATS"; fi
        env | grep -E '^GGML_CUDA_' | sort | sed 's/^/env: /'; } >> "$f" 2>&1
    fi
    printf '  %-12s %s | %s\n' "$m" "$(grep -m1 '^== quickcheck' "$f" | cut -c16-)" \
      "$(grep -m1 '^== leakcheck' "$f" | cut -c4-)" | tee -a "$OUT/summary.txt"
  done
done
scripts/llm stop >/dev/null 2>&1
rm -f "$OUT"/.server.log "$OUT"/.llm.log
sed -i "s#$REPO/##g" "$OUT"/*/*.txt   # keep local paths out of the saved results
