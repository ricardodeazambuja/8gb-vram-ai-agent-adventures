#!/usr/bin/env bash
# Quick check of every model in `scripts/llm list`: does it start, chat, use a tool, answer from the tool's
# result and, if it has a projector, read an image? About an hour for all of them.
#
#   bash bench/quickcheck/run.sh                 # every chat and vision model, then the helpers' smoke tests
#   bash bench/quickcheck/run.sh gemma qwen4     # just these
#
# Each model starts through `scripts/llm <name> serve`, the way you would start it, and check.py runs
# against it (bench/quickcheck/README.md). Results: bench/quickcheck/results/<date>/<model>.txt and summary.txt.
# Stop any server on :8080 first.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO" || exit 1
OUT="${QUICK_OUT:-$HERE/results/$(date +%F)}"
mkdir -p "$OUT"
# name and job from the list (agent | vision | helper)
mapfile -t ROWS < <(scripts/llm list | awk 'NR>1 && NF>=3 && $2 ~ /^(agent|vision|helper)$/ {print $1, $2}')
[ ${#ROWS[@]} -gt 0 ] || { echo "ERROR: scripts/llm list gave no models"; exit 1; }
want=" $* "
trap 'scripts/llm stop >/dev/null 2>&1' EXIT
smoke=()
for row in "${ROWS[@]}"; do
  read -r m job <<<"$row"
  [ $# -eq 0 ] || [[ $want == *" $m "* ]] || continue
  if [ "$job" = helper ]; then
    case "$m" in d1|clefflash|eg2) smoke+=("$m") ;; esac   # bench/smoke covers these; lfm3audio: start only
    [ "$m" = lfm3audio ] || continue
  fi
  [ "$m" = locate ] && { smoke+=(locate); continue; }       # boxes, not chat: bench/smoke
  f="$OUT/$m.txt"; : > "$f"
  scripts/llm stop >/dev/null 2>&1
  t0=$SECONDS
  if ! LLM_LOG="$OUT/.server-$m.log" timeout 900 scripts/llm "$m" serve > "$OUT/.llm-$m.log" 2>&1; then
    { echo "FAILED to start"; tail -5 "$OUT/.llm-$m.log"; tail -5 "$OUT/.server-$m.log"; } 2>/dev/null | cut -c1-200 >> "$f"
    printf '%-12s FAILED to start (%ss)\n' "$m" $((SECONDS - t0)) | tee -a "$OUT/summary.txt"
    continue
  fi
  load=$((SECONDS - t0))
  { echo "started in ${load}s; $(grep -m1 -E 'multimodal:' "$OUT/.server-$m.log" 2>/dev/null)"
    echo "VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"; } >> "$f"
  if [ "$job" = helper ]; then
    echo "== quickcheck: started" >> "$f"
  else
    # shellcheck disable=SC2046
    timeout 1500 python3 "$HERE/check.py" $([[ $m == vibe* ]] && echo --no-tools) >> "$f" 2>&1
  fi
  printf '%-12s %-7s load %3ss | %s\n' "$m" "$job" "$load" "$(grep -m1 '^== quickcheck' "$f" | cut -c16-)" | tee -a "$OUT/summary.txt"
done
scripts/llm stop >/dev/null 2>&1
if [ ${#smoke[@]} -gt 0 ]; then
  echo "--- helpers: bash bench/smoke/run.sh ${smoke[*]}" | tee -a "$OUT/summary.txt"
  bash bench/smoke/run.sh "${smoke[@]}" > "$OUT/smoke.txt" 2>&1
  tail -12 "$OUT/smoke.txt" | tee -a "$OUT/summary.txt"
fi
rm -f "$OUT"/.server-*.log "$OUT"/.llm-*.log
sed -i "s#$REPO/##g" "$OUT"/*.txt   # keep local paths out of the saved results
