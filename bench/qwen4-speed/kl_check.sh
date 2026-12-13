#!/usr/bin/env bash
# Phase 4 quality guardrail: KL divergence of a config's next-token distributions against a reference config,
# on a fixed text (llama.cpp docs at commit 7fd00690b, 8 chunks x 2048 tokens).
#   bash bench/qwen4-speed/kl_check.sh base   REF_BIN_DIR [extra llama-perplexity args]   # writes the reference logits
#   bash bench/qwen4-speed/kl_check.sh NAME   BIN_DIR     [extra args]                     # compares against it
# The reference logits (~4 GB) live in the scratchpad (KLDIR); the summary goes to raw/kl-NAME.txt.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
NAME=$1; BIN=$2; shift 2
KLDIR="${KLDIR:-/tmp/claude-1000/s/752695524076/scratchpad/kl}"; mkdir -p "$KLDIR"
M="${MODEL:-$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
TXT="$KLDIR/text.txt"
if [ ! -s "$TXT" ]; then
  for f in README.md docs/build.md docs/function-calling.md docs/multimodal.md docs/speculative.md tools/server/README.md; do
    git -C "$REPO/../llama.cpp-sync1204" show "7fd00690b:$f"
  done > "$TXT"
fi
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 21 ] || { echo "only ${avail} GiB available"; exit 1; }
pgrep -f '[h]f download' >/dev/null && { echo "a download is running"; exit 1; }
COMMON=( -m "$M" -f "$TXT" -c 2048 --chunks 8 -ngl 99 -ncmoe 38 -fa on -t 6 -b 2048 -ub 1024 )
if [ "$NAME" = base ]; then
  ARGS=( --kl-divergence-base "$KLDIR/base.kld" )
else
  ARGS=( --kl-divergence-base "$KLDIR/base.kld" --kl-divergence )
fi
systemd-run --user --scope --collect --unit="llama-qwen4-kl-$NAME-$$" \
  "$BIN/llama-perplexity" "${COMMON[@]}" "${ARGS[@]}" "$@" > "$KLDIR/$NAME.log" 2>&1 || { tail -5 "$KLDIR/$NAME.log"; exit 1; }
{ echo "# kl_check.sh $NAME $BIN $*"; echo "# $(git -C "$BIN/../.." log --oneline -1)";
  grep -E "Final estimate|^Mean|^Maximum|^99\.9%|^99\.0%|^Median|^Same top|^RMS|KLD|PPL|chunks" "$KLDIR/$NAME.log" | tail -40; } > "$HERE/raw/kl-$NAME.txt"
cat "$HERE/raw/kl-$NAME.txt"
