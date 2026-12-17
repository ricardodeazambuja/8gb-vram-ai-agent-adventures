#!/usr/bin/env bash
# Measure exact perplexity & KL divergence of qwen4oblit against stock qwen4 UD-IQ4_XS
# on the same fixed 8 x 2048 llama.cpp docs text (commit 7fd00690b), using the same
# qwen4-c2-avx2 binary for both so 100% of the measured KLD reflects weight differences.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BIN="${QWEN4_LLAMA:-$REPO/../llama.cpp-qwen4-laptop}/build/bin"
KLDIR="${KLDIR:-/tmp/qwen4oblit-kl}"
mkdir -p "$KLDIR" "$HERE/raw"
trap 'rm -rf "$KLDIR"' EXIT

TXT="$KLDIR/text.txt"
for f in README.md docs/build.md docs/function-calling.md docs/multimodal.md docs/speculative.md tools/server/README.md; do
  git -C "$REPO/../llama.cpp-sync1204" show "7fd00690b:$f"
done > "$TXT"

avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 21 ] || { echo "only ${avail} GiB available"; exit 1; }
pgrep -f '[h]f download' >/dev/null && { echo "a download is running"; exit 1; }
pgrep -f '[l]lama-server' >/dev/null && { echo "llama-server is running; stop it first"; exit 1; }

STOCK="$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
OBLIT="$REPO/models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf"
COMMON=( -f "$TXT" -c 2048 --chunks 8 -ngl 99 -ncmoe 40 -fa on -t 6 -b 2048 -ub 1024 )

echo ">> [1/2] Computing stock qwen4 reference logits ..."
systemd-run --user --scope --collect --unit="llama-qwen4-kl-stock-$$" \
  "$BIN/llama-perplexity" -m "$STOCK" "${COMMON[@]}" --kl-divergence-base "$KLDIR/stock.kld" \
  > "$KLDIR/stock.log" 2>&1 || { tail -15 "$KLDIR/stock.log"; exit 1; }

echo ">> [2/2] Computing qwen4oblit KL divergence vs stock qwen4 ..."
systemd-run --user --scope --collect --unit="llama-qwen4-kl-oblit-$$" \
  "$BIN/llama-perplexity" -m "$OBLIT" "${COMMON[@]}" --kl-divergence-base "$KLDIR/stock.kld" --kl-divergence \
  > "$KLDIR/oblit.log" 2>&1 || { tail -15 "$KLDIR/oblit.log"; exit 1; }

OUT="$HERE/raw/kl-vs-stock.txt"
{
  echo "# run_kl_vs_stock.sh (2026-12-16): qwen4oblit UD-IQ4_XS vs stock qwen4 UD-IQ4_XS"
  echo "# binary: $(git -C "$BIN/../.." log --oneline -1)"
  echo "# flags:  -c 2048 --chunks 8 -ngl 99 -ncmoe 40 -fa on -t 6 -b 2048 -ub 1024"
  echo "# --- stock qwen4 ---"
  grep -E "Final estimate|PPL|chunks" "$KLDIR/stock.log" | tail -10
  echo "# --- qwen4oblit vs stock qwen4 ---"
  grep -E "Final estimate|^Mean|^Maximum|^99\.9%|^99\.0%|^Median|^Same top|^RMS|KLD|PPL|chunks" "$KLDIR/oblit.log" | tail -40
} > "$OUT"
cat "$OUT"
