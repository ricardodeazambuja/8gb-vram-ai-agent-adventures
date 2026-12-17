#!/usr/bin/env bash
# Measure exact perplexity & KL divergence of qwen4oblit against stock qwen4 UD-IQ4_XS
# on the same fixed 8 x 2048 llama.cpp docs text (commit 7fd00690b), using the same
# qwen4-c2-avx2 binary for both so 100% of the measured KLD reflects weight differences.
#
# Optional env vars:
#   QWEN4_LLAMA     path to qwen4 llama.cpp checkout (default: ../llama.cpp-qwen4-laptop)
#   LLAMA_TEXT_REPO git checkout holding commit 7fd00690b (default: auto-detected among sibling llama.cpp* clones)
#   CORPUS          path to an already-built text file (skips git show)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BIN="${QWEN4_LLAMA:-$REPO/../llama.cpp-qwen4-laptop}/build/bin"
KLDIR="${KLDIR:-/tmp/qwen4oblit-kl}"
mkdir -p "$KLDIR" "$HERE/raw"
trap 'rm -rf "$KLDIR"' EXIT

if [ ! -x "$BIN/llama-perplexity" ]; then
  echo "ERROR: $BIN/llama-perplexity not found. Build it once with:" >&2
  echo "  mamba run -n llamacpp-cuda cmake --build \"$(dirname "$BIN")\" --target llama-perplexity" >&2
  exit 1
fi

TXT="$KLDIR/text.txt"
if [ -n "${CORPUS:-}" ]; then
  [ -s "$CORPUS" ] || { echo "ERROR: CORPUS not found or empty: $CORPUS" >&2; exit 1; }
  cp "$CORPUS" "$TXT"
else
  TEXT_REF=7fd00690ba372756c6f5d98f319e3aedfc4fc293
  TEXT_REPO="${LLAMA_TEXT_REPO:-}"
  if [ -z "$TEXT_REPO" ]; then
    for cand in "$REPO/../llama.cpp-sync1204" "$REPO/../llama.cpp-qwen4-laptop" "$REPO/../llama.cpp"; do
      if [ -d "$cand/.git" ] && git -C "$cand" cat-file -e "${TEXT_REF}^{commit}" 2>/dev/null; then
        TEXT_REPO="$cand"
        break
      fi
    done
  fi
  if [ -z "$TEXT_REPO" ] || ! git -C "$TEXT_REPO" cat-file -e "${TEXT_REF}^{commit}" 2>/dev/null; then
    echo "ERROR: commit $TEXT_REF not found in any sibling llama.cpp checkout (needed for the fixed 16K KL corpus)." >&2
    echo "Fetch it once or pass CORPUS=/path/to/text.txt:" >&2
    echo "  git -C ../llama.cpp-qwen4-laptop fetch --depth 1 https://github.com/ricardodeazambuja/llama.cpp $TEXT_REF" >&2
    exit 1
  fi
  for f in README.md docs/build.md docs/function-calling.md docs/multimodal.md docs/speculative.md tools/server/README.md; do
    git -C "$TEXT_REPO" show "${TEXT_REF}:$f"
  done > "$TXT"
fi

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
