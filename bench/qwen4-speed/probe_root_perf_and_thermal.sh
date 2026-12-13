#!/bin/sh
# Pre-Stage-3 root probe (Part 2: set Performance mode + n=2 & GOMP_SPINCOUNT=0 perf hotspots).
# Uses llama-bench (non-interactive, ~25 s total) and leaves Dell thermal mode in Performance.
set -eu

REPO="/home/ricardodeazambuja/backup/GitStuff/8gb-vram-ai-agent-adventures"
BENCH="/home/ricardodeazambuja/backup/GitStuff/llama.cpp-qwen4-laptop/build/bin/llama-bench"
MODEL="$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

cleanup() {
  rm -f /tmp/perf_n2_p50.data /tmp/perf_n1_g0.data
}
trap cleanup EXIT

echo "=== 1. Set Dell thermal mode to Performance ==="
smbios-thermal-ctl --set-thermal-mode=performance
smbios-thermal-ctl -g | grep -A2 "Current Thermal Modes"

echo ""
echo "=== 2. perf CPU hotspots: n=2 batch (MTP-verify equivalent, NCMOE 40, pp2 r=40, -t 6) ==="
perf record -F 999 -e cycles -o /tmp/perf_n2_p50.data -- \
  runuser -u ricardodeazambuja -- env GGML_OP_OFFLOAD_MIN_BATCH=192 \
  "$BENCH" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -p 2 -n 0 -r 40 -ncmoe 40 -t 6 -o jsonl >/dev/null 2>&1
perf report -i /tmp/perf_n2_p50.data --stdio --no-children --percent-limit 0.5 -n 2>/dev/null | head -n 45

echo ""
echo "=== 3. perf CPU hotspots: n=1 decode with GOMP_SPINCOUNT=0 (NCMOE 40, tg256 r=1, -t 6) ==="
perf record -F 999 -e cycles -o /tmp/perf_n1_g0.data -- \
  runuser -u ricardodeazambuja -- env GOMP_SPINCOUNT=0 \
  "$BENCH" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -p 0 -n 256 -r 1 -ncmoe 40 -t 6 -o jsonl >/dev/null 2>&1
perf report -i /tmp/perf_n1_g0.data --stdio --no-children --percent-limit 0.5 -n 2>/dev/null | head -n 45
