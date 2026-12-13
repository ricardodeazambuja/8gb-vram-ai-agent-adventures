#!/bin/sh
# P1b + P2 root probe for Qwen4 laptop speed (run once via peekexec).
# 1. Measures CPU dTLB/LLC/IPC counters via `perf stat` on llama-bench (running llama-bench as unprivileged user).
# 2. Compares Dell thermal mode (Balanced vs Performance) and CPU max_perf_pct (100 vs 75) on decode speed and thermals.
# Always restores Balanced thermal mode and max_perf_pct=100 on exit.
set -eu

REPO="/home/ricardodeazambuja/backup/GitStuff/8gb-vram-ai-agent-adventures"
BIN="/home/ricardodeazambuja/backup/GitStuff/llama.cpp-qwen4-laptop/build/bin/llama-bench"
MODEL="$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MAX_PCT="/sys/devices/system/cpu/intel_pstate/max_perf_pct"
ORIG_PCT="$(cat "$MAX_PCT")"

cleanup() {
  echo "$ORIG_PCT" > "$MAX_PCT" || true
  smbios-thermal-ctl --set-thermal-mode=balanced >/dev/null 2>&1 || true
  echo "== restored max_perf_pct=$(cat "$MAX_PCT"), thermal=$(smbios-thermal-ctl -g | grep -A1 'Current Thermal Modes' | tail -1 | tr -d ' \t')"
}
trap cleanup EXIT

run_case() {
  label="$1"
  clk="/tmp/p1b_${label}.clk"
  nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$clk" &
  smi=$!
  out="$(runuser -u ricardodeazambuja -- "$BIN" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 256 -r 2 -ncmoe 40 -t 6 -o jsonl 2>/dev/null)"
  kill "$smi" 2>/dev/null || true
  wait "$smi" 2>/dev/null || true
  cpu_c="$(awk '{printf "%.0f", $1/1000}' /sys/class/thermal/thermal_zone10/temp 2>/dev/null || echo '?')"
  echo "== $label (end cpu_pkg=${cpu_c}C, max_perf_pct=$(cat "$MAX_PCT"))"
  echo "$out"
  python3 - "$clk" <<'PY'
import statistics, sys
rows = []
for l in open(sys.argv[1]):
    if l.strip():
        try: rows.append([float(x) for x in l.split(",")])
        except ValueError: pass
busy = [r for r in rows if r[3] > 5]
if busy:
    print(f"   GPU busy ({len(busy)}): sm_mhz min={min(r[0] for r in busy):.0f} med={statistics.median(r[0] for r in busy):.0f} max={max(r[0] for r in busy):.0f} | W med={statistics.median(r[1] for r in busy):.1f} max={max(r[1] for r in busy):.1f} | max_gpuC={max(r[2] for r in busy):.0f} | util med={statistics.median(r[3] for r in busy):.0f}%")
PY
  rm -f "$clk"
}

echo "== P2: perf stat CPU dTLB/LLC/IPC (NCMOE 40, tg128 r=2, -t 6)"
perf stat -e cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,dTLB-loads,dTLB-load-misses -- \
  runuser -u ricardodeazambuja -- "$BIN" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 2 -ncmoe 40 -t 6 -o jsonl >/dev/null

echo "== P1b: thermal mode & CPU turbo cap comparison"
run_case "balanced_pct100"

smbios-thermal-ctl --set-thermal-mode=performance >/dev/null
run_case "performance_pct100"

echo 75 > "$MAX_PCT"
run_case "performance_pct75"
