#!/usr/bin/env bash
# Phase 2/4 probe: decode (llama-bench tg128, NCMOE 38, 6 threads) on two builds, with the GPU's PowerMizer mode
# at 0 (adaptive, the default) and 1 (prefer maximum performance). The mode is a per-session X setting
# (nvidia-settings, no root); the script sets it back to what it was when it ends.
#   bash bench/qwen4-speed/probe_build_clock.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
M="$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
export DISPLAY="${DISPLAY:-:1}"
pm() { nvidia-settings -a "[gpu:0]/GpuPowerMizerMode=$1" >/dev/null; }
orig=$(nvidia-settings -t -q "[gpu:0]/GpuPowerMizerMode")
trap 'pm "$orig"; echo ">> PowerMizer back to $orig"' EXIT
OUT="$HERE/raw/probe-build-clock.jsonl"; : > "$OUT"
for mode in 0 1; do
  pm "$mode"
  for b in sync1204 qwen4-laptop; do
    echo ">> PowerMizer $mode, build $b"
    clk="$HERE/raw/probe-build-clock-$b-pm$mode.clk"
    nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv,noheader,nounits -lms 500 > "$clk" &
    smi=$!
    systemd-run --user --scope --collect --unit="llama-qwen4-probe-$b-$mode-$$" \
      "$REPO/../llama.cpp-$b/build/bin/llama-bench" -m "$M" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 3 \
      -ncmoe 38 -t 6 -o jsonl 2>/dev/null > "$HERE/raw/probe-build-clock-$b-pm$mode.jsonl"
    kill $smi
    python3 - "$HERE/raw/probe-build-clock-$b-pm$mode.jsonl" "$clk" <<'P'
import json, statistics, sys
d = json.loads(open(sys.argv[1]).readline())
rows = [[float(x) for x in l.split(",")] for l in open(sys.argv[2]) if l.strip()]
busy = [r for r in rows if r[2] > 5]   # samples while the GPU did something (not loading)
print(f"   {d['avg_ts']:.2f} +- {d['stddev_ts']:.2f} tok/s; GPU while busy: SM MHz median "
      f"{statistics.median(r[0] for r in busy):.0f}, W {statistics.median(r[1] for r in busy):.1f}, util "
      f"{statistics.median(r[2] for r in busy):.0f}%")
P
  done
done
