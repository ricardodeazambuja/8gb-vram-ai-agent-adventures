#!/usr/bin/env bash
# Phase 1.3/1.4: where decode time goes, with llama-bench (tg128, no server, short context).
#   bash bench/qwen4-speed/phase1_sweep.sh [BIN_DIR] [TAG]
# Sweeps, each a jsonl file in raw/phase1-<TAG>-<sweep>.jsonl:
#   threads  -t 1..6, 8, 12 at NCMOE 38        -> compute- or bandwidth-bound? (scaling curve)
#   ncmoe    NCMOE 30, 34, 38, 40 at -t 6       -> seconds per token per CPU expert layer (linear fit)
#   poll     --poll 0 / 50 / 100                -> thread wake-up cost
#   repack   --repack 0 / 1                     -> CPU weight layout
# Same model, -fa on, q8_0 KV as the launcher. Run alone: no server, no build, no other big job.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
BIN="${1:-$REPO/../llama.cpp-sync1204/build/bin}"; TAG="${2:-sync1204}"
M="$REPO/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 21 ] || { echo "only ${avail} GiB available"; exit 1; }
pgrep -f '[l]lama-server' >/dev/null && { echo "a llama-server is running"; exit 1; }
B=( "$BIN/llama-bench" -m "$M" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 3 -o jsonl )
run() { local name=$1; shift
  echo ">> $name: $*"
  systemd-run --user --scope --collect --unit="llama-qwen4-bench-$name-$$" \
    "${B[@]}" "$@" > "$HERE/raw/phase1-$TAG-$name.jsonl" 2> "$HERE/raw/phase1-$TAG-$name.log" || echo "!! $name failed"
  python3 - "$HERE/raw/phase1-$TAG-$name.jsonl" <<'E'
import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    print(f"   t={d['n_threads']:2} ncmoe={d.get('n_cpu_moe')} poll={d.get('poll')} repack={d.get('repack')} "
          f"tg={d['avg_ts']:.2f} ± {d['stddev_ts']:.2f} tok/s")
E
}
run threads -ncmoe 38 -t 1,2,3,4,5,6,8,12
run ncmoe   -ncmoe 30,34,38,40 -t 6
run poll    -ncmoe 38 -t 6 --poll 0,50,100
run repack  -ncmoe 38 -t 6 --repack 0,1
