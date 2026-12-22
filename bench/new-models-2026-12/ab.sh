#!/bin/bash
# ab.sh OUT KEY...: qwen-bench speed per launcher key, GPU clock/power/temp sampled
cd "$(dirname "$0")/../.." || exit 1; O=$1; shift; mkdir -p "$O"; i=0
# shellcheck disable=SC2046  # MTP=1 is added only for KEY+mtp
for k in "$@"; do i=$((i+1)); t="$i-$k"
 systemd-run --user --scope --unit=llama-ab -p MemoryMax=26G env QMODEL=${k%%+*} $([[ $k == *+mtp* ]] && echo MTP=1) EXTRA_ARGS="$AB_EXTRA" bash scripts/run-qwen.sh >"$O/$t.server.log" 2>&1 &
 up=0; for _ in $(seq 420); do curl -sf localhost:8080/health >/dev/null && { up=1; break; }; sleep 1; done
 [ $up = 1 ] || { echo "$t FAILED"; tail -4 "$O/$t.server.log"|cut -c1-200; systemctl --user stop llama-ab.scope; sleep 3; continue; }
 nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader,nounits -l 2 >"$O/$t.gpu" & g=$!
 timeout 400 python3 scripts/qwen-bench.py >"$O/$t.txt" 2>&1; kill $g
 systemctl --user stop llama-ab.scope; sleep 4; python3 -c "import os,glob
for f in glob.glob(\"models/nemotron-l*/*.gguf\")+glob.glob(\"models/qwen4*/*/*.gguf\"):
  d=os.open(f,0);os.posix_fadvise(d,0,0,4);os.close(d)"
 echo "$t | $(grep -o 'gen [0-9.]* t/s' "$O/$t.txt"|head -1) | $(grep -oE '[0-9]+ tokens at [0-9.]+ t/s' "$O/$t.txt") | $(python3 -c "
import sys,statistics as s;r=[l.split(', ') for l in open('$O/$t.gpu')];m=lambda i:s.median(float(x[i]) for x in r)
print('MHz',m(0),'W',m(1),'C',m(2),'MiB max',max(int(x[3]) for x in r),'throttle',{x[4].strip() for x in r})")"
done
