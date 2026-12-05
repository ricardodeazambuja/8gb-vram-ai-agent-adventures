#!/usr/bin/env bash
# Qwen4 with the vision projector on by default (2026-12-05): does loading it change text speed or VRAM?
# Runs qwen-bench with the projector (new default) and without (--no-image), same session, then one image
# request through the OpenAI API. Output: bench/qwen4/vision-default/*.txt
set -u
cd "$(dirname "$0")/../../.." || exit 1
OUT=bench/qwen4/vision-default
img_test() {
  python3 - "$1" <<'PY'
import base64, json, sys, time, urllib.request
b64 = base64.b64encode(open(sys.argv[1], 'rb').read()).decode()
body = {"messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe this image in one sentence."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
    "max_tokens": 2048}
t = time.time()
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=900))
    m = r["choices"][0]["message"]
    print(f"== image: ok in {time.time()-t:.0f}s, prompt {r['usage']['prompt_tokens']} tokens")
    print("   answer:", (m.get("content") or "")[:300].replace("\n", " "))
except urllib.error.HTTPError as e:
    print(f"== image: HTTP {e.code}: {e.read().decode()[:200]}")
PY
}
run() { # label, llm args...
  local label=$1; shift
  scripts/llm stop >/dev/null 2>&1
  echo "== $label: $(date +%T)" | tee "$OUT/$label.txt"
  scripts/llm qwen4 serve "$@" 2>&1 | tail -3 | tee -a "$OUT/$label.txt"
  grep -E "multimodal" /tmp/llm-qwen4.log | head -2 | sed "s#$PWD/##g" | tee -a "$OUT/$label.txt"
  echo "== VRAM in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a "$OUT/$label.txt"
  python3 scripts/qwen-bench.py 2>&1 | tee -a "$OUT/$label.txt"
  img_test bench/vision/items/cad-plate-1.png | tee -a "$OUT/$label.txt"
  echo "== VRAM after: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a "$OUT/$label.txt"
}
run with-projector
run no-projector --no-image
scripts/llm stop >/dev/null 2>&1
echo DONE
