#!/usr/bin/env bash
# Stage 2.5 quality guardrails: pibench (high & low thinking, 3 repeats each = 18 runs each) + 12-item vision probe.
# Assumes pibench Docker firewall is already installed (bench/firewall.sh add).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

echo "=== [1/3] pibench qwen4 Stage 2.5 (thinking=high, 3 repeats x 6 tasks = 18 runs) ==="
RAW="$REPO/bench/results/raw-qwen4-stage2p5-high" MODELS=qwen4 REPEATS=3 bash "$REPO/bench/run-bench.sh"
RAW="$REPO/bench/results/raw-qwen4-stage2p5-high" python3 "$REPO/bench/batch_stats.py" qwen4 \
  | tee "$REPO/bench/qwen4-speed/raw/pibench-stage2p5-high.txt"

echo ""
echo "=== [2/3] pibench qwen4 Stage 2.5 (thinking=low, 3 repeats x 6 tasks = 18 runs) ==="
RAW="$REPO/bench/results/raw-qwen4-stage2p5-low" MODELS=qwen4 REPEATS=3 THINKING=low bash "$REPO/bench/run-bench.sh"
RAW="$REPO/bench/results/raw-qwen4-stage2p5-low" python3 "$REPO/bench/batch_stats.py" qwen4 \
  | tee "$REPO/bench/qwen4-speed/raw/pibench-stage2p5-low.txt"

echo ""
echo "=== [3/3] Vision probe qwen4 Stage 2.5 (12 items, scripts/llm qwen4 --image) ==="
python3 "$REPO/bench/qwen4-speed/vision_stage2p5.py" \
  | tee "$REPO/bench/qwen4-speed/raw/vision-stage2p5.txt"

echo ""
echo "=== ALL STAGE 2.5 GUARDRAILS COMPLETE ==="
