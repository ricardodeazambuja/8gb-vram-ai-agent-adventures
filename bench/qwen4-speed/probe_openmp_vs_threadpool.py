#!/usr/bin/env python3
"""ABBA comparison of GGML_OPENMP=ON (libgomp) vs GGML_OPENMP=OFF (native ggml_threadpool, poll=50 & poll=100)."""
import json
import os
import shutil
import statistics
import subprocess
import time

from probe_pre_stage3 import BENCH, MODEL, GpuSampler, cpu_pkg_c

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BIN_DIR = os.path.abspath(os.path.join(REPO, "../llama.cpp-qwen4-laptop/build/bin"))


def install_libs(src_dir):
    for fn in ("libggml-cpu.so.1.2.0", "libggml-base.so.1.2.0"):
        shutil.copy2(os.path.join(src_dir, fn), os.path.join(BIN_DIR, fn))


def run_bench(label, poll):
    sampler = GpuSampler(0.2)
    sampler.start()
    cmd = [
        "systemd-run", "--user", "--scope", "--unit", f"q4-omp-{label}-{int(time.time())}",
        BENCH,
        "-m", MODEL,
        "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "0", "-n", "256", "-r", "2",
        "-ncmoe", "40", "-t", "6",
        "--poll", str(poll),
        "-o", "jsonl",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    g = sampler.stop()
    c_end = cpu_pkg_c()
    j = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip().startswith("{")][0]
    return j["avg_ts"], j["stddev_ts"], g, c_end


def main():
    out = ["=== GGML_OPENMP=ON vs GGML_OPENMP=OFF (native ggml_threadpool) ABBA (Dell Performance, NCMOE 40, tg256 r=2, -t 6) ==="]
    cases = [
        ("omp-p50-1", "/tmp/ggml_stock_omp", 50),
        ("noomp-p50-1", "/tmp/ggml_noomp", 50),
        ("noomp-p100-1", "/tmp/ggml_noomp", 100),
        ("noomp-p100-2", "/tmp/ggml_noomp", 100),
        ("noomp-p50-2", "/tmp/ggml_noomp", 50),
        ("omp-p50-2", "/tmp/ggml_stock_omp", 50),
    ]
    grouped = {}
    for label, src, poll in cases:
        install_libs(src)
        key = label.rsplit("-", 1)[0]
        avg, sd, g, c_end = run_bench(label, poll)
        grouped.setdefault(key, []).append((avg, g.get("sm_med", 0), g.get("w_med", 0), g.get("max_gpu_c", 0), c_end))
        out.append(
            f"{label:14s}: avg={avg:.2f} +/- {sd:.2f} tok/s | "
            f"GPU sm med={g.get('sm_med',0):.0f} ({g.get('sm_min',0):.0f}-{g.get('sm_max',0):.0f}) MHz, "
            f"W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.0)

    out.append("\n--- ABBA means ---")
    for key in ("omp-p50", "noomp-p50", "noomp-p100"):
        xs = grouped[key]
        out.append(
            f"{key:12s}: decode={statistics.mean(x[0] for x in xs):.2f} tok/s | "
            f"sm={statistics.mean(x[1] for x in xs):.0f} MHz, "
            f"W={statistics.mean(x[2] for x in xs):.1f}, "
            f"max_gpuC={statistics.mean(x[3] for x in xs):.1f}, "
            f"end_cpuC={statistics.mean(x[4] for x in xs):.1f}"
        )
    text = "\n".join(out) + "\n"
    with open(os.path.join(REPO, "bench/qwen4-speed/raw/openmp-vs-threadpool-20261213.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
