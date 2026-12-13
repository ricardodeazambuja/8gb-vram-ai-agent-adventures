#!/usr/bin/env python3
"""Thermal-controlled ABBA comparison of stock vs C2 AVX2 (no-prefetch vs row-prefetch) on Qwen4."""
import json
import os
import shutil
import statistics
import subprocess
import time

from probe_pre_stage3 import BENCH, MODEL, GpuSampler, cpu_pkg_c

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BIN_DIR = os.path.abspath(os.path.join(REPO, "../llama.cpp-qwen4-laptop/build/bin"))


def install(cpu_so, base_so):
    shutil.copy2(cpu_so, os.path.join(BIN_DIR, "libggml-cpu.so.1.2.0"))
    shutil.copy2(base_so, os.path.join(BIN_DIR, "libggml-base.so.1.2.0"))


def run_case(label):
    env = os.environ.copy()
    env["GGML_OP_OFFLOAD_MIN_BATCH"] = "192"
    sampler = GpuSampler(0.2)
    sampler.start()
    cmd = [
        "systemd-run", "--user", "--scope", "--unit", f"q4-c2abba-{label}-{int(time.time())}",
        BENCH,
        "-m", MODEL,
        "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "32,64", "-n", "256", "-r", "2",
        "-ncmoe", "40", "-t", "6",
        "-o", "jsonl",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    g = sampler.stop()
    c_end = cpu_pkg_c()
    js = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
    by_test = {}
    for j in js:
        k = f"pp{j['n_prompt']}" if j["n_prompt"] > 0 else f"tg{j['n_gen']}"
        by_test[k] = j["avg_ts"]
    return by_test, g, c_end


def main():
    out = ["=== C2 AVX2 ABBA comparison (Dell Performance, NCMOE 40, -t 6, offload=192) ==="]
    variants = {
        "stock-omp":   ("/tmp/ggml_stock_omp/libggml-cpu.so.1.2.0", "/tmp/ggml_stock_omp/libggml-base.so.1.2.0"),
        "stock-noomp": ("/tmp/ggml_noomp/libggml-cpu.so.1.2.0",     "/tmp/ggml_noomp/libggml-base.so.1.2.0"),
        "c2-v4":       ("/tmp/ggml_c2_v4/libggml-cpu.so.1.2.0",     "/tmp/ggml_noomp/libggml-base.so.1.2.0"),
    }
    order = [
        "stock-omp", "stock-noomp", "c2-v4",
        "c2-v4", "stock-noomp", "stock-omp",
    ]
    grouped = {k: [] for k in variants}
    for i, key in enumerate(order):
        install(*variants[key])
        res, g, c_end = run_case(f"{i}-{key}")
        grouped[key].append((res["pp32"], res["pp64"], res["tg256"], g.get("sm_med", 0), g.get("max_gpu_c", 0), c_end))
        out.append(
            f"run {i+1} {key:12s}: pp32={res['pp32']:6.2f} pp64={res['pp64']:6.2f} tg256={res['tg256']:5.2f} | "
            f"GPU sm={g.get('sm_med',0):.0f} MHz, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.0)

    out.append("\n--- ABBA means ---")
    base_tg = statistics.mean(x[2] for x in grouped["stock-omp"])
    base_p32 = statistics.mean(x[0] for x in grouped["stock-omp"])
    base_p64 = statistics.mean(x[1] for x in grouped["stock-omp"])
    for key in ("stock-omp", "stock-noomp", "c2-v4"):
        xs = grouped[key]
        p32 = statistics.mean(x[0] for x in xs)
        p64 = statistics.mean(x[1] for x in xs)
        tg  = statistics.mean(x[2] for x in xs)
        sm  = statistics.mean(x[3] for x in xs)
        out.append(
            f"{key:12s}: pp32={p32:6.2f} ({(p32/base_p32-1)*100:+5.1f}%) | "
            f"pp64={p64:6.2f} ({(p64/base_p64-1)*100:+5.1f}%) | "
            f"tg256={tg:5.2f} ({(tg/base_tg-1)*100:+5.1f}%) | sm={sm:.0f} MHz"
        )
    # Restore c2-v4 as default active build
    install(*variants["c2-v4"])
    text = "\n".join(out) + "\n"
    with open(os.path.join(REPO, "bench/qwen4-speed/raw/c2-abba-20261213.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
