#!/usr/bin/env python3
"""ABBA check of GOMP_SPINCOUNT (default=300000 vs 0 vs 5000 vs 30000) in Dell Performance mode."""
import json
import os
import statistics
import subprocess
import time

from probe_pre_stage3 import BENCH, MODEL, GpuSampler, cpu_pkg_c

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def run_one(label, spin_val):
    env = os.environ.copy()
    if spin_val is None:
        env.pop("GOMP_SPINCOUNT", None)
    else:
        env["GOMP_SPINCOUNT"] = str(spin_val)
    sampler = GpuSampler(0.2)
    sampler.start()
    cmd = [
        "systemd-run", "--user", "--scope", "--unit", f"q4-gomp-{label}-{int(time.time())}",
        BENCH,
        "-m", MODEL,
        "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "0", "-n", "256", "-r", "2",
        "-ncmoe", "40", "-t", "6",
        "-o", "jsonl",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    g = sampler.stop()
    c_end = cpu_pkg_c()
    j = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip().startswith("{")][0]
    return j["avg_ts"], j["stddev_ts"], g, c_end


def main():
    out = ["=== GOMP_SPINCOUNT sweep in Dell Performance mode (NCMOE 40, tg256 r=2, -t 6) ==="]
    order = [
        ("default-1", None),
        ("spin0-1", 0),
        ("spin5k-1", 5000),
        ("spin30k-1", 30000),
        ("spin30k-2", 30000),
        ("spin5k-2", 5000),
        ("spin0-2", 0),
        ("default-2", None),
    ]
    grouped = {}
    for label, val in order:
        key = "default" if val is None else f"spin{val}"
        avg, sd, g, c_end = run_one(label, val)
        grouped.setdefault(key, []).append((avg, g.get("sm_med", 0), g.get("w_med", 0), g.get("max_gpu_c", 0), c_end))
        out.append(
            f"{label:10s}: avg={avg:.2f} +/- {sd:.2f} tok/s | "
            f"GPU sm med={g.get('sm_med',0):.0f} ({g.get('sm_min',0):.0f}-{g.get('sm_max',0):.0f}) MHz, "
            f"W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.0)

    out.append("\n--- ABBA means ---")
    for key in ("default", "spin0", "spin5000", "spin30000"):
        xs = grouped[key]
        out.append(
            f"{key:10s}: decode={statistics.mean(x[0] for x in xs):.2f} tok/s | "
            f"sm={statistics.mean(x[1] for x in xs):.0f} MHz, "
            f"W={statistics.mean(x[2] for x in xs):.1f}, "
            f"max_gpuC={statistics.mean(x[3] for x in xs):.1f}, "
            f"end_cpuC={statistics.mean(x[4] for x in xs):.1f}"
        )
    text = "\n".join(out) + "\n"
    with open(os.path.join(REPO, "bench/qwen4-speed/raw/gomp-spincount-20261213.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
