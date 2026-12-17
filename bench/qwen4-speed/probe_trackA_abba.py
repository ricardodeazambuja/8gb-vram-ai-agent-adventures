#!/usr/bin/env python3
"""Thermal-controlled ABBA llama-bench comparison of two Qwen4 GGUF files."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_pre_stage3 import BENCH, GpuSampler, cpu_pkg_c

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def run_case(label, model_path, ncmoe=40, threads=6, offload_min=192, prompts="32,64,512", gens="256", reps=2):
    env = os.environ.copy()
    env["GGML_OP_OFFLOAD_MIN_BATCH"] = str(offload_min)
    # Cool down briefly if very hot
    t0 = time.time()
    while cpu_pkg_c() > 68.0 and time.time() - t0 < 60:
        time.sleep(2.0)
    sampler = GpuSampler(0.2)
    sampler.start()
    cmd = [
        "systemd-run", "--user", "--scope", "--collect", "--unit", f"q4-abba-{label}-{int(time.time())}",
        BENCH,
        "-m", model_path,
        "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", prompts, "-n", gens, "-r", str(reps),
        "-ncmoe", str(ncmoe), "-t", str(threads),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--name-a", default="stock")
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--name-b", required=True)
    ap.add_argument("--model-b", required=True)
    ap.add_argument("--out", required=True, help="Output raw summary path")
    ap.add_argument("--prompts", default="32,64,512")
    ap.add_argument("--gens", default="256")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ncmoe", type=int, default=40)
    a = ap.parse_args()

    keys = [f"pp{x}" for x in a.prompts.split(",") if x] + [f"tg{x}" for x in a.gens.split(",") if x]
    order = [(a.name_a, a.model_a), (a.name_b, a.model_b), (a.name_b, a.model_b), (a.name_a, a.model_a)]
    grouped = {a.name_a: [], a.name_b: []}
    out = [f"=== ABBA llama-bench: {a.name_a} vs {a.name_b} (NCMOE {a.ncmoe}, -t 6, offload=192) ==="]

    for i, (name, path) in enumerate(order):
        res, g, c_end = run_case(f"{i}-{name}", path, ncmoe=a.ncmoe, prompts=a.prompts, gens=a.gens, reps=a.reps)
        grouped[name].append((res, g, c_end))
        metrics_str = " ".join(f"{k}={res[k]:6.2f}" for k in keys)
        line = (
            f"run {i+1} {name:16s}: {metrics_str} | "
            f"GPU sm={g.get('sm_med', 0):.0f} MHz, vram={g.get('peak_vram', 0):.0f} MiB, "
            f"gpuC={g.get('max_gpu_c', 0):.0f}, cpuC={c_end:.0f}"
        )
        print(line, flush=True)
        out.append(line)
        time.sleep(2.0)

    out.append("\n--- ABBA means ---")
    means = {}
    for name in (a.name_a, a.name_b):
        means[name] = {k: statistics.mean(x[0][k] for x in grouped[name]) for k in keys}
        means[name]["sm"] = statistics.mean(x[1].get("sm_med", 0) for x in grouped[name])
        means[name]["vram"] = max(x[1].get("peak_vram", 0) for x in grouped[name])

    for name in (a.name_a, a.name_b):
        parts = []
        for k in keys:
            val = means[name][k]
            if name == a.name_a:
                parts.append(f"{k}={val:6.2f}")
            else:
                pct = (val / means[a.name_a][k] - 1.0) * 100.0
                parts.append(f"{k}={val:6.2f} ({pct:+5.1f}%)")
        line = f"{name:16s}: {' | '.join(parts)} | sm={means[name]['sm']:.0f} MHz | vram={means[name]['vram']:.0f} MiB"
        print(line, flush=True)
        out.append(line)

    text = "\n".join(out) + "\n"
    with open(a.out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
