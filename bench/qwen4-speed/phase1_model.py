#!/usr/bin/env python3
"""Phase 1: a simple time model of one decoded token and of one prefill ubatch, from the committed raw files.

  python3 bench/qwen4-speed/phase1_model.py

Inputs (all under raw/): bytes_per_token-iq4xs-ncmoe38.txt, membw-*.txt, pcie_bw-*.txt,
phase1-sync1204-{threads,ncmoe,poll,repack,graphs-on,graphs-off}.jsonl, and the base runs' samples (GPU util).
"""
import glob, json, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw")
J = lambda name: [json.loads(l) for l in open(os.path.join(RAW, f"phase1-sync1204-{name}.jsonl"))]
bpt = json.loads(open(os.path.join(RAW, "bytes_per_token-iq4xs-ncmoe38.txt")).read().splitlines()[-1])
membw = max(float(m) for f in glob.glob(os.path.join(RAW, "membw-*.txt"))
            for m in re.findall(r"best\s+([\d.]+)", open(f).read()))
pcie = max(float(m) for f in glob.glob(os.path.join(RAW, "pcie_bw-*.txt"))
           for m in re.findall(r"H2D\s+([\d.]+)", open(f).read()))
GB = 1e9; MiB = 2**20
routed = bpt["routed_mib_per_token"] * MiB

print("== decode")
ceiling = membw * GB / routed
print(f"RAM read best {membw} GB/s; routed experts {bpt['routed_mib_per_token']:.0f} MiB/token -> ceiling {ceiling:.1f} tok/s")
nc = {d["n_cpu_moe"]: d["avg_ts"] for d in J("ncmoe")}
t30, t38 = 1 / nc[30], 1 / nc[38]
per_layer = (t38 - t30) / 8
print(f"NCMOE sweep: {', '.join(f'{k}: {v:.2f}' for k, v in sorted(nc.items()))} tok/s")
print(f"  one expert layer CPU instead of GPU: +{per_layer * 1e3:.3f} ms/token; 38 CPU layers ~{38 * per_layer * 1e3:.1f} ms "
      f"of {t38 * 1e3:.1f} ms; the rest {(t38 - 38 * per_layer) * 1e3:.1f} ms")
print(f"  CPU expert phase alone would read at {routed / (38 * per_layer) / GB:.1f} GB/s")
th = {d["n_threads"]: d["avg_ts"] for d in J("threads")}
print("threads: " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(th.items())) + " tok/s")
one = float(re.search(r"threads  1  best\s+([\d.]+)", open(glob.glob(os.path.join(RAW, "membw-*.txt"))[0]).read()).group(1))
print(f"  1 thread reads experts at {routed * th[1] / GB:.1f} GB/s (one thread can stream {one} GB/s)")
for name in ("poll", "repack", "graphs-on", "graphs-off"):
    print(f"{name}: " + ", ".join(f"{d['avg_ts']:.2f}±{d['stddev_ts']:.2f}" for d in J(name)) + " tok/s")
util = []
for f in glob.glob(os.path.join(RAW, "*-base", "samples.jsonl")):
    util += [json.loads(l)["gpu_util"] for l in open(f) if json.loads(l)["mark"].startswith("prose")]
print(f"GPU utilization during prose decode: median {statistics.median(util):.0f}% "
      f"-> GPU busy ~{statistics.median(util) / 100 * t38 * 1e3:.0f} ms of a {t38 * 1e3:.0f} ms token")

print("== prefill (16K prompt, -ub 1024)")
cpu_expert_bytes = (bpt["expert_mib_min"] + bpt["expert_mib_max"]) / 2 * MiB * bpt["n_expert"] * bpt["cpu_expert_layers"]
print(f"experts held on the CPU: ~{cpu_expert_bytes / GB:.1f} GB (mean expert size x 256 x 38); PCIe H2D {pcie} GB/s")
up = cpu_expert_bytes / (pcie * GB)
for ub in (1024, 2048, 4096):
    n = 16000 / ub
    print(f"  ub {ub}: {n:.1f} ubatches x {up:.2f} s upload = {n * up:.1f} s of uploads for 16K tokens "
          f"-> upload-bound ceiling {16000 / (n * up):.0f} tok/s")
