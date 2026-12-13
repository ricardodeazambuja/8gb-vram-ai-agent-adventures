#!/usr/bin/env python3
"""Verify two surprise zero-C++ discoveries from probe_pre_stage3.py:
  1. --spec-draft-n-ubatch {256,512} -ctkd q8_0 -ctvd q8_0 + blk.40 on GPU at 64K -ub 4096.
  2. --poll 50 vs 0 ABBA (tg256 r=2) to control for thermal order.
"""
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request

from probe_pre_stage3 import (
    BENCH, MODEL, PORT, BASE_URL, GpuSampler,
    build_code_payload, chat_req, cpu_pkg_c, gpu_sample, start_server, stop_server,
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def main():
    out = []
    base_vram = gpu_sample()["vram"]
    out.append(f"=== ZERO-C++ FOLLOW-UP (desktop VRAM={base_vram:.0f} MiB) ===")

    # 1. Test 64K -ub 4096 + MTP1 + blk.40 on GPU with --spec-draft-n-ubatch 512 & 256 + q8_0 draft KV
    code_8k = build_code_payload(28000)
    configs = [
        ("baseline-stage2-64k", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ot", r"blk\.40\.ffn_.*_exps=CPU"]),
        ("gpu-blk40-dub512-q8", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-ubatch", "512", "-ctkd", "q8_0", "-ctvd", "q8_0"]),
        ("gpu-blk40-dub256-q8", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-ubatch", "256", "-ctkd", "q8_0", "-ctvd", "q8_0"]),
        ("cpu-blk40-dub512-q8", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-ubatch", "512", "-ctkd", "q8_0", "-ctvd", "q8_0", "-ot", r"blk\.40\.ffn_.*_exps=CPU"]),
    ]
    out.append("\n=== PART 1: 64K -ub 4096 MTP VRAM + speed with --spec-draft-n-ubatch & -ctkd/-ctvd q8_0 ===")
    for label, flags in configs:
        log_p = f"/tmp/probe_zcpp_{label}.log"
        proc, lf = start_server(f"q4-z-{label}-{int(time.time())}", flags, ctx=65536, ubatch=4096, log_path=log_p)
        start_vram = gpu_sample()["vram"]
        sampler = GpuSampler(0.25)
        sampler.start()
        r_code = chat_req(
            [
                {"role": "system", "content": "You are a precise systems coding assistant."},
                {"role": "user", "content": "Review these files and list the exact CLI flags and defaults for qwen4, quoting key code lines:\n" + code_8k},
            ],
            max_tokens=256,
        )
        g = sampler.stop()
        c_end = cpu_pkg_c()
        stop_server(proc, lf)
        log_txt = open(log_p).read()
        buf_lines = [
            ln.strip() for ln in log_txt.splitlines()
            if re.search(r"(CUDA0 (model|KV|compute|h_nextn) buffer size|creating MTP draft|does not match expectation)", ln)
        ]
        acc = (r_code["draft_accepted"] / r_code["draft_n"] * 100.0) if r_code.get("draft_n") else 0.0
        out.append(
            f"\n--- {label}: startup VRAM={start_vram:.0f} MiB (server=+{start_vram - base_vram:.0f} MiB, peak={g.get('peak_vram',0):.0f} MiB) ---"
        )
        for bl in buf_lines:
            out.append("  " + bl)
        out.append(
            f"  code_11k: prompt={r_code['prompt_n']} in {r_code['prompt_ms']:.0f} ms ({r_code['prefill_tps']:.2f} tok/s) | "
            f"gen={r_code['gen_n']} @ {r_code['decode_tps']:.2f} tok/s | draft={r_code['draft_accepted']}/{r_code['draft_n']} ({acc:.1f}%)"
        )
        out.append(
            f"  GPU: sm med={g.get('sm_med',0):.0f} ({g.get('sm_min',0):.0f}-{g.get('sm_max',0):.0f}) MHz, "
            f"W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.5)

    # 2. ABBA --poll 50 -> 0 -> 0 -> 50 (tg256 r=2)
    out.append("\n=== PART 2: ABBA --poll 50 vs 0 (NCMOE 40, tg256 r=2, -t 6) ===")
    poll_res = {0: [], 50: []}
    for i, poll in enumerate((50, 0, 0, 50)):
        sampler = GpuSampler(0.2)
        sampler.start()
        cmd = [
            "systemd-run", "--user", "--scope", "--unit", f"q4-poll-abba-{i}-{int(time.time())}",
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
        poll_res[poll].append((j["avg_ts"], g.get("sm_med", 0), g.get("w_med", 0), g.get("max_gpu_c", 0), c_end))
        out.append(
            f"run {i+1} poll={poll:2d}: avg={j['avg_ts']:.2f} +/- {j['stddev_ts']:.2f} tok/s | "
            f"GPU sm med={g.get('sm_med',0):.0f} MHz, W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.0)

    for p in (50, 0):
        out.append(
            f"ABBA mean poll={p:2d}: decode={statistics.mean(x[0] for x in poll_res[p]):.2f} tok/s, "
            f"sm={statistics.mean(x[1] for x in poll_res[p]):.0f} MHz, "
            f"max_gpuC={statistics.mean(x[3] for x in poll_res[p]):.1f}, "
            f"end_cpuC={statistics.mean(x[4] for x in poll_res[p]):.1f}"
        )

    raw_path = os.path.join(REPO, "bench/qwen4-speed/raw/zero-cpp-wins-20261213.txt")
    text = "\n".join(out) + "\n"
    with open(raw_path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
