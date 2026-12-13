#!/usr/bin/env python3
"""Pre-Stage-3 non-root probes:
  1. Test #1: -lv 4 VRAM buffer breakdown (no-MTP vs MTP1 at 64K -ub 4096).
  2. Test #3a: llama-bench --poll 0 / 50 / 100 sweep (NCMOE 40, tg128 r=3).
  3. Test #2: blk.40 (MTP experts, 528 MiB) CPU vs GPU A/B at 16K -ub 4096.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
LLAMA_BIN = os.path.abspath(os.path.join(REPO, "../llama.cpp-qwen4-laptop/build/bin"))
SERVER = os.path.join(LLAMA_BIN, "llama-server")
BENCH = os.path.join(LLAMA_BIN, "llama-bench")
MODEL = os.path.join(REPO, "models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
PORT = 8092
BASE_URL = f"http://127.0.0.1:{PORT}"


def gpu_sample():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,clocks.sm,power.draw,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "vram": float(parts[0]),
        "sm": float(parts[1]),
        "w": float(parts[2]),
        "gpu_c": float(parts[3]),
        "util": float(parts[4]),
    }


def cpu_pkg_c():
    for d in sorted(os.listdir("/sys/class/hwmon")):
        name_p = f"/sys/class/hwmon/{d}/name"
        if os.path.exists(name_p) and open(name_p).read().strip() == "coretemp":
            p = f"/sys/class/hwmon/{d}/temp1_input"
            if os.path.exists(p):
                return int(open(p).read().strip()) / 1000.0
    return -1.0


class GpuSampler:
    def __init__(self, interval=0.25):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(gpu_sample())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2)
        busy = [s for s in self.samples if s["util"] >= 10]
        use = busy if busy else self.samples
        if not use:
            return {}
        return {
            "n_busy": len(busy),
            "peak_vram": max(s["vram"] for s in self.samples),
            "sm_min": min(s["sm"] for s in use),
            "sm_med": statistics.median(s["sm"] for s in use),
            "sm_max": max(s["sm"] for s in use),
            "w_med": round(statistics.median(s["w"] for s in use), 1),
            "max_gpu_c": max(s["gpu_c"] for s in use),
        }


def extract_vram_lines(log_text):
    keep = []
    pat = re.compile(
        r"(MiB|creating MTP draft|offloaded \d+/\d+|blk\.40\.ffn_gate_exps|"
        r"llama_context:.*n_ctx|llama_context:.*n_batch|llama_context:.*n_ubatch|"
        r"llama_memory_breakdown|graph_reserve|sched_reserve)"
    )
    for ln in log_text.splitlines():
        if pat.search(ln):
            keep.append(ln.strip())
    return keep


def start_server(unit_name, extra_flags, ctx=65536, ubatch=4096, log_path=None):
    env = os.environ.copy()
    env["GGML_OP_OFFLOAD_MIN_BATCH"] = "192"
    cmd = [
        "systemd-run", "--user", "--scope", "--unit", unit_name,
        SERVER,
        "-m", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", str(ctx),
        "-b", str(ubatch), "-ub", str(ubatch),
        "-ngl", "99", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-ncmoe", "40",
        "-t", "6", "-np", "1",
        "--no-warmup",
        "-lv", "4",
    ] + extra_flags
    lf = open(log_path, "w") if log_path else subprocess.PIPE
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=1) as r:
                if r.status == 200:
                    time.sleep(0.5)
                    return proc, lf
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("Server health timeout")


def stop_server(proc, lf):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    if lf and lf is not subprocess.PIPE:
        lf.close()
    time.sleep(1.5)


def chat_req(messages, max_tokens=256):
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    wall = time.time() - t0
    tim = data.get("timings", {})
    content = data["choices"][0]["message"].get("content", "")
    return {
        "wall_s": round(wall, 3),
        "prompt_n": tim.get("prompt_n"),
        "cache_n": tim.get("cache_n"),
        "prompt_ms": round(tim.get("prompt_ms", 0), 1),
        "prefill_tps": round(tim.get("prompt_per_second", 0), 2),
        "gen_n": tim.get("predicted_n"),
        "decode_tps": round(tim.get("predicted_per_second", 0), 2),
        "draft_n": tim.get("draft_n"),
        "draft_accepted": tim.get("draft_n_accepted"),
        "content_head": content[:80],
    }


def run_test1(out):
    out.append("=== TEST 1: Verbose (-lv 4) VRAM breakdown at 64K -ub 4096 (no-MTP vs MTP1) ===")
    base_vram = gpu_sample()["vram"]
    out.append(f"Baseline desktop VRAM: {base_vram:.0f} MiB")

    for label, flags in [
        ("no-mtp", []),
        ("mtp1-blk40-cpu", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ot", r"blk\.40\.ffn_.*_exps=CPU"]),
    ]:
        log_p = f"/tmp/probe_t1_{label}.log"
        proc, lf = start_server(f"q4-t1-{label}-{int(time.time())}", flags, ctx=65536, ubatch=4096, log_path=log_p)
        vram = gpu_sample()["vram"]
        stop_server(proc, lf)
        log_txt = open(log_p).read()
        out.append(f"\n--- {label}: total VRAM={vram:.0f} MiB (server +{vram - base_vram:.0f} MiB) ---")
        for ln in extract_vram_lines(log_txt):
            out.append("  " + ln)


def run_test3a(out):
    out.append("\n=== TEST 3a: llama-bench --poll 0 vs 50 vs 100 (NCMOE 40, tg128 r=3, -t 6) ===")
    for poll in (0, 50, 100):
        sampler = GpuSampler(0.2)
        sampler.start()
        cmd = [
            "systemd-run", "--user", "--scope", "--unit", f"q4-poll-{poll}-{int(time.time())}",
            BENCH,
            "-m", MODEL,
            "-ngl", "99", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-p", "0", "-n", "128", "-r", "3",
            "-ncmoe", "40", "-t", "6",
            "--poll", str(poll),
            "-o", "jsonl",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        g = sampler.stop()
        c_end = cpu_pkg_c()
        j = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip().startswith("{")][0]
        out.append(
            f"poll={poll:3d}: avg={j['avg_ts']:.2f} +/- {j['stddev_ts']:.2f} tok/s "
            f"(samples={[round(x, 2) for x in j['samples_ts']]}) | "
            f"GPU sm med={g.get('sm_med',0):.0f} ({g.get('sm_min',0):.0f}-{g.get('sm_max',0):.0f}) MHz, "
            f"W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        time.sleep(2.0)


def build_code_payload(target_chars):
    # Deterministic repo files concatenated to ~target_chars
    files = [
        "scripts/run-qwen.sh",
        "bench/qwen4-speed/harness.py",
        "bench/check_numbers.py",
        "docs/qwen4-laptop-speed.md",
    ]
    buf = []
    total = 0
    for f in files:
        txt = open(os.path.join(REPO, f)).read()
        chunk = f"\n### FILE: {f}\n```\n{txt}\n```\n"
        if total + len(chunk) > target_chars:
            chunk = chunk[: target_chars - total]
        buf.append(chunk)
        total += len(chunk)
        if total >= target_chars:
            break
    return "".join(buf)


def run_test2(out):
    out.append("\n=== TEST 2: blk.40 (MTP experts, 528 MiB) CPU vs GPU ABBA (16K, -ub 4096, NCMOE 40, MTP1) ===")
    base_vram = gpu_sample()["vram"]
    code_8k = build_code_payload(28000)
    tool_3k = build_code_payload(12000)[4000:]

    results = {}
    arms = [
        ("blk40-cpu-1", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ot", r"blk\.40\.ffn_.*_exps=CPU"]),
        ("blk40-gpu-1", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
        ("blk40-gpu-2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
        ("blk40-cpu-2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "-ot", r"blk\.40\.ffn_.*_exps=CPU"]),
    ]
    for label, extra in arms:
        log_p = f"/tmp/probe_t2_{label}.log"
        proc, lf = start_server(f"q4-t2-{label}-{int(time.time())}", extra, ctx=16384, ubatch=4096, log_path=log_p)
        start_vram = gpu_sample()["vram"]
        sampler = GpuSampler(0.25)
        sampler.start()

        r_prose = chat_req([{"role": "user", "content": "Explain how PCIe Gen3 x8 DMA overlap works in a hybrid CPU/GPU MoE inference engine in 4 concise paragraphs."}], max_tokens=256)
        r_code1 = chat_req(
            [
                {"role": "system", "content": "You are a precise systems coding assistant."},
                {"role": "user", "content": "Review these files and list the exact CLI flags and defaults for qwen4, quoting key code lines:\n" + code_8k},
            ],
            max_tokens=256,
        )
        r_code2 = chat_req(
            [
                {"role": "system", "content": "You are a precise systems coding assistant."},
                {"role": "user", "content": "Review these files and list the exact CLI flags and defaults for qwen4, quoting key code lines:\n" + code_8k + "\n\nAdditional excerpt:\n" + tool_3k},
            ],
            max_tokens=256,
        )

        g = sampler.stop()
        c_end = cpu_pkg_c()
        stop_server(proc, lf)
        log_txt = open(log_p).read()
        blk40_lines = [ln.strip() for ln in log_txt.splitlines() if "blk.40.ffn_gate_exps" in ln or "CUDA0 model buffer size" in ln or "CUDA0 compute buffer size" in ln]
        results[label] = {
            "start_vram": start_vram,
            "server_vram": start_vram - base_vram,
            "gpu": g,
            "prose": r_prose,
            "code1": r_code1,
            "code2": r_code2,
            "blk40_lines": blk40_lines,
        }
        out.append(f"\n--- {label} (startup VRAM={start_vram:.0f} MiB, server=+{start_vram - base_vram:.0f} MiB, peak={g.get('peak_vram',0):.0f} MiB) ---")
        for bl in blk40_lines[:6]:
            out.append("  " + bl)
        out.append(
            f"  GPU: sm med={g.get('sm_med',0):.0f} ({g.get('sm_min',0):.0f}-{g.get('sm_max',0):.0f}) MHz, "
            f"W med={g.get('w_med',0)}, max_gpuC={g.get('max_gpu_c',0):.0f}, end_cpuC={c_end:.0f}"
        )
        for name, r in [("prose", r_prose), ("code_8k", r_code1), ("tool_3k", r_code2)]:
            acc = (r["draft_accepted"] / r["draft_n"] * 100.0) if r.get("draft_n") else 0.0
            out.append(
                f"  {name:8s}: prompt={r['prompt_n']} (cache={r['cache_n']}) in {r['prompt_ms']:.1f} ms "
                f"({r['prefill_tps']:.2f} tok/s) | gen={r['gen_n']} @ {r['decode_tps']:.2f} tok/s | "
                f"draft={r['draft_accepted']}/{r['draft_n']} ({acc:.1f}%)"
            )
        time.sleep(3.0)

    # ABBA summary
    out.append("\n--- ABBA medians (blk40-cpu vs blk40-gpu) ---")
    for name, key in [("prose", "prose"), ("code_8k", "code1"), ("tool_3k", "code2")]:
        cpu_dec = statistics.mean([results["blk40-cpu-1"][key]["decode_tps"], results["blk40-cpu-2"][key]["decode_tps"]])
        gpu_dec = statistics.mean([results["blk40-gpu-1"][key]["decode_tps"], results["blk40-gpu-2"][key]["decode_tps"]])
        cpu_pp = statistics.mean([results["blk40-cpu-1"][key]["prefill_tps"], results["blk40-cpu-2"][key]["prefill_tps"]])
        gpu_pp = statistics.mean([results["blk40-gpu-1"][key]["prefill_tps"], results["blk40-gpu-2"][key]["prefill_tps"]])
        cpu_ms = statistics.mean([results["blk40-cpu-1"][key]["prompt_ms"], results["blk40-cpu-2"][key]["prompt_ms"]])
        gpu_ms = statistics.mean([results["blk40-gpu-1"][key]["prompt_ms"], results["blk40-gpu-2"][key]["prompt_ms"]])
        out.append(
            f"  {name:8s}: decode CPU={cpu_dec:.2f} vs GPU={gpu_dec:.2f} ({(gpu_dec/cpu_dec-1)*100:+.1f}%) | "
            f"prefill CPU={cpu_pp:.1f} ({cpu_ms:.0f} ms) vs GPU={gpu_pp:.1f} ({gpu_ms:.0f} ms, {(gpu_ms/cpu_ms-1)*100:+.1f}%)"
        )
    same = all(results["blk40-cpu-1"][k]["content_head"] == results["blk40-gpu-1"][k]["content_head"] for k in ("prose", "code1", "code2"))
    out.append(f"Greedy output head parity (blk40-cpu-1 vs blk40-gpu-1): {'SAME' if same else 'DIFFERS'}")


def main():
    out = []
    run_test1(out)
    run_test3a(out)
    run_test2(out)
    raw_path = os.path.join(REPO, "bench/qwen4-speed/raw/pre-stage3-nonroot-20261213.txt")
    text = "\n".join(out) + "\n"
    with open(raw_path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
