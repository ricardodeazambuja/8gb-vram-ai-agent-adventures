#!/usr/bin/env python3
"""Qwen4 laptop speed harness (phase 0 of docs/qwen4-laptop-speed.md).

One invocation = one "run": start llama-server for one config in its own systemd scope, sample thermals,
VRAM and memory pressure every second, run the fixed workloads, stop the server, append one line to
ledger.jsonl and keep the raw replies and the 1 Hz samples under raw/<run_id>/.

  python3 harness.py --tag base --reps 1 --workloads prose,ctx16k,agentic32k
  python3 harness.py --tag mtp1 --env NCMOE=39 --env EXTRA_ARGS="--spec-type draft-mtp" ...

Workload text is never stored in this repo: prompts are fixed strings below, and long contexts are
llama.cpp source files read with `git show <LLAMA_SRC_COMMIT>:<path>`, so they are the same bytes every
time. Every request is greedy (top_k 1) with thinking off, sent to /completion as token ids built from
/apply-template + /tokenize, so the prompt is exactly the same across configs.
"""
import argparse, datetime, json, os, re, signal, statistics, subprocess, sys, threading, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LLAMA_SRC = os.path.abspath(os.path.join(REPO, "..", "llama.cpp-sync1204"))
LLAMA_DEFAULT = os.path.abspath(os.path.join(REPO, "..", "llama.cpp-qwen4-laptop"))
LLAMA_SRC_COMMIT = "7fd00690b"   # text source for long contexts (fixed, whatever the build under test is)
LEDGER = os.path.join(HERE, "ledger.jsonl")
RAW = os.path.join(HERE, "raw")

PROSE = [
    "Explain in detail how a bicycle's gears and derailleur work, for a curious teenager.",
    "Write a long, vivid short story about a lighthouse keeper who finds a message in a bottle.",
    "Describe the water cycle step by step, with examples from three different climates.",
]

# files for the agentic session, in order; read at LLAMA_SRC_COMMIT
AGENT_FILES = [
    "src/llama-batch.cpp", "src/llama-kv-cache.cpp", "src/llama-context.cpp", "src/llama-graph.cpp",
    "src/llama-sampler.cpp", "src/llama-vocab.cpp", "src/llama-model-loader.cpp", "src/llama-adapter.cpp",
]
TURN2_FILE = "src/llama-memory-recurrent.cpp"
CTX16K_FILES = ["src/llama-sampler.cpp", "src/llama-batch.cpp", "src/llama-kv-cache.cpp"]

AGENT_SYS = ("You are a coding agent working in the llama.cpp repository. You can call the tool read_file(path) "
             "to read a file. Answer with code when asked for code.")
AGENT_Q1 = ("Using what you read, write a new C++ function `llama_batch_stats` for src/llama-batch.cpp that walks a "
            "llama_batch and returns the number of tokens per sequence id, the number of tokens that request logits, "
            "and the min and max position per sequence. Write the full function with comments, then a short unit test.")
AGENT_Q2 = ("Now, using that file too, write a C++ helper that checks a recurrent memory's cells for sequences that "
            "were never used and frees them, with a full doc comment and a unit test.")


def http(path, body=None, port=8090, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def git_show(path):
    return subprocess.run(["git", "-C", LLAMA_SRC, "show", f"{LLAMA_SRC_COMMIT}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- sampling (1 Hz)
def hwmon_temps():
    out = {}
    for h in sorted(os.listdir("/sys/class/hwmon")):
        d = f"/sys/class/hwmon/{h}"
        try:
            name = open(f"{d}/name").read().strip()
        except OSError:
            continue
        if name not in ("coretemp", "acpitz", "pch_cannonlake", "nvme"):
            continue
        for f in sorted(os.listdir(d)):
            m = re.fullmatch(r"temp(\d+)_input", f)
            if m:
                try:
                    out[f"{name}{m.group(1)}"] = int(open(f"{d}/{f}").read()) / 1000
                except OSError:
                    pass
    return out


def cpu_mhz():
    v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return round(statistics.mean(v)), round(min(v))


def server_io():
    """Bytes the llama-server process read from storage so far, and its major page faults."""
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if open(f"/proc/{pid}/comm").read().strip() != "llama-server":
                continue
            io = dict(l.split(": ") for l in open(f"/proc/{pid}/io").read().splitlines())
            majflt = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[9])
            return {"srv_read_mib": int(io["read_bytes"]) // 2**20, "srv_majflt": majflt}
        except (OSError, ValueError, KeyError, IndexError):
            pass
    return {}


def throttle():
    """Cumulative thermal-throttle time (ms): package (cpu0) and the sum over cores."""
    b = "/sys/devices/system/cpu/cpu{}/thermal_throttle/{}"
    try:
        pkg = int(open(b.format(0, "package_throttle_total_time_ms")).read())
        core = sum(int(open(b.format(c, "core_throttle_total_time_ms")).read()) for c in range(os.cpu_count()))
        return {"thr_pkg_ms": pkg, "thr_core_ms": core}
    except OSError:
        return {}


def mem_pressure():
    line = open("/proc/pressure/memory").readline()
    return float(re.search(r"avg10=([\d.]+)", line).group(1))


class Sampler(threading.Thread):
    def __init__(self, path, on_pressure):
        super().__init__(daemon=True)
        self.path, self.on_pressure, self.stop_ev = path, on_pressure, threading.Event()
        self.rows, self.mark = [], ""
        self.smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits", "-lms", "1000"], stdout=subprocess.PIPE, text=True)
        self.gpu = None
        threading.Thread(target=self._read_smi, daemon=True).start()

    def _read_smi(self):
        for line in self.smi.stdout:
            try:
                self.gpu = [float(x) for x in line.split(",")]
            except ValueError:
                pass

    def run(self):
        t0 = time.time()
        with open(self.path, "w") as f:
            while not self.stop_ev.wait(1.0):
                mhz, mhz_min = cpu_mhz()
                p = mem_pressure()
                memavail = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) // 1024
                row = {"t": round(time.time() - t0, 1), "mark": self.mark, "cpu_mhz": mhz, "cpu_mhz_min": mhz_min,
                       "psi10": p, "memavail_mib": memavail, **hwmon_temps(), **throttle(), **server_io()}
                if self.gpu:
                    row.update(dict(zip(["vram_mib", "gpu_c", "gpu_sm_mhz", "gpu_mem_mhz", "gpu_w", "gpu_util"], self.gpu)))
                self.rows.append(row)
                f.write(json.dumps(row) + "\n"); f.flush()
                if p > 30:
                    self.on_pressure(p)

    def stop(self):
        self.stop_ev.set(); self.smi.terminate()


# ---------------------------------------------------------------- server
def free_ram_gib():
    return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 1024 / 1024


def download_running():
    return bool(sh("pgrep -af '[h]f download|[h]uggingface-cli download|[h]f_transfer' || true"))


def start_server(tag, env, port, log_path):
    unit = f"llama-qwen4-{tag}"
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)
    e = dict(os.environ, QMODEL="qwen4", PORT=str(port), **env)
    cmd = ["systemd-run", "--user", "--scope", "--collect", f"--unit={unit}", "bash",
           os.path.join(REPO, "scripts", "run-qwen.sh"), "--no-image"]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True)
    return unit, proc


def stop_server(unit, proc):
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            if http("/health", port=port, timeout=5).get("status") == "ok":
                return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server not ready in time")


# ---------------------------------------------------------------- workloads
def prompt_tokens(messages, port, tools=None):
    body = {"messages": messages, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
    if tools:
        body["tools"] = tools
    text = http("/apply-template", body, port)["prompt"]
    return http("/tokenize", {"content": text, "add_special": False, "parse_special": True}, port)["tokens"]


def complete(tokens, n, port):
    t0 = time.time()
    r = http("/completion", {"prompt": tokens, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": True,
                             "samplers": ["top_k"], "stream": False}, port)
    tm = r.get("timings", {})
    return {"wall_s": round(time.time() - t0, 2), "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "prefill_tps": tm.get("prompt_per_second"), "gen_n": tm.get("predicted_n"),
            "decode_tps": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"),
            "draft_accepted": tm.get("draft_n_accepted"), "text": r.get("content", "")}


def trim_to(tokens_of, texts, target, port):
    """Join texts (each a tool result) until the rendered prompt reaches ~target tokens."""
    out = []
    for t in texts:
        out.append(t)
        if len(tokens_of(out)) >= target:
            break
    # cut the last text by characters to land within 1% of target
    lo, hi, last = 0, len(out[-1]), out[-1]
    while hi - lo > 200:
        mid = (lo + hi) // 2
        out[-1] = last[:mid]
        if len(tokens_of(out)) > target:
            hi = mid
        else:
            lo = mid
    out[-1] = last[:lo]
    return out


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def agent_messages(paths, texts, question):
    msgs = [{"role": "system", "content": AGENT_SYS},
            {"role": "user", "content": "Read the batch, KV cache, context and related files first; then I will ask for code."}]
    for i, (p, t) in enumerate(zip(paths, texts)):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                     "function": {"name": "read_file", "arguments": json.dumps({"path": p})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": t})
    msgs.append({"role": "user", "content": question})
    return msgs


def w_prose(port):
    res = []
    for p in PROSE:
        toks = prompt_tokens([{"role": "user", "content": p}], port)
        res.append(complete(toks, 256, port))
    return {"prose": res}


def w_ctx16k(port):
    texts = [git_show(p) for p in CTX16K_FILES]
    q = "Summarize what each of these files does, function by function."
    tok = lambda ts: prompt_tokens([{"role": "user", "content": "\n\n".join(ts) + "\n\n" + q}], port)
    ts = trim_to(tok, texts, 16000, port)
    r = complete(tok(ts), 256, port)
    return {"ctx16k": r}


def w_agentic(port, target):
    texts = [git_show(p) for p in AGENT_FILES]
    tok = lambda ts: prompt_tokens(agent_messages(AGENT_FILES[:len(ts)], ts, AGENT_Q1), port, TOOLS)
    ts = trim_to(tok, texts, target, port)
    t1 = complete(tok(ts), 512, port)
    # turn 2: the reply, one more tool call with ~3.5K tokens, a new question
    msgs = agent_messages(AGENT_FILES[:len(ts)], ts, AGENT_Q1)
    msgs.append({"role": "assistant", "content": t1["text"]})
    t2text = git_show(TURN2_FILE)
    msgs2 = lambda txt: msgs + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function",
         "function": {"name": "read_file", "arguments": json.dumps({"path": TURN2_FILE})}}]},
        {"role": "tool", "tool_call_id": "t2", "content": txt}, {"role": "user", "content": AGENT_Q2}]
    base_n = len(prompt_tokens(msgs, port, TOOLS))
    lo, hi = 0, len(t2text)
    while hi - lo > 200:
        mid = (lo + hi) // 2
        if len(prompt_tokens(msgs2(t2text[:mid]), port, TOOLS)) - base_n > 3500:
            hi = mid
        else:
            lo = mid
    t2 = complete(prompt_tokens(msgs2(t2text[:lo]), port, TOOLS), 512, port)
    k = f"agentic{target // 1000}k"
    return {k + "_t1": t1, k + "_t2": t2}


def w_sustain(port, seconds=600):
    """Phase 1.7: back-to-back 512-token prose replies for `seconds`, no cool-down: speed against heat."""
    res, t0, i = [], time.time(), 0
    while time.time() - t0 < seconds:
        toks = prompt_tokens([{"role": "user", "content": PROSE[i % len(PROSE)] + f" (Version {i}.)"}], port)
        r = complete(toks, 512, port); r["t_s"] = round(time.time() - t0, 1); res.append(r); i += 1
    return {"sustain": res}


WORKLOADS = {"prose": w_prose, "ctx16k": w_ctx16k, "sustain": w_sustain,
             "agentic32k": lambda p: w_agentic(p, 32000), "agentic48k": lambda p: w_agentic(p, 48000)}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="config name (letters, digits, -)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for run-qwen.sh")
    ap.add_argument("--workloads", default="prose,ctx16k,agentic32k")
    ap.add_argument("--reps", type=int, default=1, help="repeats of the workload list inside one server start")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--cool", type=float, default=60.0, help="wait until CPU package <= this (C) before each workload")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.env)

    if download_running():
        sys.exit("a download is running: not loading Qwen4 (oomd rule)")
    if free_ram_gib() < 21:
        sys.exit(f"only {free_ram_gib():.1f} GiB available, need ~21")

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + a.tag
    rdir = os.path.join(RAW, run_id); os.makedirs(rdir)
    desk_vram = float(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"))
    killed = {}
    unit, proc = None, None

    def on_pressure(p):
        if not killed:
            killed["psi10"] = p
            print(f"!! memory pressure {p}: stopping server", flush=True)
            subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)

    sampler = Sampler(os.path.join(rdir, "samples.jsonl"), on_pressure)
    sampler.start()
    results, err, load_s = {}, None, None
    try:
        sampler.mark = "load"
        unit, proc = start_server(a.tag, env, a.port, os.path.join(rdir, "server.log"))
        load_s = wait_ready(a.port, proc)
        for rep in range(a.reps):
            for w in a.workloads.split(","):
                sampler.mark = "cool"
                t0 = time.time()
                while hwmon_temps().get("coretemp1", 0) > a.cool and time.time() - t0 < 600:
                    time.sleep(2)
                sampler.mark = f"{w}#{rep}"
                for k, v in WORKLOADS[w](a.port).items():
                    results.setdefault(k, []).append(v)
                    print(k, rep, {x: v[x] for x in ("prompt_n", "prefill_tps", "gen_n", "decode_tps")} if isinstance(v, dict)
                          else [(r["gen_n"], r["decode_tps"]) for r in v], flush=True)
    except Exception as e:
        err = repr(e)
        print("!! error:", err, flush=True)
    finally:
        sampler.mark = "stop"
        if unit:
            stop_server(unit, proc)
        sampler.stop()

    json.dump(results, open(os.path.join(rdir, "results.json"), "w"), indent=1)
    rows = sampler.rows
    peak = lambda k: max((r[k] for r in rows if k in r), default=None)
    log = open(os.path.join(rdir, "server.log")).read() if os.path.exists(os.path.join(rdir, "server.log")) else ""
    llama_dir = os.path.abspath(env.get("QWEN4_LLAMA") or LLAMA_DEFAULT)
    line = {
        "run_id": run_id, "tag": a.tag, "env": env, "workloads": a.workloads, "reps": a.reps, "note": a.note,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "repo_commit": sh(f"git -C {REPO} rev-parse --short HEAD"),
        "llama_commit": sh(f"git -C {llama_dir} rev-parse --short HEAD"),
        "llama_dirty": bool(sh(f"git -C {llama_dir} status --porcelain --untracked-files=no")),
        "server_cmd": next((l for l in log.splitlines() if "listening" in l), ""),
        "desktop_vram_mib": desk_vram, "peak_vram_mib": peak("vram_mib"),
        "peak_cpu_c": peak("coretemp1"), "peak_gpu_c": peak("gpu_c"), "peak_psi10": peak("psi10"),
        "min_cpu_mhz": min((r["cpu_mhz"] for r in rows), default=None),
        "on_ac": sh("cat /sys/class/power_supply/AC/online") == "1",
        "load_s": round(load_s, 1) if load_s else None,
        "error": err, "pressure_kill": killed or None,
        "metrics": {k: [{x: r[x] for x in r if x != "text"} if isinstance(r, dict) else
                        [{x: y[x] for x in y if x != "text"} for y in r] for r in v] for k, v in results.items()},
    }
    with open(LEDGER, "a") as f:
        f.write(json.dumps(line) + "\n")
    print("ledger:", run_id, "error" if err else "ok")


if __name__ == "__main__":
    main()
