#!/usr/bin/env python3
"""Track C2 & C1 probe: measured Qwen4 KV-Vault startup pinning + Warm-State (DeltaNet S-only) retention.

Measures on stock Qwen4-35B-A3B UD-IQ4_XS (pinned llama.cpp-qwen4-laptop build, zero C++ changes):
  C2 (KV-Vault Startup Pinning):
    - Cold prefill speed & time for a ~20K-token real-doc vault with 3 planted needles (start/mid/end)
    - Slot save time & exact .bin size (with default ctx-checkpoints vs -ctxcp 0)
    - Cold restart + /slots/0?action=restore latency, VRAM, RSS, exact cache_n prefix reuse, TTFT, recall
    - Multi-question rollback test (does Turn 2 reuse the pinned vault checkpoint without recomputing 20K?)
  C1 (Zero-C++ Warm-State / Evicted-KV DeltaNet Experiment):
    - Byte-exact parsing of Qwen4 hybrid-idx slot .bin (mem_attn + mem_recr [R, P, S, rs_replay] + mem_idx)
    - Splices warmed 60.0 MiB DeltaNet S matrices (and full R+P+S) from 250-tok and 20K-tok vaults into
      a 4-token empty slot (mem_attn=4 cells, mem_idx=4 cells)
    - Compares 5 controlled conditions on 3 exact-needle QAs, 1 global-topic QA, and 3 continuation logprob probes:
        (A) Cold Empty (4 tok)
        (B) Warm-S-only from 250-tok mini-vault (4 tok, minimal decay)
        (C) Warm-S-only from 20K vault (4 tok)
        (D) Warm-R+P+S from 20K vault (4 tok)
        (E) Full KV-Vault (~20K tok)
"""
import datetime
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LLAMA_BIN = os.path.abspath(os.path.join(REPO, "..", "llama.cpp-qwen4-laptop", "build", "bin", "llama-server"))
MODEL = os.path.join(REPO, "models", "qwen4-35b-a3b", "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SLOT_DIR = "/tmp/qwen4-slots"
PORT = 8095
RAW_OUT = os.path.join(HERE, "raw", "trackC-kv-vault-20261217.txt")
JSON_OUT = os.path.join(HERE, "raw", "trackC-kv-vault-20261217.json")

# 3 unambiguous synthetic needles (cannot come from pretraining)
NEEDLE_START = (
    "\n\n[ARCHIVAL RECORD ALPHA-VAULT]\n"
    "Project Codeword ALPHA-VAULT: The primary calibration resonance frequency is 742.85 Hz, "
    "maintained by Lead Engineer Mirella Vance in Sector 9B.\n"
    "[END ARCHIVAL RECORD ALPHA-VAULT]\n\n"
)
NEEDLE_MID = (
    "\n\n[ARCHIVAL RECORD BETA-VAULT]\n"
    "Project Codeword BETA-VAULT: The emergency coolant alloy is Titanium-Scandium-47 "
    "with a phase threshold of 318.4 Kelvin, authorized under directive KESTREL-19.\n"
    "[END ARCHIVAL RECORD BETA-VAULT]\n\n"
)
NEEDLE_END = (
    "\n\n[ARCHIVAL RECORD GAMMA-VAULT]\n"
    "Project Codeword GAMMA-VAULT: The archival vault checksum key is ORBITAL-9941-ZETA "
    "and the backup telemetry port is 44812.\n"
    "[END ARCHIVAL RECORD GAMMA-VAULT]\n\n"
)

QUESTIONS = [
    ("needle_start", "In the reference material provided in the system prompt, what is the primary calibration resonance frequency and who maintains it for Project Codeword ALPHA-VAULT? Answer concisely in one sentence.", ["742.85", "Mirella Vance", "9B"]),
    ("needle_mid", "In the reference material provided in the system prompt, what is the emergency coolant alloy, phase threshold, and authorizing directive for Project Codeword BETA-VAULT? Answer concisely in one sentence.", ["Titanium-Scandium-47", "318.4", "KESTREL-19"]),
    ("needle_end", "In the reference material provided in the system prompt, what is the archival vault checksum key and backup telemetry port for Project Codeword GAMMA-VAULT? Answer concisely in one sentence.", ["ORBITAL-9941-ZETA", "44812"]),
    ("global_gist", "Briefly summarize in 2-3 sentences what hardware setup, model architecture, and main optimization topics are covered by the reference documents in the system prompt.", ["Qwen4", "VRAM", "KV"]),
]

# Continuation probes to measure raw logit shift even when greedy decoding does not emit the needle
LOGIT_PROBES = [
    ("probe_alpha_freq", "Project Codeword ALPHA-VAULT: The primary calibration resonance frequency is", " 742"),
    ("probe_beta_alloy", "Project Codeword BETA-VAULT: The emergency coolant alloy is", " Titanium"),
    ("probe_gamma_key", "Project Codeword GAMMA-VAULT: The archival vault checksum key is", " ORBITAL"),
]


def check_system_ready():
    mem_avail_kb = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_kb = int(line.split()[1])
                break
    mem_gib = mem_avail_kb / (1024 * 1024)
    if mem_gib < 22.0:
        raise RuntimeError(f"MemAvailable too low: {mem_gib:.1f} GiB (< 22 GiB)")
    res = subprocess.run(["pgrep", "-af", "llama-server"], capture_output=True, text=True)
    if res.stdout.strip():
        raise RuntimeError(f"Another llama-server is running:\n{res.stdout}")
    return mem_gib


def gpu_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "vram_used_mib": int(parts[0]),
        "vram_free_mib": int(parts[1]),
        "gpu_temp_c": int(parts[2]),
        "gpu_sm_mhz": int(parts[3]),
    }


def server_rss_mib():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if open(f"/proc/{pid}/comm").read().strip() != "llama-server":
                continue
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return round(int(line.split()[1]) / 1024.0, 1)
        except OSError:
            pass
    return None


def http_json(path, body=None, timeout=1200):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Server:
    def __init__(self, ctx_checkpoints=8, checkpoint_min_step=8192, cache_ram=8192, mtp=True):
        self.ctx_checkpoints = ctx_checkpoints
        self.checkpoint_min_step = checkpoint_min_step
        self.cache_ram = cache_ram
        self.mtp = mtp
        self.proc = None
        self.log_path = os.path.join(SLOT_DIR, "server.log")

    def __enter__(self):
        os.makedirs(SLOT_DIR, exist_ok=True)
        env = os.environ.copy()
        env["GGML_OP_OFFLOAD_MIN_BATCH"] = "192"
        cmd = [
            "mamba", "run", "--no-capture-output", "-n", "llamacpp-cuda",
            LLAMA_BIN,
            "-m", MODEL,
            "-ngl", "99",
            "--n-cpu-moe", "40",
            "-c", "65536",
            "-b", "4096",
            "-ub", "4096",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-fa", "on",
            "-np", "1",
            "-t", "6",
            "-tb", "6",
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--slot-save-path", SLOT_DIR,
            "--ctx-checkpoints", str(self.ctx_checkpoints),
            "--checkpoint-min-step", str(self.checkpoint_min_step),
            "--cache-ram", str(self.cache_ram),
        ]
        if self.mtp:
            cmd += [
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", "1",
                "--spec-draft-n-ubatch", "256",
                "-ctkd", "q8_0",
                "-ctvd", "q8_0",
            ]
        self.logf = open(self.log_path, "wb")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.logf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 240:
            if self.proc.poll() is not None:
                self.logf.close()
                tail = open(self.log_path, errors="replace").read()[-2000:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}):\n{tail}")
            try:
                h = http_json("/health", timeout=5)
                if h.get("status") == "ok":
                    self.boot_s = round(time.monotonic() - t0, 2)
                    return self
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("llama-server timed out waiting for /health")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        try:
            self.logf.close()
        except Exception:
            pass
        time.sleep(1.0)


def tokenize(text, add_special=False, parse_special=True):
    r = http_json("/tokenize", {"content": text, "add_special": add_special, "parse_special": parse_special})
    return r["tokens"]


def complete_tokens(tokens, n_predict=120, n_probs=0):
    body = {
        "prompt": tokens,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    if n_probs > 0:
        body["n_probs"] = n_probs
    return http_json("/completion", body, timeout=1800)


def slot_action(action, filename):
    return http_json(f"/slots/0?action={action}", {"filename": filename}, timeout=600)


def build_vault_texts():
    doc1 = open(os.path.join(REPO, "docs", "prompt-imprinting-vs-caching.md"), encoding="utf-8").read()
    doc2 = open(os.path.join(REPO, "docs", "qwen4-laptop-speed.md"), encoding="utf-8").read()
    # Target ~78,000 chars (~20,000 tokens)
    combined = doc1 + "\n\n---\n\n" + doc2
    if len(combined) > 78000:
        combined = combined[:78000]
    mid_idx = len(combined) // 2
    # Snap mid_idx to a paragraph break
    nl = combined.find("\n\n", mid_idx)
    if nl != -1 and nl < mid_idx + 1000:
        mid_idx = nl
    intro = (
        "You are an expert technical assistant. Below is a reference knowledge vault containing "
        "technical documentation and archival records. Answer user questions accurately using this vault.\n\n"
    )
    vault_body = intro + NEEDLE_START + combined[:mid_idx] + NEEDLE_MID + combined[mid_idx:] + NEEDLE_END
    short_body = intro + NEEDLE_START + NEEDLE_MID + NEEDLE_END
    return vault_body, short_body


# ---------------- Binary parser & splicer for Qwen4 hybrid-idx slot files ----------------
def parse_kv_cache(buf, off, has_cell_ext=True):
    start = off
    (n_stream,) = struct.unpack_from("<I", buf, off)
    off += 4
    total_cells = 0
    for _ in range(n_stream):
        (cell_count,) = struct.unpack_from("<I", buf, off)
        off += 4
        total_cells += cell_count
        if cell_count == 0:
            continue
        # meta: pos(4) + n_seq_id(4) + [ext(12) if has_cell_ext] + seq_id(4 * n_seq_id)
        for _c in range(cell_count):
            pos, n_seq_id = struct.unpack_from("<iI", buf, off)
            off += 8
            if has_cell_ext:
                off += 12
            off += 4 * n_seq_id
        # data: v_trans, n_layer, n_rot_k, n_rot_v
        v_trans, n_layer, n_rot_k, n_rot_v = struct.unpack_from("<IIII", buf, off)
        off += 16
        # K tensors
        for _l in range(n_layer):
            k_type, k_size_row = struct.unpack_from("<iQ", buf, off)
            off += 12
            off += cell_count * k_size_row
        # V tensors (note: mem_attn has V on all 10 layers; mem_idx has no V)
        if v_trans == 0:
            for _l in range(n_layer):
                v_type, v_size_row = struct.unpack_from("<iQ", buf, off)
                off += 12
                off += cell_count * v_size_row
        else:
            raise NotImplementedError("v_trans != 0 not expected with -fa on")
    return {"start": start, "end": off, "n_stream": n_stream, "cell_count": total_cells, "bytes": off - start}


def parse_mem_recr(buf, off, expected_next_cells):
    """Parse llama_memory_recurrent::state_write with exact verification of every R, P, S, and rs_replay tensor."""
    start = off
    (cell_count,) = struct.unpack_from("<I", buf, off)
    off += 4
    assert cell_count == 1, f"Expected mem_recr cell_count==1, got {cell_count}"

    # meta: pos(i32), n_seq_id(u32 == 0), and optional rs_pend(u32) if rs_replay
    pos, n_seq_id = struct.unpack_from("<iI", buf, off)
    off += 8
    assert n_seq_id == 0, f"Expected mem_recr n_seq_id==0 for single seq, got {n_seq_id}"

    # Detect rs_replay: peek next 8 bytes vs next+4 bytes for (s_trans=0, n_layer=40)
    cand0 = struct.unpack_from("<II", buf, off)
    cand1 = struct.unpack_from("<II", buf, off + 4)
    if cand0 == (0, 40):
        rs_replay = False
        rs_pend = None
    elif cand1 == (0, 40):
        rs_replay = True
        (rs_pend,) = struct.unpack_from("<I", buf, off)
        off += 4
    else:
        raise ValueError(f"Could not locate (s_trans=0, n_layer=40) after mem_recr meta: cand0={cand0}, cand1={cand1}")

    data_start = off
    s_trans, n_layer = struct.unpack_from("<II", buf, off)
    off += 8
    assert s_trans == 0 and n_layer == 40, f"Unexpected s_trans={s_trans}, n_layer={n_layer}"

    # Qwen4: 30 recurrent layers (il % 4 != 3), PLE conv on il == 2
    recr_layers = [il for il in range(n_layer) if il % 4 != 3]
    assert len(recr_layers) == 30

    r_spans = []
    p_spans = []
    r_start = off
    for idx_r, il in enumerate(recr_layers):
        r_type, r_size_row = struct.unpack_from("<iQ", buf, off)
        assert r_type == 0, f"Layer {il}: expected R type F32 (0), got {r_type}"
        off += 12
        r_spans.append((il, off, cell_count * r_size_row))
        off += cell_count * r_size_row
        # Check optional PLE conv tensor p_l[il] (e.g., Layer 1 in Qwen4):
        # Written right after R without a type prefix: uint64 p_size_row + raw bytes.
        (p_size_row,) = struct.unpack_from("<Q", buf, off)
        if 0 < p_size_row < 16 * 1024 * 1024 and off + 8 + cell_count * p_size_row + 12 <= len(buf):
            next_after_p = struct.unpack_from("<iQ", buf, off + 8 + cell_count * p_size_row)
            expected_next_row = r_size_row if idx_r + 1 < len(recr_layers) else 32 * 128 * 128 * 4
            if next_after_p == (0, expected_next_row):
                off += 8
                p_spans.append((il, off, cell_count * p_size_row))
                off += cell_count * p_size_row
    r_end = off

    s_start = off
    s_spans = []
    for il in recr_layers:
        s_type, s_size_row = struct.unpack_from("<iQ", buf, off)
        assert s_type == 0, f"Layer {il}: expected S type F32 (0), got {s_type} at off={off}"
        assert s_size_row == 32 * 128 * 128 * 4, f"Layer {il}: unexpected s_size_row={s_size_row}"
        off += 12
        s_spans.append((il, off, cell_count * s_size_row))
        off += cell_count * s_size_row
    s_end = off

    replay_start = off
    replay_spans = []
    if rs_replay:
        for il in recr_layers:
            for k in range(3):  # spk, spv, spgb
                (sz_row,) = struct.unpack_from("<Q", buf, off)
                off += 8
                replay_spans.append((il, k, off, cell_count * sz_row))
                off += cell_count * sz_row
    replay_end = off

    # Verify the VERY NEXT 8 bytes are mem_idx header: (n_stream=1, cell_count=expected_next_cells)
    next_hdr = struct.unpack_from("<II", buf, off)
    assert next_hdr == (1, expected_next_cells), (
        f"mem_idx header mismatch after mem_recr! got {next_hdr}, expected (1, {expected_next_cells}) at off={off}"
    )

    return {
        "start": start,
        "data_start": data_start,
        "end": off,
        "bytes": off - start,
        "data_bytes": off - data_start,
        "pos": pos,
        "rs_replay": rs_replay,
        "rs_pend": rs_pend,
        "r_bytes": r_end - r_start,
        "p_count": len(p_spans),
        "p_bytes": sum(sz for _, _, sz in p_spans),
        "s_start": s_start,
        "s_end": s_end,
        "s_bytes": s_end - s_start,
        "s_spans": s_spans,
        "replay_bytes": replay_end - replay_start,
    }


def parse_slot_file(path):
    data = open(path, "rb").read()
    magic, version, n_tokens = struct.unpack_from("<III", data, 0)
    off = 12 + 4 * n_tokens
    mem_attn = parse_kv_cache(data, off, has_cell_ext=True)
    mem_recr = parse_mem_recr(data, mem_attn["end"], expected_next_cells=mem_attn["cell_count"])
    mem_idx_bytes = len(data) - mem_recr["end"]
    return {
        "path": path,
        "size_bytes": len(data),
        "magic": hex(magic),
        "version": version,
        "n_tokens": n_tokens,
        "mem_attn": mem_attn,
        "mem_recr": mem_recr,
        "tail_bytes": mem_idx_bytes,
    }, data


def splice_warm_state(empty_info, empty_bytes, src_info, src_bytes, mode, out_path):
    """Create a 4-token slot file carrying warmed DeltaNet state from src_bytes.
    mode == 'S_only': copy ONLY the 30 DeltaNet S matrices (60.0 MiB); keep R, P, rs_replay from empty.
    mode == 'RPS_all': copy the ENTIRE mem_recr data section (R + P + S + rs_replay) from src.
    """
    er = empty_info["mem_recr"]
    sr = src_info["mem_recr"]
    assert er["data_bytes"] == sr["data_bytes"], f"mem_recr data size mismatch: {er['data_bytes']} vs {sr['data_bytes']}"
    assert er["s_bytes"] == sr["s_bytes"], f"S section size mismatch: {er['s_bytes']} vs {sr['s_bytes']}"

    out = bytearray(empty_bytes)
    if mode == "S_only":
        out[er["s_start"]:er["s_end"]] = src_bytes[sr["s_start"]:sr["s_end"]]
        # Sanity check: compute L2 norm difference of layer 0 S to confirm non-trivial splice
        n_floats = 1024
        a = struct.unpack_from(f"<{n_floats}f", empty_bytes, er["s_spans"][0][1])
        b = struct.unpack_from(f"<{n_floats}f", src_bytes, sr["s_spans"][0][1])
        diff_l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    elif mode == "RPS_all":
        out[er["data_start"]:er["end"]] = src_bytes[sr["data_start"]:sr["end"]]
        n_floats = 1024
        a = struct.unpack_from(f"<{n_floats}f", empty_bytes, er["s_spans"][0][1])
        b = struct.unpack_from(f"<{n_floats}f", src_bytes, sr["s_spans"][0][1])
        diff_l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    else:
        raise ValueError(mode)

    with open(out_path, "wb") as f:
        f.write(out)
    assert len(out) == len(empty_bytes)
    return diff_l2


def eval_condition(label, slot_filename, prefix_text, results_store):
    """Restore slot_filename before each question/probe so every query sees the exact clean restored state."""
    cond = {"label": label, "slot_file": slot_filename, "questions": [], "logit_probes": []}
    for qid, qtext, expected_substrings in QUESTIONS:
        t_res = slot_action("restore", slot_filename)
        full_prompt = (
            f"{prefix_text}<|im_start|>user\n{qtext}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        toks = tokenize(full_prompt, add_special=False, parse_special=True)
        r = complete_tokens(toks, n_predict=100)
        tim = r.get("timings", {})
        ans = r.get("content", "").strip()
        hits = [s for s in expected_substrings if s.lower() in ans.lower()]
        cond["questions"].append({
            "id": qid,
            "restore_ms": round(t_res.get("timings", {}).get("restore_ms", 0), 1),
            "total_prompt_toks": len(toks),
            "cache_n": tim.get("cache_n", 0),
            "prompt_n": tim.get("prompt_n", 0),
            "prompt_ms": round(tim.get("prompt_ms", 0), 1),
            "predicted_n": tim.get("predicted_n", 0),
            "predicted_tok_s": round(tim.get("predicted_per_second", 0), 2),
            "hits": hits,
            "expected_count": len(expected_substrings),
            "answer": ans,
        })
        print(
            f"  [{label}] {qid:12s} | cache={tim.get('cache_n',0):5d} pp={tim.get('prompt_n',0):3d} "
            f"({tim.get('prompt_ms',0):6.1f} ms) tg={tim.get('predicted_per_second',0):5.2f} | "
            f"hits={len(hits)}/{len(expected_substrings)} | {ans[:110]!r}",
            flush=True,
        )

    # Continuation logit probes
    for pid, stem, target_prefix in LOGIT_PROBES:
        slot_action("restore", slot_filename)
        full_prompt = (
            f"{prefix_text}<|im_start|>user\nContinue this exact record from memory without extra words:\n"
            f"{stem}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{stem}"
        )
        toks = tokenize(full_prompt, add_special=False, parse_special=True)
        r = complete_tokens(toks, n_predict=12, n_probs=10)
        ans = r.get("content", "")
        probs0 = []
        if r.get("completion_probabilities"):
            item0 = r["completion_probabilities"][0]
            if "top_logprobs" in item0:
                probs0 = [
                    (x.get("token", ""), round(math.exp(x.get("logprob", -99.0)), 4), round(x.get("logprob", -99.0), 3))
                    for x in item0["top_logprobs"][:5]
                ]
            elif "top_probs" in item0:
                probs0 = [(x.get("token", ""), round(x.get("prob", 0.0), 4), None) for x in item0["top_probs"][:5]]
        cond["logit_probes"].append({
            "id": pid,
            "target_prefix": target_prefix,
            "continuation": ans,
            "top5_first_tok": probs0,
            "exact_match": target_prefix.strip().lower() in ans.lower(),
        })
        print(f"  [{label}] {pid:16s} | cont={ans[:45]!r} | top3={probs0[:3]}", flush=True)

    results_store[label] = cond


def main():
    mem_gib = check_system_ready()
    print(f"=== Track C2 & C1 Probe ({datetime.datetime.now().isoformat(timespec='seconds')}) ===", flush=True)
    print(f"MemAvailable: {mem_gib:.1f} GiB | GPU idle: {gpu_vram_mib()}", flush=True)

    if os.path.exists(SLOT_DIR):
        shutil.rmtree(SLOT_DIR)
    os.makedirs(SLOT_DIR, exist_ok=True)

    vault_body, short_body = build_vault_texts()
    vault_prefix = f"<|im_start|>system\n{vault_body}<|im_end|>\n"
    short_prefix = f"<|im_start|>system\n{short_body}<|im_end|>\n"
    empty_prefix = "<|im_start|>system\n"

    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "mem_avail_gib": round(mem_gib, 2),
        "c2": {},
        "c1": {},
        "conditions": {},
    }

    try:
        # ---- PHASE 1: C2 with default checkpoints (-ctxcp 8 -cms 8192) ----
        print("\n--- PHASE 1: C2 Cold Prefill + Save (with default ctx-checkpoints=8, cms=8192) ---", flush=True)
        with Server(ctx_checkpoints=8, checkpoint_min_step=8192, cache_ram=8192, mtp=True) as srv:
            vault_toks = tokenize(vault_prefix, add_special=False, parse_special=True)
            print(f"Vault tokenized: {len(vault_toks)} tokens ({len(vault_prefix)} chars)", flush=True)
            t0 = time.monotonic()
            r_pre = complete_tokens(vault_toks, n_predict=0)
            pre_wall_s = round(time.monotonic() - t0, 2)
            tim = r_pre.get("timings", {})
            vram_after_pre = gpu_vram_mib()
            rss_after_pre = server_rss_mib()
            r_save_ckpt = slot_action("save", "vault_full_ckpt.bin")
            save_ckpt_ms = round(r_save_ckpt.get("timings", {}).get("save_ms", 0), 1)
            ckpt_size = os.path.getsize(os.path.join(SLOT_DIR, "vault_full_ckpt.bin"))
            print(
                f"Cold prefill: {len(vault_toks)} tok in {tim.get('prompt_ms',0)/1000:.2f}s "
                f"({tim.get('prompt_per_second',0):.1f} tok/s), wall={pre_wall_s}s, "
                f"VRAM={vram_after_pre['vram_used_mib']} MiB, RSS={rss_after_pre} MiB",
                flush=True,
            )
            print(
                f"Save (ctxcp=8): {save_ckpt_ms:.1f} ms, "
                f"file={ckpt_size / (1024*1024):.2f} MiB (reported n_written={r_save_ckpt.get('n_written')})",
                flush=True,
            )
            summary["c2"]["vault_tokens"] = len(vault_toks)
            summary["c2"]["vault_chars"] = len(vault_prefix)
            summary["c2"]["server_boot_s"] = srv.boot_s
            summary["c2"]["cold_prefill_ms"] = round(tim.get("prompt_ms", 0), 1)
            summary["c2"]["cold_prefill_tok_s"] = round(tim.get("prompt_per_second", 0), 2)
            summary["c2"]["cold_prefill_wall_s"] = pre_wall_s
            summary["c2"]["vram_after_prefill"] = vram_after_pre
            summary["c2"]["rss_after_prefill_mib"] = rss_after_pre
            summary["c2"]["save_ckpt_ms"] = save_ckpt_ms
            summary["c2"]["save_ckpt_mib"] = round(ckpt_size / (1024 * 1024), 2)

            # Multi-turn rollback check right after cold prefill (Turn 1 = Q1, Turn 2 = independent Q2 sharing 20K prefix!)
            print("\n--- C2 Multi-Question Rollback Check (Turn 1 -> Turn 2 sharing 20K prefix, NO manual restore) ---", flush=True)
            rollback_results = []
            for qid, qtext, _ in QUESTIONS[:2]:
                fp = f"{vault_prefix}<|im_start|>user\n{qtext}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                toks = tokenize(fp, add_special=False, parse_special=True)
                rq = complete_tokens(toks, n_predict=64)
                qt = rq.get("timings", {})
                rollback_results.append({
                    "id": qid,
                    "cache_n": qt.get("cache_n", 0),
                    "prompt_n": qt.get("prompt_n", 0),
                    "prompt_ms": round(qt.get("prompt_ms", 0), 1),
                    "answer": rq.get("content", "").strip()[:120],
                })
                print(
                    f"  Rollback {qid}: cache_n={qt.get('cache_n',0)} prompt_n={qt.get('prompt_n',0)} "
                    f"prompt_ms={qt.get('prompt_ms',0):.1f} ms | {rq.get('content','').strip()[:90]!r}",
                    flush=True,
                )
            summary["c2"]["multi_question_rollback"] = rollback_results

        # ---- PHASE 2: Cold restart -> restore vault_full_ckpt.bin (measures true startup restore!) ----
        print("\n--- PHASE 2: C2 Cold Restart + /slots/0?action=restore ---", flush=True)
        with Server(ctx_checkpoints=8, checkpoint_min_step=8192, cache_ram=8192, mtp=True) as srv:
            vram_before = gpu_vram_mib()
            t0 = time.monotonic()
            r_rest = slot_action("restore", "vault_full_ckpt.bin")
            rest_wall_ms = round((time.monotonic() - t0) * 1000, 1)
            rest_srv_ms = round(r_rest.get("timings", {}).get("restore_ms", 0), 1)
            vram_after = gpu_vram_mib()
            rss_after = server_rss_mib()
            print(
                f"Cold restore (ctxcp=8): server restore_ms={rest_srv_ms:.1f} ms (wall={rest_wall_ms} ms), "
                f"n_restored={r_rest.get('n_restored')}, VRAM {vram_before['vram_used_mib']}->{vram_after['vram_used_mib']} MiB, "
                f"RSS={rss_after} MiB",
                flush=True,
            )
            summary["c2"]["cold_restore_ms"] = rest_srv_ms
            summary["c2"]["cold_restore_wall_ms"] = rest_wall_ms
            summary["c2"]["vram_after_restore"] = vram_after
            summary["c2"]["rss_after_restore_mib"] = rss_after

            # Run full KV-Vault evaluation (Condition E)
            eval_condition("E_full_kv_20k", "vault_full_ckpt.bin", vault_prefix, summary["conditions"])

        # ---- PHASE 3: Clean -ctxcp 0 saves for exact file-size breakdown + Track C1 splicing ----
        print("\n--- PHASE 3: Clean -ctxcp 0 Saves (vault_full, vault_short, vault_empty) + C1 Splicing ---", flush=True)
        with Server(ctx_checkpoints=0, checkpoint_min_step=8192, cache_ram=0, mtp=True) as srv:
            # 1. vault_empty.bin (4 tokens)
            empty_toks = tokenize(empty_prefix, add_special=False, parse_special=True)
            complete_tokens(empty_toks, n_predict=0)
            r_se = slot_action("save", "vault_empty.bin")
            print(f"Saved vault_empty.bin: {len(empty_toks)} tok, {os.path.getsize(os.path.join(SLOT_DIR,'vault_empty.bin'))/1048576:.2f} MiB, {r_se.get('timings',{}).get('save_ms',0):.1f} ms", flush=True)

            # 2. vault_short.bin (~250 tokens)
            short_toks = tokenize(short_prefix, add_special=False, parse_special=True)
            complete_tokens(short_toks, n_predict=0)
            r_ss = slot_action("save", "vault_short.bin")
            print(f"Saved vault_short.bin: {len(short_toks)} tok, {os.path.getsize(os.path.join(SLOT_DIR,'vault_short.bin'))/1048576:.2f} MiB, {r_ss.get('timings',{}).get('save_ms',0):.1f} ms", flush=True)

            # 3. vault_full.bin (~20K tokens, no checkpoints)
            vault_toks = tokenize(vault_prefix, add_special=False, parse_special=True)
            complete_tokens(vault_toks, n_predict=0)
            r_sf = slot_action("save", "vault_full.bin")
            save_nockpt_ms = round(r_sf.get("timings", {}).get("save_ms", 0), 1)
            full_nockpt_size = os.path.getsize(os.path.join(SLOT_DIR, "vault_full.bin"))
            print(f"Saved vault_full.bin (ctxcp=0): {len(vault_toks)} tok, {full_nockpt_size/1048576:.2f} MiB, {save_nockpt_ms:.1f} ms", flush=True)

            summary["c2"]["save_nockpt_ms"] = save_nockpt_ms
            summary["c2"]["save_nockpt_mib"] = round(full_nockpt_size / (1024 * 1024), 2)

            # Parse all three files & verify byte-exact structure!
            empty_info, empty_bytes = parse_slot_file(os.path.join(SLOT_DIR, "vault_empty.bin"))
            short_info, short_bytes = parse_slot_file(os.path.join(SLOT_DIR, "vault_short.bin"))
            full_info, full_bytes = parse_slot_file(os.path.join(SLOT_DIR, "vault_full.bin"))

            for name, inf in [("empty", empty_info), ("short", short_info), ("full", full_info)]:
                print(
                    f"  Parsed {name:5s}: total={inf['size_bytes']/1048576:6.2f} MiB | "
                    f"n_tok={inf['n_tokens']:5d} | mem_attn={inf['mem_attn']['bytes']/1048576:6.2f} MiB "
                    f"(cells={inf['mem_attn']['cell_count']}) | "
                    f"mem_recr={inf['mem_recr']['bytes']/1048576:5.2f} MiB "
                    f"(R={inf['mem_recr']['r_bytes']/1048576:.2f}, P={inf['mem_recr']['p_bytes']/1048576:.3f}, "
                    f"S={inf['mem_recr']['s_bytes']/1048576:.2f}, replay={inf['mem_recr']['replay_bytes']/1048576:.2f}, "
                    f"rs_replay={inf['mem_recr']['rs_replay']}) | "
                    f"tail(mem_idx+draft)={inf['tail_bytes']/1048576:6.2f} MiB",
                    flush=True,
                )

            summary["c1"]["parsed_layout"] = {
                "empty_tokens": empty_info["n_tokens"],
                "short_tokens": short_info["n_tokens"],
                "full_tokens": full_info["n_tokens"],
                "full_total_mib": round(full_info["size_bytes"] / 1048576, 2),
                "full_mem_attn_mib": round(full_info["mem_attn"]["bytes"] / 1048576, 2),
                "full_mem_recr_mib": round(full_info["mem_recr"]["bytes"] / 1048576, 2),
                "full_mem_recr_r_mib": round(full_info["mem_recr"]["r_bytes"] / 1048576, 2),
                "full_mem_recr_p_mib": round(full_info["mem_recr"]["p_bytes"] / 1048576, 3),
                "full_mem_recr_s_mib": round(full_info["mem_recr"]["s_bytes"] / 1048576, 2),
                "full_mem_recr_replay_mib": round(full_info["mem_recr"]["replay_bytes"] / 1048576, 2),
                "full_tail_mem_idx_mib": round(full_info["tail_bytes"] / 1048576, 2),
            }

            # Splice the 3 Warm-State-Only slot files!
            d_short = splice_warm_state(empty_info, empty_bytes, short_info, short_bytes, "S_only", os.path.join(SLOT_DIR, "warmS_short.bin"))
            d_20k_s = splice_warm_state(empty_info, empty_bytes, full_info, full_bytes, "S_only", os.path.join(SLOT_DIR, "warmS_20k.bin"))
            d_20k_rps = splice_warm_state(empty_info, empty_bytes, full_info, full_bytes, "RPS_all", os.path.join(SLOT_DIR, "warmRPS_20k.bin"))
            print(f"Spliced L2 diffs (layer-0 S first 1024 floats): short={d_short:.4f}, 20k_S={d_20k_s:.4f}, 20k_RPS={d_20k_rps:.4f}", flush=True)
            summary["c1"]["splice_l2_diffs"] = {
                "warmS_short": round(d_short, 4),
                "warmS_20k": round(d_20k_s, 4),
                "warmRPS_20k": round(d_20k_rps, 4),
            }

            # Evaluate Conditions A, B, C, D (and also short full-KV sanity check!)
            # Notice: for empty_prefix ("<|im_start|>system\n"), we close the system turn cleanly:
            # prefix_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            # Wait: to guarantee cache_n == len(empty_toks), the query MUST start with empty_prefix!
            c1_prefix = empty_prefix + "You are an expert technical assistant. Answer concisely.<|im_end|>\n"
            print("\n--- PHASE 4: Track C1 Controlled Ablation (4-token context, varying ONLY DeltaNet state) ---", flush=True)
            eval_condition("A_cold_empty_4tok", "vault_empty.bin", c1_prefix, summary["conditions"])
            eval_condition("B_warmS_short_4tok", "warmS_short.bin", c1_prefix, summary["conditions"])
            eval_condition("C_warmS_20k_4tok", "warmS_20k.bin", c1_prefix, summary["conditions"])
            eval_condition("D_warmRPS_20k_4tok", "warmRPS_20k.bin", c1_prefix, summary["conditions"])

            # Bonus sanity check: restore vault_short.bin (full 250-tok KV) to verify needles ARE recallable from short_body
            eval_condition("S_full_short_250tok", "vault_short.bin", short_prefix, summary["conditions"])

        # Write JSON + human-readable text summary
        with open(JSON_OUT, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        lines = []
        lines.append(f"Track C2 & C1 Probe — {summary['timestamp']}")
        lines.append(f"Model: Qwen4-35B-A3B UD-IQ4_XS | Binary: llama.cpp-qwen4-laptop (f754e88ba)")
        lines.append("")
        lines.append("=== C2: KV-Vault Startup Pinning ===")
        c2 = summary["c2"]
        lines.append(f"Vault size: {c2['vault_tokens']} tokens ({c2['vault_chars']} chars)")
        lines.append(f"Cold prefill: {c2['cold_prefill_ms']/1000:.2f} s ({c2['cold_prefill_tok_s']:.1f} tok/s), wall {c2['cold_prefill_wall_s']:.2f} s")
        lines.append(f"Save (ctxcp=8, cms=8192): {c2['save_ckpt_ms']:.1f} ms | file = {c2['save_ckpt_mib']:.2f} MiB")
        lines.append(f"Save (ctxcp=0):           {c2['save_nockpt_ms']:.1f} ms | file = {c2['save_nockpt_mib']:.2f} MiB")
        lines.append(f"Cold restart restore (ctxcp=8): {c2['cold_restore_ms']:.1f} ms (wall {c2['cold_restore_wall_ms']:.1f} ms)")
        lines.append(f"Speedup vs cold prefill: {c2['cold_prefill_ms'] / max(c2['cold_restore_ms'], 1.0):.1f}x")
        lines.append(f"VRAM after restore: {c2['vram_after_restore']['vram_used_mib']} MiB | RSS: {c2['rss_after_restore_mib']} MiB")
        lines.append("Multi-question rollback (no manual restore between Q1 and Q2):")
        for rb in c2["multi_question_rollback"]:
            lines.append(f"  {rb['id']}: cache_n={rb['cache_n']} prompt_n={rb['prompt_n']} prompt_ms={rb['prompt_ms']} ms")
        lines.append("")
        lines.append("=== Slot Binary Breakdown (ctxcp=0, 20K Vault) ===")
        pl = summary["c1"]["parsed_layout"]
        lines.append(f"Total: {pl['full_total_mib']:.2f} MiB ({pl['full_tokens']} tokens)")
        lines.append(f"  mem_attn (10 full-attn layers, Q8_0 K/V): {pl['full_mem_attn_mib']:.2f} MiB")
        lines.append(
            f"  mem_recr (30 DeltaNet layers, F32):       {pl['full_mem_recr_mib']:.2f} MiB "
            f"(R={pl['full_mem_recr_r_mib']:.2f}, P={pl['full_mem_recr_p_mib']:.3f}, "
            f"S={pl['full_mem_recr_s_mib']:.2f}, rs_replay={pl['full_mem_recr_replay_mib']:.2f})"
        )
        lines.append(f"  tail (mem_idx Q8_0 + draft appendix):     {pl['full_tail_mem_idx_mib']:.2f} MiB")
        lines.append("")
        lines.append("=== C1 & C2 Controlled Evaluation (5 Conditions + Short Full-KV Sanity) ===")
        for label in ["A_cold_empty_4tok", "B_warmS_short_4tok", "C_warmS_20k_4tok", "D_warmRPS_20k_4tok", "S_full_short_250tok", "E_full_kv_20k"]:
            cond = summary["conditions"][label]
            lines.append(f"\n[{label}] (slot={cond['slot_file']})")
            for q in cond["questions"]:
                lines.append(
                    f"  {q['id']:12s} | cache={q['cache_n']:5d} pp={q['prompt_n']:3d} ({q['prompt_ms']:6.1f} ms) "
                    f"tg={q['predicted_tok_s']:5.2f} tok/s | hits={len(q['hits'])}/{q['expected_count']} {q['hits']} | {q['answer']}"
                )
            for p in cond["logit_probes"]:
                lines.append(f"  {p['id']:16s} | match={p['exact_match']} | cont={p['continuation']!r} | top3={p['top5_first_tok'][:3]}")

        txt = "\n".join(lines) + "\n"
        with open(RAW_OUT, "w", encoding="utf-8") as f:
            f.write(txt)
        print("\n" + txt, flush=True)
    finally:
        # Clean up temporary .bin files on disk
        if os.path.exists(SLOT_DIR):
            shutil.rmtree(SLOT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
