#!/usr/bin/env python3
"""Phase 4: each probe's primary metrics against our build (base) and the upstream build without changes (up1213).

  python3 bench/qwen4-speed/phase4_table.py [TAG ...]       (default: every tag in the ledger)

Medians over runs (summarize.py's aggregation); change in % against base, and against up1213 in brackets.
For speculative configs, also the share of drafted tokens accepted (agentic 32K turn 1).
"""
import collections, importlib.util, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s", os.path.join(HERE, "summarize.py"))
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
agg = collections.defaultdict(lambda: collections.defaultdict(list)); vram = collections.defaultdict(list)
for l in open(os.path.join(HERE, "ledger.jsonl")):
    d = json.loads(l)
    if d.get("error"):
        continue
    for k, v in S.metrics(d).items():
        agg[d["tag"]][k] += v
    vram[d["tag"]].append(d["peak_vram_mib"] - d["desktop_vram_mib"])
med = {t: {k: statistics.median(v) for k, v in d.items()} for t, d in agg.items()}
KEYS = [("prose_decode", "prose dec"), ("ctx16k_decode", "16K dec"), ("ctx16k_prefill", "16K prefill"),
        ("a32k_t1_decode", "32K code dec"), ("a32k_t1_prefill", "32K prefill"), ("a32k_t2_ttft_s", "32K tool s"),
        ("a48k_t1_decode", "48K code dec"), ("a48k_t2_ttft_s", "48K tool s"), ("a32k_t1_accept", "32K accepted")]
tags = sys.argv[1:] or list(med)
for t in tags:
    print(f"== {t}  (server VRAM {max(vram[t]):.0f} MiB, by day ~{(max(vram[t]) + 1700) / 1024:.1f} GiB)")
    for k, name in KEYS:
        if k not in med[t]:
            continue
        v = med[t][k]
        rel = lambda ref: f"{100 * (v / med[ref][k] - 1):+.0f}%" if k in med.get(ref, {}) and k != "a32k_t1_accept" else ""
        print(f"   {name:14s} {v:8.2f}   vs base {rel('base'):>5s}   vs up1213 {rel('up1213'):>5s}")
