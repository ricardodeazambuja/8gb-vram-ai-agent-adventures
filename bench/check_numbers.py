#!/usr/bin/env python3
"""Recompute the headline numbers of the docs from the committed result files, and say if any disagree.

Needs no GPU, no models and nothing git-ignored, so it works on a clean clone. A rerun that writes new
result files can be compared the same way, remembering that sampled runs differ a little.
Usage: python3 bench/check_numbers.py
"""
import datetime as _dt
import csv
import json
import math
import os
import re
import statistics

BENCH = os.path.dirname(os.path.abspath(__file__))
BV = f"{BENCH}/beyond-vision/results"
VC = f"{BENCH}/visual-control/results"
bad = 0


def load(path):
    with open(path) as f:
        return json.load(f)


def same(label, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {label}: {got}" + ("" if ok else f" (docs say {want})"))


def repeats(name, arm):
    rows = [r for r in load(f"{BV}/replay-{name}.json") if r["arm"] == arm]
    return sum(r["repeats"] for r in rows), sum(r["samples"] for r in rows), sum(r["repeats"] > 0 for r in rows)


def glance(key):
    items = load(f"{VC}/glance-{key}.json")["items"]
    return sum(i["ok"] for i in items), len(items)


def fisher(a, b, c, d):
    """Two-sided exact test on [[a, b], [c, d]]."""
    n, row, col = a + b + c + d, a + b, a + c
    p = lambda x: math.comb(col, x) * math.comb(n - col, row - x) / math.comb(n, row)
    low, high = max(0, row + col - n), min(row, col)
    return sum(p(x) for x in range(low, high + 1) if p(x) <= p(a) * (1 + 1e-9))


def bound(n, tail=0.05):
    """95% two-sided: with 0/n, the true rate is under this."""
    return 1 - (tail / 2) ** (1 / n)


same("replay VL 0.1", repeats("lfm3vl-think", "default"), (32, 52, 11))
same("replay VL 0.7", repeats("lfm3vl-think", "temp0.7"), (8, 52, 5))
same("replay 1.7B", repeats("lfm3-think", "default"), (0, 52, 0))
rows = load(f"{BV}/replay-lfm3vl-think.json")
odd = {r["run"] for i, r in enumerate(rows[::2]) if i % 2}
base = sum(r["repeats"] for r in rows if r["arm"] == "default" and r["run"] in odd)
lora = sum(r["repeats"] for r in load(f"{BV}/replay-agent-lora.json") if r["arm"] == "default" and r["run"] in odd)
same("held-out repeats, plain", base, 21)
same("held-out repeats, agent LoRA", lora, 7)

doom = load(f"{BENCH}/steering/results/doom-lfm3vl.json")
for key, r, want in (("plain", doom["plain"], (0, 18, 0.93, 769, 14)), ("steered", doom["steered"], (0, 6, 0.80, 129, 4)),
                     ("temp 0.7", load(f"{BV}/pibench-temp07.json"), (0, 6, 0.24, 3, 3)),
                     ("agent LoRA", load(f"{BV}/pibench-agent-lora.json"), (0, 6, 0.48, 34, 3))):
    same(f"pibench {key}", (r["solved"], r["runs"], round(r["median_repeat_share"], 2), r["worst_longest_run"], r["timeouts"]), want)
for key, r, want in (("plain", doom["plain"], (76, 162)), ("steered", doom["steered"], (7, 28)),
                     ("temp 0.7", load(f"{BV}/pibench-temp07.json"), (30, 54)),
                     ("agent LoRA", load(f"{BV}/pibench-agent-lora.json"), (27, 54))):
    same(f"tests {key}", (sum(x["passed"] for x in r["per_run"]), sum(x["tests"] for x in r["per_run"])), want)

same("0/6 upper bound", round(bound(6), 2), 0.46)
same("VL 0/6 against 1.7B 12/18, Fisher p", round(fisher(0, 6, 12, 6), 2), 0.01)
same("30/30 lower bound", round(1 - bound(30), 2), 0.88)
same("Gemma 30/30 against Groot 27/30, p", round(fisher(30, 0, 27, 3), 2), 0.24)
same("agent LoRA pictures 101 against 110 of 150, p", round(fisher(101, 49, 110, 40), 2), 0.31)

same("Gemma glance", glance("gemma26b-think-on"), (30, 30))
same("Groot glance", glance("groot-think-on"), (27, 30))
with open(f"{BENCH}/vision/results/summary.md") as f:
    vision = f.read()
same("vision medians, s", [re.search(rf"\| {m} \|.*\| (\d+) s \|", vision)[1] for m in ("qwen3vl", "lfm3vl", "bolt")], ["5", "8", "110"])
same("Gemma median s", round(statistics.median(i["secs"] for i in load(f"{VC}/glance-gemma26b-think-on.json")["items"])), 17)
same("Groot median s", round(statistics.median(i["secs"] for i in load(f"{VC}/glance-groot-think-on.json")["items"])), 16)
same("graft, thinking off", glance("graft-think-off"), (14, 150))
same("agent LoRA glance", glance("agent-lora-think-off"), (101, 150))

eyes = load(f"{BV}/eyes.json")
same("two models", (sum(i["ok"] for i in eyes), len(eyes)), (57, 60))
same("two models, kinds of miss", sorted({i["scene"] for i in eyes if not i["ok"]}), ["tanks"])
same("two models, s", round(statistics.median(i["eye_secs"] + i["driver_secs"] for i in eyes)), 16)

proj = load(f"{BV}/projector-eval.json")
same("new projector", sum(i["ok"] for i in proj["items"]), 35)
for scene in ("tanks", "signal", "gauge"):
    answers = {json.dumps(i.get("calls") or i.get("text")) for i in proj["items"] if i["scene"] == scene}
    same(f"new projector, different answers to {scene}", len(answers), 1)

# MoE expert cache and the Gemma template (docs/how-it-fits.md §12, bench/moe-cache/)
MC = f"{BENCH}/moe-cache/logs"


def decode(label, d=MC):  # mean decode tok/s of the 400-token runs in one srvbench log
    with open(f"{d}/srv-{label}.log") as f:
        runs = [float(m[1]) for m in re.finditer(r"eval time = .*/\s+400 tokens .*?([\d.]+) tokens per second", f.read())]
    return statistics.mean(runs)


def reprocessed(label):  # prompt tokens processed per request in one agent-loop log
    with open(f"{MC}/srv-{label}.log") as f:
        return [int(m[1]) for m in re.finditer(r"prompt eval time = .*/\s+(\d+) tokens", f.read())]


for name, base, cache, want in [("Qwen3.6", "ncmoe32", "cache2900-s0.95", (24.9, 39.4, 58)),
                                ("Gemma 26B", "gemma-ncmoe22", "gemma-cache-s0.95", (21.0, 30.0, 43)),
                                ("Flint", "flint-ncmoe42", "flint-cache-s0.95", (26.9, 32.1, 19))]:
    a, b = decode(base), decode(cache)
    same(f"{name} decode, layers / cache / gain %", (round(a, 1), round(b, 1), round((b / a - 1) * 100)), want)
same("Gemma reprocessed per turn, stock template", reprocessed("pi-gemma-stock"), [1416, 743, 1147, 47, 41])
same("Gemma reprocessed per turn, no-newline template", reprocessed("pi-gemma-nonl"), [1416, 14, 14, 25, 25])
# ThinkingCap: the first two requests are the divergence check, then the agent loop (two loops, off/on, when fixed)
for label in ("tcap-stock", "tcap-nonl", "tcap-think-stock", "tcap-think-nonl"):
    same(f"ThinkingCap reprocessed per turn, {label}", reprocessed(label)[2:], [1416, 443, 616, 48, 48])
same("ThinkingCap reprocessed per turn, empty thoughts kept", reprocessed("tcap-empty")[4:],
     [2, 17, 17, 28, 28, 3, 17, 17, 28, 28])
same("Gemma reprocessed per turn, empty thoughts kept (off, on)", reprocessed("gemma-empty")[4:],
     [5, 14, 14, 25, 25, 5, 14, 14, 25, 25])
# daytime cache sizes (bench/moe-cache/README.md, step 16): night size (two runs) -> day size, decode change %
EX = f"{BENCH}/moe-cache/experimental/logs"
for name, night, day, want in [("q36", 2900, 1580, (38.7, 35.3, -9)), ("q38", 2770, 1770, (49.0, 43.1, -12)),
                               ("flint", 2168, 1024, (32.6, 29.0, -11)), ("ornith", 2983, 1713, (44.5, 38.5, -13))]:
    a = statistics.mean([decode(f"day-{name}-c{night}", EX), decode(f"day-{name}-c{night}-b", EX)])
    b = decode(f"day-{name}-c{day}", EX)
    same(f"{name} decode, night / day cache / change %", (round(a, 1), round(b, 1), round((b / a - 1) * 100)), want)
a = statistics.mean([decode("day-q36-ncmoe36", EX), decode("day-q36-ncmoe36-b", EX)])
b = decode("day-q36-c1580-c", EX)
same("Qwen3.6 daytime VRAM decode, n-cpu-moe 36 / cache 1580 / gain %", (round(a, 1), round(b, 1), round((b / a - 1) * 100)),
     (21.4, 34.8, 62))

# upstream's merged #30966 vs our pre-merge build (bench/moe-cache/README.md, step 18): old (two runs) / merged decode,
# change %, and the % of misses computed on the CPU in batches over 8 tokens, old / merged


def cpu_share_over8(label):
    with open(f"{EX}/srv-{label}.log") as f:
        m = re.findall(r"ubatch  > 8: hits = \d+, misses = (\d+) \((\d+) on the CPU\)", f.read())[-1]
    return round(100 * int(m[1]) / int(m[0]))


for q, want in [("q38", (48.0, 51.2, 7, 88, 9)), ("q36", (39.0, 40.4, 4, 89, 9))]:
    a = statistics.mean([decode(f"s18-{q}-old", EX), decode(f"s18-{q}-old-b", EX)])
    b = decode(f"s18-{q}-new", EX)
    same(f"{q} merged #30966: decode old / merged / change %, CPU share over 8 old / merged",
         (round(a, 1), round(b, 1), round((b / a - 1) * 100), cpu_share_over8(f"s18-{q}-old"), cpu_share_over8(f"s18-{q}-new")), want)
# step 18b: the merged build with GGML_OP_OFFLOAD_MIN_BATCH = limit + 1; old = mean of its three runs (18 twice, 18b)
for q, want in [("q38", (48.4, 53.2, 10, 89)), ("q36", (39.0, 41.5, 6, 89))]:
    a = statistics.mean([decode(f"s18-{q}-old", EX), decode(f"s18-{q}-old-b", EX), decode(f"s18b-{q}-old", EX)])
    b = decode(f"s18b-{q}-new-omb", EX)
    same(f"{q} merged + offload threshold: decode old / merged / change %, CPU share over 8",
         (round(a, 1), round(b, 1), round((b / a - 1) * 100), cpu_share_over8(f"s18b-{q}-new-omb")), want)
# step 18/18b turns (client side, turnbench rows in step18*.log): tok/s of the 48/100/200/600-token turns per label


def turns(label):
    txt = open(f"{EX}/step18.log").read() + open(f"{EX}/step18b.log").read()
    block = txt.split(f"### {label} |")[1].split("###")[0]
    return [float(m[1]) for m in re.finditer(r"^\s+\d+\s+\d+\s+\d+\s+([\d.]+)$", block, re.M)]


for q, want in [("q38", ([98.5, 146.4, 172.1, 243.8], [57.3, 78.7, 106.0, 243.9], [108.7, 165.1, 177.6, 243.7])),
                ("q36", ([76.7, 109.8, 139.5, 218.0], [63.0, 88.5, 141.7, 200.3], [83.1, 117.7, 140.9, 219.6]))]:
    old = [round(statistics.mean(v), 1) for v in zip(turns(f"s18-{q}-old"), turns(f"s18-{q}-old-b"), turns(f"s18b-{q}-old"))]
    same(f"{q} turns 48/100/200/600: old mean / merged / merged + threshold",
         (old, turns(f"s18-{q}-new"), turns(f"s18b-{q}-new-omb")), want)
# step 19/19c (bench/moe-cache/README.md, the full upstream sync): Qwen3.8 decode per run, server side
same("q38 decode, step 19: default / sync / default", [round(decode(f"s19-q38-{x}", EX), 1) for x in ("merged", "sync", "merged-b")],
     [51.8, 47.1, 51.2])
same("q36 decode, step 19: default / sync / default", [round(decode(f"s19-q36-{x}", EX), 1) for x in ("merged", "sync", "merged-b")],
     [42.6, 41.8, 41.2])
same("q38 decode, step 19c: default, sync, no-31888, sync no graphs, default no graphs, sync, default",
     [round(decode(f"s19c-{x}", EX), 1) for x in ("merged", "sync", "sync-no31888", "sync-nographs", "merged-nographs", "sync-b", "merged-b")],
     [47.6, 48.5, 49.5, 49.6, 49.5, 51.2, 50.7])
same("q38 decode at 2000 MiB, step 19c: MTP default / MTP sync / no MTP default / no MTP sync",
     [round(decode(f"s19c-{x}", EX), 1) for x in ("mtp-merged", "mtp-sync", "c2000-merged", "c2000-sync")], [43.4, 43.5, 47.0, 48.5])
# step 19 agent loop (prompt tokens reprocessed per turn) and step 19c MTP acceptance


def reproc19(label):
    block = open(f"{EX}/step19.log").read().split(f"### {label} |")[1].split("###")[0]
    rows = block.split("-- agent loop")[1].split("vram end")[0]
    return [int(m[1]) for m in re.finditer(r"^\s+\d+\s+\d+\s+\d+\s+(\d+)\s", rows, re.M)]


for q, want in [("q38", ([443, 25, 78, 78, 78, 25], [443, 25, 78, 78, 25, 25])), ("q36", ([443, 25, 212, 25, 25, 25],) * 2)]:
    same(f"{q} agent loop reprocessed per turn, step 19: default (both runs) / sync",
         (reproc19(f"s19-{q}-merged"), reproc19(f"s19-{q}-sync")), want)
    same(f"{q} agent loop, step 19: the two default runs agree", reproc19(f"s19-{q}-merged"), reproc19(f"s19-{q}-merged-b"))
for b in ("merged", "sync"):
    with open(f"{EX}/srv-s19c-mtp-{b}.log") as f:
        m = re.findall(r"#mean acc len = ([\d.]+), #acc rate/pos = \(([\d.]+)", f.read())[-1]  # cumulative over the run: the last line
    same(f"q38 MTP, step 19c {b}: mean accepted length, first-position acceptance", (m[0], m[1]), ("2.11", "0.839"))
# bench/template-compare (2026-11-11): Bonsai 2's template against Unsloth's on 18 captured pi requests x 4 efforts
TC = load(f"{BENCH}/template-compare/results/prompts.json")
tc_err = {a: sorted({k.split("#effort=")[-1] for k, r in TC.items() if r[a].startswith("ERROR")}) for a in ("bonsai2", "unsloth")}
tc_both = [r for r in TC.values() if not r["bonsai2"].startswith("ERROR") and not r["unsloth"].startswith("ERROR")]
same("template-compare: renders, errors (bonsai2), efforts that fail (bonsai2 / unsloth), identical where both render",
     (len(TC), sum(r["bonsai2"].startswith("ERROR") for r in TC.values()), tc_err["bonsai2"], tc_err["unsloth"],
      sum(r["bonsai2"] == r["unsloth"] for r in tc_both), len(tc_both)), (72, 18, ["high"], [], 54, 54))

# Qwen4-35B-A3B (docs/models/qwen4-35b-a3b.md): qwen-bench raw output, pibench rows, the template render check
def qbench(name):
    t = open(os.path.join(BENCH, "qwen4/raw", name)).read()
    return (float(re.search(r"gen ([\d.]+) t/s", t).group(1)), int(re.search(r"prefill: \d+ tokens at (\d+) t/s", t).group(1)))
same("qwen4: decode, prefill (static NCMOE 38 / cache 1100 / MTP 1)",
     [qbench(f) for f in ("qwen-bench-ncmoe38-ub1024.txt", "qwen-bench-cache1100-mb128-ub1024.txt",
                          "qwen-bench-mtp1-ncmoe39-mtpexpcpu.txt")], [(25.3, 273), (25.5, 159), (24.7, 246)])
with open(os.path.join(BENCH, "results/results.csv")) as f:
    q4 = [r for r in csv.DictReader(f) if r["model"] == "qwen4"]
same("qwen4: pibench solved / attempts", (sum(r["solved"] == "True" for r in q4), len(q4)), (17, 18))
same("qwen4: template renders that differ",
     open(os.path.join(BENCH, "audits/2026-12-04/qwen4-35b-a3b-render-compare.txt")).read().split("\n")[1],
     "180 renders, 0 differ")

q4v = [ln for ln in open(os.path.join(BENCH, "vision/results/summary.md")) if ln.startswith("| qwen4-llm |")][0].split("|")
same("qwen4: vision OCR, boxes as asked, overall", (q4v[2].strip(), q4v[3].strip(), q4v[7].strip()), ("100%", "78%", "**97%**"))

# Qwen4 laptop speed investigation (docs/qwen4-laptop-speed.md): ledger medians and raw measurements
QS = os.path.join(BENCH, "qwen4-speed")
_qs = {}
for _l in open(os.path.join(QS, "ledger.jsonl")):
    _d = json.loads(_l)
    if not _d.get("error"):
        _qs.setdefault(_d["tag"], []).append(_d)
        if _d["tag"] == "base" and _d["run_id"] < "20261212-2219":   # the 3 runs of phase 0
            _qs.setdefault("base0", []).append(_d)


def qs_median(tag, key):  # same aggregation as bench/qwen4-speed/summarize.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("qs_summarize", os.path.join(QS, "summarize.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    vals = [v for d in _qs[tag] for v in m.metrics(d)[key]]
    return round(statistics.median(vals), 2), round((max(vals) - min(vals)) / statistics.median(vals) * 100, 1)


same("qwen4-speed phase 0: base runs (3 + 1 interleaved in phase 2)", len(_qs["base"]), 4)
same("qwen4-speed phase 0: prose decode median, spread %", qs_median("base0", "prose_decode"), (23.29, 5.9))
same("qwen4-speed phase 0: 16K decode, prefill",
     (qs_median("base0", "ctx16k_decode")[0], qs_median("base0", "ctx16k_prefill")[0]), (20.51, 276.46))
same("qwen4-speed phase 0: agentic 32K decode, prefill, tool-result seconds",
     tuple(qs_median("base0", k)[0] for k in ("a32k_t1_decode", "a32k_t1_prefill", "a32k_t2_ttft_s")), (17.71, 263.01, 16.53))
same("qwen4-speed phase 0: agentic 48K decode, prefill, tool-result seconds",
     tuple(qs_median("base0", k)[0] for k in ("a48k_t1_decode", "a48k_t1_prefill", "a48k_t2_ttft_s")), (16.03, 225.63, 17.95))
same("qwen4-speed phase 0: peak VRAM, desktop VRAM (MiB)",
     (max(d["peak_vram_mib"] for d in _qs["base0"]), sorted({d["desktop_vram_mib"] for d in _qs["base0"]})), (6178.0, [374.0, 375.0]))
same("qwen4-speed phase 2: upstream vs ours, agentic 32K / 48K code decode",
     tuple(qs_median(t, k)[0] for t in ("base", "up1213") for k in ("a32k_t1_decode", "a48k_t1_decode")), (17.67, 16.02, 22.84, 22.56))
same("qwen4-speed phase 2: upstream vs ours, tool-result seconds 32K / 48K",
     tuple(qs_median(t, k)[0] for t in ("base", "up1213") for k in ("a32k_t2_ttft_s", "a48k_t2_ttft_s")), (16.53, 17.95, 14.35, 14.48))
same("qwen4-speed phase 2: upstream vs ours, prose / 16K decode, 16K / 48K prefill",
     tuple(qs_median(t, k)[0] for t in ("base", "up1213") for k in ("prose_decode", "ctx16k_decode", "ctx16k_prefill", "a48k_t1_prefill")),
     (23.07, 20.33, 276.45, 225.68, 24.15, 22.99, 281.09, 270.89))
_bpt = json.loads(open(os.path.join(QS, "raw/bytes_per_token-iq4xs-ncmoe38.txt")).read().splitlines()[-1])
same("qwen4-speed phase 1: routed MiB read per token (NCMOE 38)", _bpt["routed_mib_per_token"], 494.0)
_bw = max(float(re.search(r"best\s+([\d.]+)", ln).group(1)) for f in os.listdir(os.path.join(QS, "raw"))
          if f.startswith("membw-") for ln in open(os.path.join(QS, "raw", f)) if ln.startswith("threads"))
same("qwen4-speed phase 1: best RAM read GB/s", _bw, 37.5)


def qs_kl(name):  # perplexity ratio, mean KLD, 99% KLD, same top token % from raw/kl-NAME.txt
    t = open(os.path.join(QS, f"raw/kl-{name}.txt")).read()
    g = lambda p: round(float(re.search(p, t).group(1)), 4)
    return (g(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)"), g(r"Mean\s+KLD:\s*([\d.]+)"),
            round(g(r"99\.0%\s+KLD:\s*([\d.]+)"), 3), round(g(r"Same top p:\s*([\d.]+)"), 1))


for _n, _v in {"base-ub512": (0.9987, 0.0399, 0.539, 94.6), "up1213": (0.9987, 0.041, 0.583, 94.4),
               "u-k6": (1.1189, 0.2628, 3.095, 85.7), "u-k4": (1.4364, 0.7253, 6.688, 75.5)}.items():
    same(f"qwen4-speed phase 4: KL {_n} (PPL ratio, mean KLD, 99% KLD, same top %)", qs_kl(_n), _v)
_q4 = lambda tag, keys: tuple(qs_median(tag, k)[0] for k in keys)
same("qwen4-speed phase 4: prefill batch, 16K / 32K prefill, tool s, 16K / 32K decode",
     {t: _q4(t, ("ctx16k_prefill", "a32k_t1_prefill", "a32k_t2_ttft_s", "ctx16k_decode", "a32k_t1_decode"))
      for t in ("up1213", "u-ub2048", "u-ub2048-nc40", "u-ub4096-nc40", "u-ub4096-nc40-c64k")},
     {"up1213": (281.09, 280.09, 14.35, 22.99, 22.84), "u-ub2048": (423.35, 420.37, 9.48, 23.34, 22.61),
      "u-ub2048-nc40": (425.84, 421.39, 9.52, 23.04, 22.12), "u-ub4096-nc40": (580.55, 573.7, 6.96, 19.78, 20.94),
      "u-ub4096-nc40-c64k": (582.51, 574.75, 6.97, 22.67, 22.05)})
same("qwen4-speed phase 4: MTP, prose / 32K code / turn 2 decode",
     {t: _q4(t, ("prose_decode", "a32k_t1_decode", "a32k_t2_decode")) for t in ("u-mtp1", "u-mtp1-p05", "u-mtp2", "u-mtp2-p05")},
     {"u-mtp1": (25.82, 27.09, 26.29), "u-mtp1-p05": (25.68, 27.22, 25.51), "u-mtp2": (22.2, 25.63, 24.53),
      "u-mtp2-p05": (23.46, 26.58, 24.33)})
same("qwen4-speed phase 4: candidate profile (prose, 16K, 32K, 48K decode, 32K prefill, tool s 32K / 48K)",
     _q4("u-mtp1-ub2048-nc40", ("prose_decode", "ctx16k_decode", "a32k_t1_decode", "a48k_t1_decode", "a32k_t1_prefill",
                                "a32k_t2_ttft_s", "a48k_t2_ttft_s")), (25.55, 26.6, 26.61, 26.76, 401.9, 9.92, 10.15))
same("qwen4-speed phase 4: k=4 prose / 32K code decode, tool s", _q4("u-k4", ("prose_decode", "a32k_t1_decode", "a32k_t2_ttft_s")),
     (31.17, 28.96, 13.05))
same("qwen4-speed phase 4: 10-minute decode median, 6 / 4 threads",
     tuple(round(statistics.median(r["decode_tps"] for r in _qs[t][0]["metrics"]["sustain"][0]), 1) for t in ("u-sustain-t6", "u-sustain-t4")),
     (23.3, 23.0))

same("qwen4-speed phase 4: other MTP heads, prose / 32K code / turn 2 decode",
     {t: _q4(t, ("prose_decode", "a32k_t1_decode", "a32k_t2_decode")) for t in ("u-mtp1-unsloth-q8", "u-mtp1-codemtp-bf16")},
     {"u-mtp1-unsloth-q8": (23.58, 26.14, 26.18), "u-mtp1-codemtp-bf16": (22.45, 25.7, 23.42)})

same("qwen4-speed phase 4: KL u-iq3 (PPL ratio, mean KLD, 99% KLD, same top %)", qs_kl("u-iq3"), (0.9018, 0.1819, 2.141, 88.0))
same("qwen4-speed phase 4: IQ3_XXS, DFlash, no mmap: prose / 32K code decode, 32K prefill, tool s",
     {t: _q4(t, ("prose_decode", "a32k_t1_decode", "a32k_t1_prefill", "a32k_t2_ttft_s"))
      for t in ("u-iq3", "u-iq3-nc36", "u-dflash4", "u-dflash8", "u-nommap")},
     {"u-iq3": (19.26, 17.94, 307.95, 13.1), "u-iq3-nc36": (19.84, 18.97, 322.89, 12.52),
      "u-dflash4": (17.9, 20.08, _q4("u-dflash4", ("a32k_t1_prefill",))[0], 15.05),
      "u-dflash8": (12.7, 13.44, _q4("u-dflash8", ("a32k_t1_prefill",))[0], 14.23), "u-nommap": (24.33, 21.8, 286.83, 14.0)})
_mm = {re.search(r"type_a=(\w+)", ln).group(1): float(re.search(r"([\d.]+) us/run", ln).group(1))
       for ln in open(os.path.join(QS, "raw/mmid-cpu-perf.txt")) if ln.startswith(" MUL_MAT_ID")}
same("qwen4-speed phase 4: CPU MUL_MAT_ID us, iq4_xs / q4_0 / q4_K", (_mm["iq4_xs"], _mm["q4_0"], _mm["q4_K"]), (149.38, 152.94, 114.66))

# phase 5 timing: minutes from the previous ledger run's start to this one's (docs "How long each item takes")
_all = [json.loads(_l) for _l in open(os.path.join(QS, "ledger.jsonl"))]
_gap = {_b["run_id"]: round((_dt.datetime.fromisoformat(_b["time"]) - _dt.datetime.fromisoformat(_a["time"])).total_seconds() / 60, 1)
        for _a, _b in zip(_all, _all[1:])}
_full = [_gap[_d["run_id"]] for _d in _all if _d["tag"] in ("base", "up1213") and _gap.get(_d["run_id"], 99) < 20]
_short = [_gap[_d["run_id"]] for _d in _all if _d["workloads"].count(",") == 1 and _d["tag"] != "u-ub2048"
          and _d["time"] < "2026-12-13T00:10"]
_sus = [_gap[_d["run_id"]] for _d in _all if _d["tag"].startswith("u-sustain")]
same("qwen4-speed phase 5 timing: full runs (n, median, min, max), short runs (same), sustain runs",
     ((len(_full), statistics.median(_full), min(_full), max(_full)),
      (len(_short), statistics.median(_short), min(_short), max(_short)), _sus),
     ((5, 9.4, 8.8, 11.2), (9, 4.0, 2.5, 4.5), [10.4, 11.3]))

# Stage 2 acceptance defaults & P1b+P2 root probe (docs/qwen4-laptop-speed.md)
same("qwen4-speed stage 2: prose, 16K decode/prefill, 32K prefill/tool s, 48K t1/t2 decode & tool s",
     (qs_median("stage2-default", "prose_decode")[0],
      qs_median("stage2-default", "ctx16k_decode")[0], qs_median("stage2-default", "ctx16k_prefill")[0],
      qs_median("stage2-default", "a32k_t1_prefill")[0], qs_median("stage2-default", "a32k_t2_ttft_s")[0],
      qs_median("stage2-default", "a48k_t1_decode")[0], qs_median("stage2-default", "a48k_t2_decode")[0],
      qs_median("stage2-default", "a48k_t2_ttft_s")[0]),
     (28.21, 29.98, 694.09, 680.4, 6.01, 30.96, 30.17, 6.0))
_rp = open(os.path.join(QS, "raw/root-p1b-p2-20261213.txt")).read()
_rp_ts = [round(json.loads(ln)["avg_ts"], 2) for ln in _rp.splitlines() if ln.startswith("{")]
same("qwen4-speed root P1b+P2: IPC, dTLB miss %, tg256 tok/s (Balanced 100 / Perf 100 / Perf 75)",
     (float(re.search(r"([\d.]+)\s+insn per cycle", _rp).group(1)),
      float(re.search(r"([\d.]+)%\s+of all dTLB cache accesses", _rp).group(1)),
      tuple(_rp_ts)),
     (1.11, 0.09, (30.18, 30.15, 25.33)))
_ps = open(os.path.join(QS, "raw/pre-stage3-nonroot-20261213.txt")).read()
_zc = open(os.path.join(QS, "raw/zero-cpp-wins-20261213.txt")).read()
_gp = open(os.path.join(QS, "raw/gomp-spincount-20261213.txt")).read()
same("qwen4-speed pre-stage3: blk40 GPU vs CPU ABBA decode (prose, 11K code, 7K tool)",
     tuple(tuple(float(x) for x in m) for m in re.findall(r"(prose|code_8k|tool_3k)\s+: decode CPU=([\d.]+) vs GPU=([\d.]+)", _ps) for m in [m[1:]]),
     ((27.91, 29.67), (29.19, 32.87), (30.63, 32.59)))
same("qwen4-speed pre-stage3: 64K -dub 256 q8 + GPU blk40 (peak VRAM MiB, 11K prefill, decode)",
     tuple(float(x) for x in re.search(r"gpu-blk40-dub256-q8:.*peak=(\d+) MiB[\s\S]*?code_11k:.*?\(([\d.]+) tok/s\) \| gen=256 @ ([\d.]+) tok/s", _zc).groups()),
     (5723.0, 676.84, 33.34))
same("qwen4-speed pre-stage3: ABBA GOMP_SPINCOUNT (default / 30k / 5k / 0)",
     tuple(float(re.search(rf"{k}\s+: decode=([\d.]+) tok/s", _gp).group(1)) for k in ("default", "spin30000", "spin5000", "spin0")),
     (29.65, 29.26, 25.58, 22.48))
same("qwen4-speed pre-stage3: 10-min sustain Performance + GPU blk40 (turns, med tok/s, peak VRAM MiB)",
     (len(_qs["stage2p5-perf-sustain"][0]["metrics"]["sustain"][0]),
      round(statistics.median(r["decode_tps"] for r in _qs["stage2p5-perf-sustain"][0]["metrics"]["sustain"][0]), 2),
      _qs["stage2p5-perf-sustain"][0]["peak_vram_mib"]),
     (33, 28.72, 5713.0))
same("qwen4-speed stage 2.5: prose, 16K decode/prefill, 32K prefill/tool s, 48K t1/t2 decode & tool s, peak VRAM MiB",
     (qs_median("stage2p5-default", "prose_decode")[0],
      qs_median("stage2p5-default", "ctx16k_decode")[0], qs_median("stage2p5-default", "ctx16k_prefill")[0],
      qs_median("stage2p5-default", "a32k_t1_prefill")[0], qs_median("stage2p5-default", "a32k_t2_ttft_s")[0],
      qs_median("stage2p5-default", "a48k_t1_decode")[0], qs_median("stage2p5-default", "a48k_t2_decode")[0],
      qs_median("stage2p5-default", "a48k_t2_ttft_s")[0],
      statistics.median(r["peak_vram_mib"] for r in _qs["stage2p5-default"])),
     (29.77, 32.12, 699.1, 686.08, 5.85, 33.29, 32.13, 5.94, 5731.0))

# Stage 2.5 quality guardrails & Stage 3 C2 AVX2 (docs/qwen4-laptop-speed.md, docs/models/qwen4-35b-a3b.md)
def _pb_stats(fn):
    t = open(os.path.join(QS, "raw", fn)).read()
    m1 = re.search(r"solved (\d+)/(\d+); hidden tests (\d+)/(\d+)", t)
    m2 = re.search(r"median time ([\d.]+) min", t)
    return (int(m1.group(1)), int(m1.group(2)), int(m1.group(3)), int(m1.group(4)), float(m2.group(1)))

same("qwen4-speed stage 2.5 guardrails: pibench high / low (solved, attempts, hidden, total, med min)",
     (_pb_stats("pibench-stage2p5-high.txt"), _pb_stats("pibench-stage2p5-low.txt")),
     ((17, 18, 161, 162, 1.2), (18, 18, 162, 162, 1.1)))
_v25 = [ln for ln in open(os.path.join(QS, "raw/vision-stage2p5.txt")) if ln.startswith("| qwen4-stage2p5 |")][0].split("|")
same("qwen4-speed stage 2.5 guardrails: vision OCR, pixels as asked, overall, median time",
     (_v25[2].strip(), _v25[3].strip(), _v25[7].strip(), _v25[8].strip()),
     ("100%", "73%", "**100%**", "34 s"))

_omp = open(os.path.join(QS, "raw/openmp-vs-threadpool-20261213.txt")).read()
same("qwen4-speed stage 3: ABBA GGML_OPENMP=ON vs OFF (omp-p50 / noomp-p50 / noomp-p100 tok/s)",
     tuple(float(re.search(rf"{k}\s+: decode=([\d.]+) tok/s", _omp).group(1)) for k in ("omp-p50", "noomp-p50", "noomp-p100")),
     (28.33, 28.80, 29.08))
_c2p = open(os.path.join(QS, "raw/c2-v4-mmid-perf-20261213.txt")).read()
same("qwen4-speed stage 3 C2: MUL_MAT_ID unit tests + iq4_xs/q4_K n=1,4,32,64 us",
     (re.search(r"(\d+/\d+) tests passed", _c2p).group(1),
      tuple(float(re.search(rf"type_a={ty},type_b=f32,n_mats=128,n_used=8,b=0,m=768,n={n},k=2048.*?\s([\d.]+) us/run", _c2p).group(1))
            for ty in ("iq4_xs", "q4_K") for n in (1, 4, 32, 64))),
     ("162/162", (101.67, 673.62, 3430.61, 5566.39, 106.62, 703.40, 3540.29, 5609.94)))
_c2a = open(os.path.join(QS, "raw/c2-abba-20261213.txt")).read().split("--- ABBA means ---")[1]
same("qwen4-speed stage 3 C2: ABBA stock-omp / stock-noomp / c2-v4 (pp32, pp64, tg256)",
     tuple(tuple(float(x) for x in re.search(rf"{k}\s+: pp32=\s*([\d.]+).*?pp64=\s*([\d.]+).*?tg256=\s*([\d.]+)", _c2a).groups())
           for k in ("stock-omp", "stock-noomp", "c2-v4")),
     ((86.53, 97.52, 26.22), (86.35, 99.26, 29.15), (95.45, 104.14, 29.64)))
same("qwen4-speed stage 3 C2: KL CPU-path lossless check (PPL ratio, mean KLD, 99% KLD, same top %)",
     qs_kl("stage3-c2"), (0.9919, 0.0447, 0.623, 94.2))
same("qwen4-speed stage 3 C2: prose, 16K decode/prefill, 32K prefill/tool s, 48K t1/t2 decode & tool s, peak VRAM MiB",
     (qs_median("stage3-c2", "prose_decode")[0],
      qs_median("stage3-c2", "ctx16k_decode")[0], qs_median("stage3-c2", "ctx16k_prefill")[0],
      qs_median("stage3-c2", "a32k_t1_prefill")[0], qs_median("stage3-c2", "a32k_t2_ttft_s")[0],
      qs_median("stage3-c2", "a48k_t1_decode")[0], qs_median("stage3-c2", "a48k_t2_decode")[0],
      qs_median("stage3-c2", "a48k_t2_ttft_s")[0],
      statistics.median(r["peak_vram_mib"] for r in _qs["stage3-c2"])),
     (32.94, 33.68, 698.81, 687.98, 6.03, 35.33, 34.01, 6.48, 5731.0))
_v3 = open(os.path.join(QS, "raw/vision-stage3-ondemand.txt")).read()
_v3r = [ln for ln in _v3.splitlines() if ln.startswith("| qwen4-stage3-ondemand |")][0].split("|")
_v3v = tuple(int(x) for x in re.search(r"Post-image VRAM across 12 images: min=(\d+) MiB, med=(\d+) MiB, max=(\d+) MiB", _v3).groups())
same("qwen4-speed stage 3 on-demand GPU ViT: vision OCR, pixels, overall, median s, post VRAM min/med/max MiB",
     (_v3r[2].strip(), _v3r[3].strip(), _v3r[7].strip(), _v3r[8].strip(), _v3v),
     ("100%", "89%", "**95%**", "16 s", (5825, 5841, 5861)))

# Bonsai 2.5 and Nemotron Lightning (docs/models/, bench/new-models-2026-12/README.md)
_nm = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new-models-2026-12", "raw")
def _nm_speed(name):  # decode and prompt tok/s of one qwen-bench run
    x = open(os.path.join(_nm, name + ".txt")).read()
    return (float(re.search(r"speed: gen ([\d.]+) t/s", x).group(1)), int(re.search(r"tokens at (\d+) t/s", x).group(1)))
same("new models: defaults next morning, bonsai25 / lightning (decode, prompt)",
     (_nm_speed("bonsai25-llm-defaults"), _nm_speed("lightning-llm-defaults")), ((46.1, 257), (38.3, 549)))
same("new models: 885 MHz, bonsai2 / bonsai25 plain / depth 1 at 24K / lightning all in RAM / tuned",
     tuple(_nm_speed(n) for n in ("bonsai2-32k-plain", "bonsai25-32k-plain", "bonsai25-24k-b256-depth1",
                                  "lightning-all-ram", "lightning-cache2300-maxbatch128-depth2")),
     ((31.0, 196), (30.8, 195), (39.5, 186), (24.3, 446), (36.6, 471)))
same("new models: pibench bonsai25 32K / 24K draft / lightning (solved, attempts, hidden, total, med min)",
     tuple(_pb_stats(os.path.join("..", "..", "results", f"stats-{n}.txt"))
           for n in ("bonsai25-32k", "bonsai25-mtp-24k", "lightning-64k")),
     ((18, 18, 162, 162, 2.0), (18, 18, 162, 162, 1.9), (14, 18, 148, 162, 3.7)))

print("\nall agree" if not bad else f"\n{bad} disagree")
raise SystemExit(bool(bad))
