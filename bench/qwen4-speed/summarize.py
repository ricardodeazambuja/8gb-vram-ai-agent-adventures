#!/usr/bin/env python3
"""Summarize ledger.jsonl: per tag, the primary metrics of docs/qwen4-laptop-speed.md.

  python3 summarize.py [--tags a,b] [--since RUN_ID_PREFIX] [--json]

Metrics (median over runs and reps; spread = max - min):
  prose_decode   decode tok/s, short prompts (median of the 3 prompts in each rep)
  ctx16k_prefill prefill tok/s of the 16K prompt;  ctx16k_decode  decode tok/s after it
  aNk_t1_prefill / aNk_t1_decode  agentic session turn 1 (code)
  aNk_t2_ttft_s  turn 2: seconds to process the ~3.5K-token tool result (prompt_ms)
  aNk_t2_decode  turn 2 decode tok/s
"""
import argparse, collections, json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(line):
    m, out = line["metrics"], collections.defaultdict(list)
    for rep in m.get("prose", []):
        out["prose_decode"].append(statistics.median(r["decode_tps"] for r in rep))
    for r in m.get("ctx16k", []):
        out["ctx16k_prefill"].append(r["prefill_tps"]); out["ctx16k_decode"].append(r["decode_tps"])
    for k in m:
        if k.startswith("agentic") and k.endswith("_t1"):
            a = k[len("agentic"):-3]
            for r in m[k]:
                out[f"a{a}_t1_prefill"].append(r["prefill_tps"]); out[f"a{a}_t1_decode"].append(r["decode_tps"])
                if r.get("draft_n"):
                    out[f"a{a}_t1_accept"].append(r["draft_accepted"] / r["draft_n"])
        if k.startswith("agentic") and k.endswith("_t2"):
            a = k[len("agentic"):-3]
            for r in m[k]:
                out[f"a{a}_t2_ttft_s"].append(r["prompt_ms"] / 1000); out[f"a{a}_t2_decode"].append(r["decode_tps"])
                out[f"a{a}_t2_tokens"].append(r["prompt_n"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags"); ap.add_argument("--since", default=""); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    tags = a.tags.split(",") if a.tags else None
    agg = collections.defaultdict(lambda: collections.defaultdict(list)); runs = collections.Counter()
    for l in open(os.path.join(HERE, "ledger.jsonl")):
        line = json.loads(l)
        if line.get("error") or line["run_id"] < a.since or (tags and line["tag"] not in tags):
            continue
        runs[line["tag"]] += 1
        for k, v in metrics(line).items():
            agg[line["tag"]][k] += v
    res = {t: {k: {"median": round(statistics.median(v), 2), "spread": round(max(v) - min(v), 2), "n": len(v)}
               for k, v in sorted(d.items())} for t, d in agg.items()}
    if a.json:
        print(json.dumps(res, indent=1)); return
    for t, d in res.items():
        print(f"== {t} ({runs[t]} runs)")
        for k, v in d.items():
            print(f"   {k:18s} {v['median']:8.2f}  spread {v['spread']:6.2f}  n={v['n']}")


if __name__ == "__main__":
    main()
