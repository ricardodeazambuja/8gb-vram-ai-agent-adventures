#!/usr/bin/env python3
"""Per-workload thermal summary of one or more runs: raw/<run_id>/samples.jsonl.

  python3 thermals.py RUN_ID [RUN_ID...]      (or 'last' for the newest run)

Per mark (load, cool, prose#0, ...): seconds, CPU package max / median (coretemp1), CPU clock median and p10,
GPU max temp, VRAM max, memory-pressure max, share of the time the package was thermally throttled.
"""
import json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ids = sys.argv[1:] or ["last"]
if ids == ["last"]:
    ids = [sorted(d for d in os.listdir(os.path.join(HERE, "raw")) if d[:4].isdigit())[-1]]
for rid in ids:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "raw", rid, "samples.jsonl"))]
    print(f"== {rid}")
    marks = []
    for r in rows:
        if not marks or marks[-1][0] != r["mark"]:
            marks.append((r["mark"], []))
        marks[-1][1].append(r)
    for m, rs in marks:
        pk = [r.get("coretemp1", 0) for r in rs]
        mhz = sorted(r["cpu_mhz"] for r in rs)
        print(f"  {m:14s} {len(rs):4d}s  cpu max {max(pk):5.1f} med {statistics.median(pk):5.1f} C  "
              f"MHz med {statistics.median(mhz):5.0f} p10 {mhz[len(mhz) // 10]:5.0f}  "
              f"gpu max {max(r.get('gpu_c', 0) for r in rs):3.0f} C  vram max {max(r.get('vram_mib', 0) for r in rs):5.0f}  "
              f"psi max {max(r['psi10'] for r in rs):4.1f}"
              + (f"  pkg throttled {(rs[-1]['thr_pkg_ms'] - rs[0]['thr_pkg_ms']) / 10 / max(len(rs) - 1, 1):3.0f}%"
                 if "thr_pkg_ms" in rs[0] else ""))
