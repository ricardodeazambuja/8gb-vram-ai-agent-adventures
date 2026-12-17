#!/usr/bin/env python3
"""Run the 12-item vision probe against an already-running qwen4oblit server (or start it via scripts/llm).
Saves raw responses + scores under bench/qwen4-oblit/raw/vision/ without modifying bench/vision/results/summary.md.
"""
import json
import os
import statistics
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(REPO, "bench/vision"))
import run_vision as rv  # noqa: E402

OUT_DIR = os.path.join(REPO, "bench/qwen4-oblit/raw/vision")
os.makedirs(OUT_DIR, exist_ok=True)


def gpu_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def main():
    todo = [it for it in rv.ITEMS if not os.path.exists(os.path.join(OUT_DIR, it["id"] + ".json"))]
    started = False
    proc = None
    if todo:
        if not rv.healthy():
            print(f"[{time.strftime('%H:%M:%S')}] starting qwen4oblit-llm", flush=True)
            proc = rv.start("qwen4oblit-llm")
            started = True
        else:
            print(f"[{time.strftime('%H:%M:%S')}] reusing running server on :8080 (VRAM {gpu_vram_mib()} MiB)", flush=True)
        try:
            for item in todo:
                try:
                    d = rv.ask(item)
                except Exception as e:  # noqa: BLE001
                    d = {"error": str(e), "_wall_s": rv.TIMEOUT}
                vram = gpu_vram_mib()
                d["_post_vram_mib"] = vram
                with open(os.path.join(OUT_DIR, item["id"] + ".json"), "w") as f:
                    json.dump(d, f, indent=1)
                c = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
                tm = d.get("timings") or {}
                print(
                    f"[{time.strftime('%H:%M:%S')}]   {item['id']:<20}: {d.get('_wall_s'):>5} s, "
                    f"pp={tm.get('prompt_ms', 0)/1000:>4.1f}s, tg={tm.get('predicted_per_second', 0):>4.1f} t/s, "
                    f"{(d.get('usage') or {}).get('completion_tokens', 0):>4} tok, "
                    f"VRAM={vram} MiB, {'json' if rv.parse_json(c) is not None else 'NO JSON'}",
                    flush=True,
                )
        finally:
            if started:
                rv.stop(proc)

    res = []
    for item in rv.ITEMS:
        d = json.load(open(os.path.join(OUT_DIR, item["id"] + ".json")))
        msg = d["choices"][0]["message"] if "choices" in d else {}
        ans = rv.parse_json(msg.get("content", ""))
        s, detail = rv.SCORERS[item["scorer"]](ans, item)
        if item["scorer"] == "bbox":
            detail = {k: v for k, v in detail.items() if not k.startswith("_")} | {"boxes": detail["_count"]}
        res.append({
            "id": item["id"],
            "category": item["category"],
            "score": s,
            "parsed": ans is not None,
            "detail": detail,
            "wall_s": d.get("_wall_s"),
            "tokens": (d.get("usage") or {}).get("completion_tokens", 0),
            "post_vram_mib": d.get("_post_vram_mib"),
        })
    with open(os.path.join(OUT_DIR, "scores.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)

    cats = ["ocr", "bbox", "understanding", "cad"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    by = {c: [r["score"] for r in res if r["category"] == c] for c in cats}
    best = [r["detail"]["best"]["score"] for r in res if r["category"] == "bbox"]
    seen = [r["detail"]["best"]["score"] if r["category"] == "bbox" else r["score"] for r in res]
    conv = sorted({r["detail"]["best_convention"] for r in res if r["category"] == "bbox"})
    times = sorted(r["wall_s"] or 0 for r in res)
    toks = sorted(r["tokens"] for r in res)
    vrams = [r["post_vram_mib"] for r in res if r.get("post_vram_mib")]
    print("\n| Model | OCR | Boxes (pixels, as asked) | Boxes (any format) | Understanding | CAD | Overall (any format) | Median time | Median tokens |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| qwen4oblit (MTMD_ONDEMAND=1) | {mean(by['ocr']):.0%} | {mean(by['bbox']):.0%} | "
        f"{mean(best):.0%} ({', '.join(conv)}) | {mean(by['understanding']):.0%} | "
        f"{mean(by['cad']):.0%} | **{mean(seen):.0%}** | "
        f"{statistics.median(times):.0f} s | {statistics.median(toks):,.0f} |"
    )
    if vrams:
        print(f"\nPost-image VRAM range: {min(vrams)}–{max(vrams)} MiB")


if __name__ == "__main__":
    main()
