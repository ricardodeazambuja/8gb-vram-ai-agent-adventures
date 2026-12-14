#!/usr/bin/env python3
"""Run the 12-item vision probe on Qwen4 Stage 3 (C2 + MTMD_ONDEMAND=1 GPU ViT) with VRAM/RSS tracking."""
import json
import os
import statistics
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(REPO, "bench/vision"))
import run_vision as rv  # noqa: E402

OUT_DIR = os.path.join(REPO, "bench/qwen4-speed/raw/vision-stage3-ondemand")
os.makedirs(OUT_DIR, exist_ok=True)


def vram_used_free():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    u, f = [int(x.strip()) for x in out.split(",")]
    return u, f


def srv_rss_mib():
    try:
        out = subprocess.check_output(["pgrep", "-f", "llama-server"], text=True).strip().splitlines()
        if not out:
            return 0
        for ln in open(f"/proc/{out[-1]}/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) // 1024
    except Exception:
        pass
    return 0


def main():
    todo = [it for it in rv.ITEMS if not os.path.exists(os.path.join(OUT_DIR, it["id"] + ".json"))]
    vram_post = []
    if todo:
        u0, f0 = vram_used_free()
        print(f"[{time.strftime('%H:%M:%S')}] starting qwen4-llm (Stage 3 C2 + MTMD_ONDEMAND=1 GPU ViT; pre-start VRAM={u0} used / {f0} free)", flush=True)
        proc = rv.start("qwen4-llm")
        try:
            u1, f1 = vram_used_free()
            print(f"[{time.strftime('%H:%M:%S')}] startup idle: VRAM={u1} MiB used / {f1} MiB free (+{u1-u0} MiB), RSS={srv_rss_mib()} MiB", flush=True)
            for item in todo:
                try:
                    d = rv.ask(item)
                except Exception as e:  # noqa: BLE001
                    d = {"error": str(e), "_wall_s": rv.TIMEOUT}
                json.dump(d, open(os.path.join(OUT_DIR, item["id"] + ".json"), "w"), indent=1)
                c = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
                tim = d.get("timings") or {}
                u, f = vram_used_free()
                rss = srv_rss_mib()
                vram_post.append(u)
                print(
                    f"[{time.strftime('%H:%M:%S')}]   {item['id']:19s}: {d.get('_wall_s'):5.1f} s "
                    f"(p_ms={tim.get('prompt_ms', 0):6.0f}, gen={tim.get('predicted_per_second', 0):4.1f} t/s), "
                    f"{(d.get('usage') or {}).get('completion_tokens', 0):3d} tok, "
                    f"{'json' if rv.parse_json(c) is not None else 'NO JSON'} | post VRAM={u} MiB (free {f}), RSS={rss} MiB",
                    flush=True,
                )
        finally:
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
        })
    json.dump(res, open(os.path.join(OUT_DIR, "scores.json"), "w"), indent=1, default=str)

    cats = ["ocr", "bbox", "understanding", "cad"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    by = {c: [r["score"] for r in res if r["category"] == c] for c in cats}
    best = [r["detail"]["best"]["score"] for r in res if r["category"] == "bbox"]
    seen = [r["detail"]["best"]["score"] if r["category"] == "bbox" else r["score"] for r in res]
    conv = sorted({r["detail"]["best_convention"] for r in res if r["category"] == "bbox"})
    times = sorted(r["wall_s"] or 0 for r in res)
    toks = sorted(r["tokens"] for r in res)
    if vram_post:
        print(f"\nPost-image VRAM across 12 images: min={min(vram_post)} MiB, med={statistics.median(vram_post):.0f} MiB, max={max(vram_post)} MiB")
    print("\n| Model | OCR | Boxes (pixels, as asked) | Boxes (any format) | Understanding | CAD | Overall (any format) | Median time | Median tokens |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| qwen4-stage3-ondemand | {mean(by['ocr']):.0%} | {mean(by['bbox']):.0%} | "
        f"{mean(best):.0%} ({', '.join(conv)}) | {mean(by['understanding']):.0%} | "
        f"{mean(by['cad']):.0%} | **{mean(seen):.0%}** | "
        f"{statistics.median(times):.0f} s | {statistics.median(toks):,.0f} |"
    )


if __name__ == "__main__":
    main()
