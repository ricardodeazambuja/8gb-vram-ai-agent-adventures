#!/usr/bin/env python3
"""Run the 12-item vision probe on Qwen4 Stage 2.5 defaults without touching bench/vision/results/summary.md."""
import json
import os
import statistics
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(REPO, "bench/vision"))
import run_vision as rv  # noqa: E402

OUT_DIR = os.path.join(REPO, "bench/qwen4-speed/raw/vision-stage2p5")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    todo = [it for it in rv.ITEMS if not os.path.exists(os.path.join(OUT_DIR, it["id"] + ".json"))]
    if todo:
        print(f"[{time.strftime('%H:%M:%S')}] starting qwen4-llm (Stage 2.5)", flush=True)
        proc = rv.start("qwen4-llm")
        try:
            for item in todo:
                try:
                    d = rv.ask(item)
                except Exception as e:  # noqa: BLE001
                    d = {"error": str(e), "_wall_s": rv.TIMEOUT}
                json.dump(d, open(os.path.join(OUT_DIR, item["id"] + ".json"), "w"), indent=1)
                c = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
                print(
                    f"[{time.strftime('%H:%M:%S')}]   {item['id']}: {d.get('_wall_s')} s, "
                    f"{(d.get('usage') or {}).get('completion_tokens', 0)} tok, "
                    f"{'json' if rv.parse_json(c) is not None else 'NO JSON'}",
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
    print("\n| Model | OCR | Boxes (pixels, as asked) | Boxes (any format) | Understanding | CAD | Overall (any format) | Median time | Median tokens |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| qwen4-stage2p5 | {mean(by['ocr']):.0%} | {mean(by['bbox']):.0%} | "
        f"{mean(best):.0%} ({', '.join(conv)}) | {mean(by['understanding']):.0%} | "
        f"{mean(by['cad']):.0%} | **{mean(seen):.0%}** | "
        f"{statistics.median(times):.0f} s | {statistics.median(toks):,.0f} |"
    )


if __name__ == "__main__":
    main()
