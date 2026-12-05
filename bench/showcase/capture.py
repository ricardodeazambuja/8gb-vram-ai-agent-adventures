#!/usr/bin/env python3
"""Record what a showcase run built: run inside the pibench image by run-bench.sh (SHOWCASE=...).

    python3 capture.py /work /out

It serves /work over HTTP (ES modules don't load from file://), opens the entry page in headless
Chromium with software WebGL, and writes to /out:
    shot-1s.png, shot-3s.png, shot-6s.png   screenshots after 1, 3 and 6 seconds
    video.webm                              the first ~8 seconds
    capture.json                            entry page, console errors, page errors, failed requests
The container is on the pibench network, so a page that loads three.js from a CDN still renders.
"""
import functools
import http.server
import json
import os
import shutil
import sys
import threading
import time

from playwright.sync_api import sync_playwright

work, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
info = {"entry": None, "console_errors": [], "page_errors": [], "failed_requests": []}


def entry_page():
    """index.html if there is one (top level first), else the first .html file."""
    found = []
    for root, dirs, files in os.walk(work):
        dirs[:] = sorted(d for d in dirs if d not in ("node_modules", ".git"))
        for f in sorted(files):
            if f.endswith((".html", ".htm")):
                rel = os.path.relpath(os.path.join(root, f), work)
                found.append((f != "index.html", rel.count(os.sep), rel))
    return min(found)[2] if found else None


info["entry"] = entry_page()
if info["entry"] is None:
    info["note"] = "no .html file in the work folder"
    json.dump(info, open(os.path.join(out, "capture.json"), "w"), indent=1)
    sys.exit(0)

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


handler = functools.partial(Quiet, directory=work)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/{info['entry']}"

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                      "--ignore-gpu-blocklist"])
    ctx = browser.new_context(viewport={"width": 960, "height": 540},
                              record_video_dir=os.path.join(out, "_video"),
                              record_video_size={"width": 960, "height": 540})
    page = ctx.new_page()
    page.on("console", lambda m: m.type == "error" and info["console_errors"].append(m.text[:500]))
    page.on("pageerror", lambda e: info["page_errors"].append(str(e)[:500]))
    page.on("requestfailed", lambda r: info["failed_requests"].append(f"{r.url[:200]} {r.failure}"))
    t0 = time.time()
    try:
        page.goto(url, wait_until="load", timeout=60000)
    except Exception as e:  # keep going: a slow CDN still leaves something to look at
        info["page_errors"].append(f"goto: {e}"[:500])
    for t in (1, 3, 6):
        page.wait_for_timeout(max(0, int((t0 + t - time.time()) * 1000)))
        page.screenshot(path=os.path.join(out, f"shot-{t}s.png"))
    page.wait_for_timeout(max(0, int((t0 + 8 - time.time()) * 1000)))
    video = page.video.path() if page.video else None
    ctx.close()
    browser.close()
if video and os.path.exists(video):
    shutil.move(video, os.path.join(out, "video.webm"))
shutil.rmtree(os.path.join(out, "_video"), ignore_errors=True)
json.dump(info, open(os.path.join(out, "capture.json"), "w"), indent=1)
print(f"captured {info['entry']}: {len(info['console_errors'])} console errors, {len(info['page_errors'])} page errors")
