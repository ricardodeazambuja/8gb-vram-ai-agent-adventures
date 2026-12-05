# Showcases: open-ended tasks, no score

pibench's tasks have hidden tests and a pass/fail. A showcase is the other kind: one open prompt
("an animation of a pelican riding a bicycle, in 3D"), the same sandbox, and instead of a score, a record
of how each model went about it and what it built. Showcases live here, not in `bench/tasks/`, so they never
enter the scored benchmark or its numbers.

```bash
PREFLIGHT_ONLY=1 bash bench/run-bench.sh                         # the sandbox must be sealed first
SHOWCASE=pelican-3d MODELS=qwen4 bash bench/run-bench.sh
SHOWCASE=pelican-3d MODELS="qwen4 gemma26b groot" bash bench/run-bench.sh
```

A run that is already done is skipped (delete its folder to run it again). `REPEATS=3` gives three tries per
model, and `TIME_LIMIT` (seconds, default 1800) caps each one.

## What a run does

1. The model gets `prompt-header.md` (the sandbox, work alone, check your work) followed by the showcase's
   `prompt.md`, where `{model}` becomes the model's key. pi runs one-shot (`pi -p --mode json`) in a fresh
   pibench container: `/work` is the only folder it sees, there's no root, 4 GB RAM / 4 CPUs, and the internet
   is open but the LAN and the host are not (`bench/firewall.sh`).
2. If the server has a vision projector, which is now the default, pi is told the model takes images, so it can
   look at its own screenshots. The scored tasks stay text-only.
3. When pi stops, a second fresh container (same limits and network, so CDN scripts load) serves `/work`
   read-only, opens the entry page (`index.html`, else the first `.html`) in headless Chromium with software
   WebGL, and saves screenshots at 1, 3 and 6 s, an 8 s video, and the page's errors (`capture.py`).
4. `report.py` writes the run's `steps.md` and the showcase's gallery page.

## What you get, in `bench/results/showcase/`

```
pelican-3d.md                      the gallery: one row per run, screenshots, video, last words
<model>/pelican-3d/r1/
  steps.md                         prompt, then every thinking block, tool call and result, in order
  pi.jsonl                         pi's raw event stream (everything; steps.md is made from it)
  work/                            the files it left
  capture/                         shot-1s.png shot-3s.png shot-6s.png video.webm capture.json capture.log
  score.json                       time, output tokens, turns, tool calls, API errors (no tests: 0/0)
```

`pi.jsonl` is written as pi goes, so a run that crashes or times out still has everything up to that point.
The one exception is the message that was being generated at that moment.

## Adding a showcase

Make `bench/showcase/<name>/prompt.md`, plus `files/` if the model should start from something (copied into
`/work`). The capture step assumes the result is a web page. For anything else, the steps and `work/` are still
saved.
