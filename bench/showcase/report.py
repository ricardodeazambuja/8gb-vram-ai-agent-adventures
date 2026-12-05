#!/usr/bin/env python3
"""Turn showcase runs into something to read: called by run-bench.sh after every run (SHOWCASE=...).

    python3 bench/showcase/report.py RAW_DIR

For every run folder RAW_DIR/<model>/<showcase>/r<N>/ with a pi.jsonl it writes steps.md: the
prompt, then each assistant message's thinking, text and tool calls, and each tool result, in order.
For every showcase it writes RAW_DIR/<showcase>.md: one row per run (time, tokens, tool calls, errors,
what the page logged) with the screenshots, the video and the steps.
Only message_end events are read: pi's json mode repeats content in start/update events.
"""
import glob
import json
import os
import sys

RAW = os.path.abspath(sys.argv[1])
CLIP = 4000  # characters kept of each tool result or argument in steps.md


def fence(text):
    text = text if len(text) <= CLIP else text[:CLIP] + f"\n… ({len(text) - CLIP} more characters)"
    return "````\n" + text.replace("````", "` ` ` `") + "\n````\n"


def steps(run):
    lines, final = [], ""
    for raw in open(os.path.join(run, "pi.jsonl"), encoding="utf-8", errors="replace"):
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if ev.get("type") != "message_end":
            continue
        m = ev.get("message") or {}
        role = m.get("role")
        for c in m.get("content") or []:
            if not isinstance(c, dict):
                continue
            t = c.get("type")
            if role == "user" and t == "text":
                lines += ["## Prompt\n", fence(c["text"])]
            elif role == "assistant" and t == "thinking" and c.get("thinking", "").strip():
                lines += ["### Thinking\n", fence(c["thinking"].strip())]
            elif role == "assistant" and t == "text" and c.get("text", "").strip():
                lines += ["### Says\n", c["text"].strip() + "\n"]
                final = c["text"].strip()
            elif role == "assistant" and t == "toolCall":
                a = c.get("arguments") or {}
                body = a.get("command") if isinstance(a, dict) and "command" in a else json.dumps(a, indent=1)
                lines += [f"### Tool call: `{c.get('name')}`\n", fence(str(body))]
            elif role == "toolResult" and t == "text":
                lines += ["Result:\n", fence(c.get("text", ""))]
            elif role == "toolResult" and t == "image":
                lines += ["Result: an image (the model looked at it)\n"]
        if role == "assistant" and m.get("stopReason") == "error":
            lines += [f"**API error:** {m.get('errorMessage', '')[:500]}\n"]
    open(os.path.join(run, "steps.md"), "w").write("\n".join(lines))
    return final


def rel(path, start):
    return os.path.relpath(path, start)


rows = {}
for run in sorted(glob.glob(os.path.join(RAW, "*", "*", "r*"))):
    if not os.path.exists(os.path.join(run, "pi.jsonl")) or run.endswith(".invalid"):
        continue
    key, show, rep = run.split(os.sep)[-3:]
    final = steps(run)
    s = json.load(open(os.path.join(run, "score.json"))) if os.path.exists(os.path.join(run, "score.json")) else {}
    cap_dir = os.path.join(run, "capture")
    cap = json.load(open(os.path.join(cap_dir, "capture.json"))) if os.path.exists(os.path.join(cap_dir, "capture.json")) else {}
    rows.setdefault(show, []).append((key, rep, run, s, cap, final))

for show, runs in rows.items():
    out = [f"# Showcase: {show}\n", f"Prompt: [`bench/showcase/{show}/prompt.md`](../../showcase/{show}/prompt.md). "
           "One row per run; `steps.md` holds the thinking, every tool call and every result.\n"]
    out += ["| model | run | time | output tokens | tool calls | API errors | page | console / page errors |",
            "|---|---|---|---|---|---|---|---|"]
    for key, rep, run, s, cap, final in runs:
        errs = len(cap.get("console_errors", [])) + len(cap.get("page_errors", []))
        page = f"`{cap['entry']}`" if cap.get("entry") else "none"
        out.append(f"| {key} | [{rep}]({rel(run, RAW)}/steps.md) | {s.get('wall_s', '?')} s"
                   f"{' (timed out)' if s.get('timed_out') else ''} | {s.get('output_tokens', '?')} | "
                   f"{s.get('tool_calls', '?')} | {s.get('api_errors', '?')} | {page} | {errs if cap else '?'} |")
    for key, rep, run, s, cap, final in runs:
        out += [f"\n## {key} {rep}\n"]
        shots = [f"![{t}]({rel(run, RAW)}/capture/shot-{t}.png)" for t in ("1s", "3s", "6s")
                 if os.path.exists(os.path.join(run, "capture", f"shot-{t}.png"))]
        out += [" ".join(shots) if shots else "_No screenshots: no page was found, or the capture failed._", ""]
        if os.path.exists(os.path.join(run, "capture", "video.webm")):
            out += [f"[Video, first 8 s]({rel(run, RAW)}/capture/video.webm) · "
                    f"[the files it left]({rel(run, RAW)}/work/) · [steps]({rel(run, RAW)}/steps.md)\n"]
        for e in (cap.get("page_errors", []) + cap.get("console_errors", []))[:5]:
            out.append(f"- page: `{e[:200]}`")
        if final:
            out += ["\nIts last words:\n", "> " + final[:1500].replace("\n", "\n> ") + "\n"]
    open(os.path.join(RAW, f"{show}.md"), "w").write("\n".join(out) + "\n")
    print(f"wrote {os.path.join(RAW, show + '.md')} ({len(runs)} runs)")
