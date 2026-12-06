#!/usr/bin/env python3
"""Does a model's long output stay clean? Run by bench/quickcheck/buildcompare.sh against the server on :8080.

    python3 bench/quickcheck/leakcheck.py [--port 8080] [--repeats 2] [--no-tools]

A model can pass a short check and still fall apart once a reply gets long (Gemma 4 26B on 2026-12-05:
`<|channel>thought` over and over, inside the thinking and inside a tool call's arguments). This sends
long-thinking prompts and one big tool call (a ~200-line page through a `write` tool), then flags:
  * chat-template tokens leaking into the reasoning, the answer or the tool arguments
  * a loop (a 60-character stretch of the reply's last third repeated 6+ times there)
  * an HTTP error from the server (llama.cpp's parser gives up on a broken tool call with a 500)
Prints one line per request and a final `== leakcheck: N/M clean` line.
"""
import argparse, json, os, re, time, urllib.error, urllib.request

# A real pi request (system prompt + its 4 tools), captured by bench/gemma12-probe; the question is the one
# that broke Gemma in a pi chat on 2026-12-05.
PI_REQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gemma12-probe", "capture", "agentic12", "0001-req.json")
PI_ASK = "can you read images? What else can you do? Tell me in detail."

LEAKS = ["<|channel>", "<channel|>", "<|im_start|>", "<|im_end|>", "<|turn>", "<turn|>", "<start_of_turn>",
         "<end_of_turn>", "<|eot_id|>", "<|start_header_id|>", "<|endoftext|>", "[TOOL_CALLS]", "<|tool_call>",
         "<tool_call|>", "<|\"|>", "<think>", "</think>"]
PROMPTS = [
    "What is 17*23? Think it through step by step, then check your answer a second way.",
    "Explain how a bicycle stays upright while moving. Be thorough: cover gyroscopic effects, trail and steering.",
    "Plan a 3D scene in three.js of a pelican riding a bicycle: list every mesh, its geometry, size, position, "
    "material and how it animates. Be detailed.",
    "Write a Python function that merges overlapping intervals, with docstring and three test cases. Explain it.",
]
WRITE_TOOL = {"type": "function", "function": {
    "name": "write", "description": "Write a file to disk.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]}}}
TOOL_PROMPT = ("Create index.html: a complete three.js scene (load three from a CDN with an import map) of a "
               "pelican riding a bicycle, with ground, lights, a following camera and an animation loop; about 200 "
               "lines. Use the write tool to save it. Do not explain, just call the tool.")


def loop(text):
    """(count, chunk): the 60-character stretch of the last third that repeats most within that last third.
    A model stuck in a loop repeats long stretches at the end; normal code repeats only short lines."""
    tail = text[len(text) * 2 // 3:]
    best = (0, "")
    for i in range(0, max(0, len(tail) - 60), 30):
        chunk = tail[i:i + 60]
        if chunk.strip():
            best = max(best, (tail.count(chunk), chunk))
    return best


def ask(port, messages, tools=None, max_tokens=4000):
    body = {"messages": messages, "max_tokens": max_tokens}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}", "s": time.time() - t}
    except Exception as e:  # noqa: BLE001 — a timeout or a dropped connection is a result here too
        return {"error": f"{type(e).__name__}: {e}"[:200], "s": time.time() - t}
    m = r["choices"][0]["message"]
    args = " ".join((c.get("function") or {}).get("arguments") or "" for c in m.get("tool_calls") or [])
    return {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "", "args": args,
            "calls": len(m.get("tool_calls") or []), "finish": r["choices"][0].get("finish_reason"),
            "tokens": r["usage"]["completion_tokens"], "s": time.time() - t}


def judge(label, r):
    if "error" in r:
        print(f"  BAD  {label}: {r['error']} ({r['s']:.0f}s)")
        return False
    problems = []
    for part in ("reasoning", "content", "args"):
        found = sorted({tok for tok in LEAKS if tok in r[part]})
        # <think> in the reasoning is the model's own tag when the server keeps it; only flag it elsewhere.
        if part == "reasoning":
            found = [t for t in found if t not in ("<think>", "</think>")]
        if found:
            problems.append(f"{part} has {' '.join(found)}")
    rep, chunk = max(loop(r["reasoning"]), loop(r["content"]), loop(r["args"]))
    if rep >= 6:
        problems.append(f"looping: {rep}x in its last third: {chunk.strip()[:60]!r}")
    tag = "BAD " if problems else "ok  "
    extra = f", {r['calls']} tool call(s), {len(r['args'])} chars of args" if label.startswith("tool") else ""
    print(f"  {tag} {label}: {r['tokens']} tokens, finish={r['finish']}{extra} ({r['s']:.0f}s)"
          + (f" — {'; '.join(problems)}" if problems else ""))
    if problems:
        sample = re.sub(r"\s+", " ", (r["reasoning"] + " | " + r["content"] + " | " + r["args"]))
        idx = min([sample.find(t) for t in LEAKS if t in sample] or [0])
        print(f"       …{sample[max(0, idx - 80):idx + 160]}…")
    return not problems


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--quick", action="store_true",
                help="for bisecting: the short prompt 3 times, the tool call 3 times, the pi chat 2 times (~6 min)")
ap.add_argument("--no-tools", action="store_true", help="skip the tool call (models without OpenAI tool calls)")
ap.add_argument("--tool-only", type=int, metavar="N",
                help="only the tool call (the write-a-big-file one), N times: to count how often a model loops on it")
a = ap.parse_args()
clean = total = 0
if a.tool_only:
    for rep in range(a.tool_only):
        total += 1
        clean += judge(f"tool call try {rep + 1}",
                       ask(a.port, [{"role": "system", "content": "You are a helpful coding assistant."},
                                    {"role": "user", "content": TOOL_PROMPT}], [WRITE_TOOL], 8000))
    print(f"== leakcheck: {clean}/{total} clean")
    raise SystemExit
if a.quick:  # Gemma on a bad build fails ~40% of these each (2026-12-05), so 8 clean ones mean a good build
    PROMPTS[:] = PROMPTS[:1]
    a.repeats = 3
system = {"role": "system", "content": "You are a helpful coding assistant."}
for rep in range(a.repeats):
    for i, p in enumerate(PROMPTS):
        total += 1
        clean += judge(f"prompt {i + 1} try {rep + 1}", ask(a.port, [system, {"role": "user", "content": p}]))
    if not a.no_tools:
        total += 1
        clean += judge(f"tool call try {rep + 1}",
                       ask(a.port, [system, {"role": "user", "content": TOOL_PROMPT}], [WRITE_TOOL], 8000))
    if not a.no_tools and os.path.exists(PI_REQ) and not (a.quick and rep == 2):
        pr = json.load(open(PI_REQ))
        total += 1
        clean += judge(f"pi chat try {rep + 1}", ask(a.port, [pr["messages"][0], {"role": "user", "content": PI_ASK}],
                                                       pr.get("tools")))
print(f"== leakcheck: {clean}/{total} clean")
