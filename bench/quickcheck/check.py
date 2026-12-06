#!/usr/bin/env python3
"""Quick check of the model served on :8080: does it chat, use tools and (if it can) see? Run by run.sh.

    python3 bench/quickcheck/check.py [--port 8080] [--no-tools]

1. chat   a question with a known answer (Paris); the reply must have it and no chat-template tokens
2. tool   pi-style `read` and `bash` tools; asked for a file's first line, it must call a tool with
          JSON arguments naming the file (or `ls` first); then, given the file's content (up to 4 tool calls,
          a one-file filesystem), answer with it (Tuesday)
3. image  only if the server says it has vision (/props modalities): the CAD drawing from the vision
          probe; it must read off the part number (PL-1042)
Prints one line per test and `== quickcheck: chat ok | tool ok | reply ok | image ok`.
"""
import argparse, base64, json, os, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = os.path.join(HERE, "..", "vision", "items", "cad-plate-1.png")
LEAKS = ["<|channel>", "<channel|>", "<|im_start|>", "<|im_end|>", "<|turn>", "<turn|>", "<start_of_turn>",
         "<end_of_turn>", "<|eot_id|>", "<|start_header_id|>", "<|endoftext|>", "[TOOL_CALLS]", "<|tool_call>",
         "<tool_call|>", "<|\"|>", "</think>"]
TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read the contents of a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file"}},
                    "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
SYSTEM = {"role": "system", "content": "You are a coding assistant with tools. Use them when you need to."}

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--no-tools", action="store_true", help="the model has no OpenAI tool calls (VibeThinker)")
ap.add_argument("--max-tokens", type=int, default=4000)
a = ap.parse_args()
BASE = f"http://127.0.0.1:{a.port}"


def post(messages, tools=None):
    body = {"messages": messages, "max_tokens": a.max_tokens}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:160]}", time.time() - t
    except Exception as e:  # noqa: BLE001 — a timeout is a result too
        return None, f"{type(e).__name__}: {e}"[:160], time.time() - t
    return r, None, time.time() - t


def text_of(m):
    return (m.get("reasoning_content") or "") + " " + (m.get("content") or "")


def leaks(s):
    return sorted({t for t in LEAKS if t in s})


def show(s):
    return " ".join(s.split())[:140]


results = {}


def report(name, ok, detail, secs):
    results[name] = "ok" if ok else ("skip" if ok is None else "FAIL")
    print(f"  {results[name]:4} {name:5} ({secs:4.0f}s) {detail}")


# 1. chat
r, err, s = post([SYSTEM, {"role": "user", "content": "What is the capital of France? Answer in one short sentence."}])
if err:
    report("chat", False, err, s)
else:
    m = r["choices"][0]["message"]
    bad = leaks(text_of(m))
    ok = "paris" in (m.get("content") or "").lower() and not bad
    report("chat", ok, f"{r['usage']['completion_tokens']} tokens; " + (f"LEAKS {bad}; " if bad else "")
           + f"said: {show(m.get('content') or '(nothing)')}", s)

# 2. tool call, then the reply from the tool's result
if a.no_tools:
    report("tool", None, "no OpenAI tool calls (pi uses a shim)", 0)
    report("reply", None, "", 0)
else:
    ask = {"role": "user", "content": "What is the first line of the file notes.txt? Use the read tool."}
    r, err, s = post([SYSTEM, ask], TOOLS)
    calls = [] if err else (r["choices"][0]["message"].get("tool_calls") or [])
    if err:
        report("tool", False, err, s)
    elif not calls:
        m = r["choices"][0]["message"]
        report("tool", False, f"no tool call (finish={r['choices'][0].get('finish_reason')}); said: "
               f"{show(text_of(m))}", s)
    else:
        c = calls[0]
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = None
        named = fn.get("name")
        # A first look around (`ls`) is a fine first call too: the reply step plays a one-file filesystem.
        cmd = str(args.get("command", "")) if isinstance(args, dict) else ""
        good = isinstance(args, dict) and (
            (named == "read" and "notes.txt" in str(args.get("path", "")))
            or (named == "bash" and ("notes.txt" in cmd or cmd.split()[:1] == ["ls"])))
        bad = leaks(fn.get("arguments") or "")
        report("tool", good and not bad, f"{named}({show(fn.get('arguments') or '')})" + (f" LEAKS {bad}" if bad else ""),
               s)
        if good:
            # Play a one-file filesystem for up to 4 tool calls (a model may `ls` before it reads), then
            # expect the answer. Every message is checked for template tokens.
            msgs, m2, secs, err2, bad2, rounds = [SYSTEM, ask], r["choices"][0]["message"], s, None, [], 0
            while m2.get("tool_calls") and rounds < 4:
                rounds += 1
                msgs.append({"role": "assistant", "content": m2.get("content") or "", "tool_calls": m2["tool_calls"]})
                for call in m2["tool_calls"]:
                    f = call.get("function") or {}
                    cmd = f.get("arguments") or ""
                    out = "notes.txt" if f.get("name") == "bash" and "ls" in cmd and "cat" not in cmd \
                        else "Pelicans ride bicycles on Tuesdays.\nThe second line is not needed."
                    msgs.append({"role": "tool", "tool_call_id": call.get("id") or f"call_{rounds}", "content": out})
                r2, err2, s2 = post(msgs, TOOLS)
                secs += s2
                if err2:
                    break
                m2 = r2["choices"][0]["message"]
                bad2 += leaks(text_of(m2))
            if err2:
                report("reply", False, err2, secs)
            else:
                ok2 = "tuesday" in (m2.get("content") or "").lower() and not bad2 and not m2.get("tool_calls")
                report("reply", ok2, f"after {rounds} tool result(s); " + (f"LEAKS {sorted(set(bad2))}; " if bad2 else "")
                       + f"said: {show(m2.get('content') or '')}"
                       + (" (still calling tools)" if m2.get("tool_calls") else ""), secs)
        else:
            report("reply", None, "no valid tool call to answer", 0)

# 3. image, if the server has a projector
try:
    props = json.load(urllib.request.urlopen(BASE + "/props", timeout=30))
    vision = bool((props.get("modalities") or {}).get("vision"))
except Exception:  # noqa: BLE001
    vision = False
if not vision:
    report("image", None, "no projector loaded", 0)
else:
    b64 = base64.b64encode(open(IMAGE, "rb").read()).decode()
    msg = {"role": "user", "content": [
        {"type": "text", "text": "What is the part number written on this engineering drawing? Reply with just it."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}
    r, err, s = post([msg])
    if err:
        report("image", False, err, s)
    else:
        m = r["choices"][0]["message"]
        ok = "pl-1042" in (m.get("content") or "").lower().replace(" ", "")
        report("image", ok, f"said: {show(m.get('content') or '(nothing)')}", s)

print("== quickcheck: " + " | ".join(f"{k} {v}" for k, v in results.items()))
