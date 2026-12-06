# ✅ Quick check: does every model still work?

```bash
bash bench/quickcheck/run.sh                 # every model in scripts/llm list, about an hour
bash bench/quickcheck/run.sh gemma flint     # just these
```

Each model starts through `scripts/llm <name> serve`, the way you would start it (expert cache, projector and all).
Then `check.py` runs three short tests against it:

| Test | Passes when |
|---|---|
| chat | it answers "what is the capital of France?" with Paris, and no chat-template tokens show up in the reply |
| tool + reply | offered pi-style `read` and `bash` tools and asked for the first line of `notes.txt`, it calls a tool with valid JSON naming the file; given the content (a one-file filesystem, up to 4 tool calls), it answers with it |
| image | only when the server loaded a projector: it reads the part number off the vision probe's CAD drawing |

**Long replies.** [`leakcheck.py`](leakcheck.py) asks for long thinking, a ~200-line file through a `write` tool and a
chat with pi's real system prompt and tools, and flags template tokens and loops. Short tests miss breakage that
starts a thousand tokens in ([what that cost us](../../docs/llama-cpp-builds.md)), so run it after any build change:
[`buildcompare.sh`](buildcompare.sh) runs check.py and leakcheck.py on the same models with two builds
(`BUILDS="../llama.cpp ../llama.cpp-new"`, `QUICK=1` for 8 replies instead of 12–18). The launchers take each build
from `ADV_LLAMA`, so the default build stays untouched. [`bisect-step.sh`](bisect-step.sh) is one `git bisect run` step.

The helpers run their [smoke tests](../smoke/README.md). LFM3-Audio is only started. VibeThinker has no OpenAI tool
calls (pi reaches it through a shim), so it gets only the chat test. Use the quick check after a build or launcher
change. For speed and code quality there are [`recheck/`](../recheck/README.md) and pibench.

## 2026-12-06: long replies on the top agent models (`results/2026-12-06-top-leak/`)

`leakcheck.py --quick` (8 long requests each) on the default build `d83966aea`, Qwen4 on its own build: Flint,
Bolt, Qwen3.6, Qwen4, Qwen3.8 distill, LFM2.5, Ornith and Bonsai 2 **8/8 clean**. Gemma and ThinkingCap were
8/8 on the same build just before (`results/2026-12-06-adventures-leak/`). Groot 7/8: once, asked to write a
three.js scene with the write tool, it wrote some code and then repeated a `// -----` comment line until the
8000-token cap. **That's the model, not the build** (`groot-toolcall-ab.txt`, `leakcheck.py --tool-only 8`): the
current build 8/8, the pre-merge build `84137489b`, from before upstream's `kv_rows`, 7/8 with the same loop. So
about 1 in 10 on this prompt either way.

## 2026-12-06 (`results/2026-12-06/`): the fixed build

On fork commit `7f25ef208` (the 2026-11-08 sync plus the kv_rows fix, [llama-cpp-builds.md](../../docs/llama-cpp-builds.md)),
before it became the default: every model passes everything it is offered, LFM2.5-VL-450M's reply aside (as below).
Flint's tool reply was clean this time. Its stray `</think>` is rare: 1 in about 17 tries over two days. Gemma 4 26B and
ThinkingCap: 18/18 long replies clean each (`results/2026-12-05-builds/llama.cpp-fix/`).

## 2026-12-05 (`results/2026-12-05/`)

The default build (fork `adventures-sync-2026-11-08`, since merged into `adventures` with the same code); Qwen4 on `adventures-sync-2026-12-04`. The vision projector
now loads by default.

| | Models |
|---|---|
| all tests pass | groot, gemma, qwen36, qwen4, bonsai2, distill, ornith, thinkingcap, bolt, qwen3vl, lfm3vl (with image); lfm25, spark, dory, lfm3, e4b, twil (text only); vibe3b, vibe15 (chat) |
| **Flint: reply** | after a tool result the visible answer has a stray `</think>` and a second copy of the answer (`…Tuesdays.**</think>The first line…`): thinking and answer are not split on the turn after a tool call. Not fixed yet |
| LFM2.5-VL-450M: reply | calls the tool, then says it has no tools. It's the 450M model kept for fine-tuning experiments; not a regression |
| helpers | LocateAnything 15/15, EmbeddingGemma 2 5/6 (as before), d1 and Clef-Flash 12/12 and 4/4 |

The first run fed `ls` the file's contents and failed any model that made a second tool call. Gemma checks with
`ls` before it reads, so it failed. The tool step now plays a one-file filesystem, and Gemma, Flint, LFM2.5-VL and
LFM3 were run again with it; their files are from that run.

What this check did not catch: Gemma 4 26B and ThinkingCap sometimes fell into `<|channel>thought` loops in long
replies (a bug in our fork's CUDA code, fixed on 2026-12-06; leakcheck.py catches it). That happened in the [pelican showcase](../showcase/README.md), in a pi chat, and once in six long API
replies, with or without the projector. Short replies like these pass.
