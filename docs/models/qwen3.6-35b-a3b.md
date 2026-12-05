# 🧭 Qwen3.6-35B-A3B — the baseline everyone else gets measured against

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 17.7 GB (`UD-IQ4_XS`) + 0.9 GB vision projector |
> | Where it lives | every expert in RAM with a 2900 MiB VRAM cache of the recently used ones, everything else on the GPU (`scripts/llm`); `--static`: experts of 32 of 40 layers in RAM (7.6 GB VRAM) |
> | Context | **128K** |
> | Generation | **39.4 tok/s** with `scripts/llm` (expert cache; ~9% less next to a busy daytime desktop); 22.8–24.9 with `--static` |
> | Prompt processing | 221 tok/s (15.6K-token prompt) |
> | [pibench](../pibench.md) | 16/18 solved (96% of hidden tests) |
> | [Vision probe](../vision-probe.md) | 100% overall |
> | [Security audit](../security.md) | clean |
> | Launch | `scripts/llm qwen36` |

## What is it?

Qwen3.6-35B-A3B is the first open-weight Qwen3.6 model from Alibaba's Qwen team. It is a
**Mixture-of-Experts** model: 35B parameters in total, but only about **3B are active per
token**. It has 40 layers, 256 experts per layer (8 routed plus 1 shared per token), a vision
encoder, and a native context of 262,144 tokens.

The clever bit is the layout: three out of every four layers are **Gated DeltaNet** (a form of
linear attention with a fixed-size state and no KV cache), and only one in four uses full
attention. Fewer layers that remember every token means a small KV cache, which is exactly
what an 8 GB card wants to hear.

It is the **baseline** on the [scoreboard](../scoreboard.md): a strong, well-documented coder
that fits 128K here, so every other model gets compared to it.

## How does it fit in 8 GB?

The file is 17.7 GB, which is a polite way of saying "not on your GPU". But only a handful of
experts run for each token, so the expert weights can sit in system RAM while the GPU keeps
the attention layers, the shared parts and the KV cache. `NCMOE=32` keeps the experts of 32
of the 40 layers in RAM and puts the other 8 on the GPU, for 7.6 GB of VRAM. Because only 10
of the 40 layers keep a KV cache (2 KV heads × 256), 128K of context at q8_0 costs just
1.42 GB. The general idea is explained in [how-it-fits.md](../how-it-fits.md).

**Faster, same VRAM (2026-11-04, the default in `scripts/llm qwen36`):** a 2900 MiB GPU cache of the recently used
experts instead of fixed layers: **39.4 vs 24.9 tok/s** decode, and in a full pibench batch 17/18 solved, median run
2.6 vs 3.4 min. `scripts/llm qwen36 --static` gives the per-layer split above. Method, numbers and the build it needs:
[how-it-fits §12](../how-it-fits.md#12-let-a-cache-pick-the-experts-the-default-for-the-big-moes).

## Install & run

You need the basics from [getting-started.md](../getting-started.md) first (mamba, an NVIDIA
driver, pi) and our llama.cpp, built once. Then:

```bash
# 1. A small env with the Hugging Face CLI (the download script insists the `hf` CLI
#    lives in this env, not just somewhere on your PATH)
mamba create -y -n llamacpp -c conda-forge huggingface_hub

# 2. Download + sha256-check the model and its vision projector (~18.6 GB)
bash scripts/download-models.sh qwen36
bash utils/audit-gguf.sh models/qwen36-35b-a3b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf   # then audit it (and the mmproj)

# 3. Server + pi in one go (expert cache on; add --static for the per-layer split)
scripts/llm qwen36

# images work out of the box (the projector loads on the CPU); text only:
scripts/llm qwen36 --no-image

# One-shot question, leaves the server up
scripts/llm qwen36 -p "explain @README.md"

# Done for the day
scripts/llm stop
```

Prefer your own client? `scripts/llm qwen36 serve` starts just the server, an
OpenAI-compatible API on `http://127.0.0.1:8080/v1`. (The building block: `QMODEL=qwen36 bash scripts/run-qwen.sh`;
every knob in [Knobs](#knobs) below still applies, e.g. `CTX=65536 scripts/llm qwen36`.)

## Official numbers

From [Qwen's own model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), same harness for
both columns:

| | Gemma4-26B-A4B | **Qwen3.6-35B-A3B** |
|---|---:|---:|
| SWE-bench Verified | 17.4 | **73.4** |
| SWE-bench Pro | 13.8 | **49.5** |
| Terminal-Bench 2.0 | 34.2 | **51.5** |
| MCPMark | 14.2 | **37.0** |
| LiveCodeBench v6 | 77.1 | **80.4** |
| GPQA (Qwen's card) | 82.3 | **86.0** |
| τ³-bench | 59.0 | **67.2** |

Caveats, because there are always caveats: these are Qwen's numbers, run with Qwen's agent
scaffold at 200K context, on the full-precision model. On Terminal-Bench 2.1, other vendors
put it at 43 ([NVIDIA's Dory table](dory1.0-4b.md#official-numbers); 44.38 in [its Bolt table](nemotron-bolt-74b.md#official-numbers)) and 44.9 ([Recursive's chart](flint.md#official-numbers)). And Gemma 4 26B scores 57.4 on
SWE-bench Verified in that same Dory table, so harnesses matter a lot.

## Our numbers

Measured on the RTX 2070 Max-Q (8 GB) with 32 GB RAM, q8_0 KV, flash attention on, sampling
from the card (temp 0.6, top-p 0.95, top-k 20). Single runs; this laptop's run-to-run noise is
about ±13%.

| Config | VRAM | Generation | Prompt (15.6K tokens) | Tool call |
|---|---:|---:|---:|---|
| `--cpu-moe` (all experts in RAM), 128K | 4.5 GB | 15.7 tok/s ¹ | — | ✓ |
| `NCMOE=32`, 128K (`--static`) | 7.6 GB | 22.8 tok/s | 221 tok/s | ✓ |
| **`MOE_CACHE=auto` (2900 MiB), 128K (default)** | **same as `NCMOE=32`** | **39.4 tok/s** ² | unchanged ² | ✓ |

¹ measured while a 50 GB download was hogging the machine.
² A/B/A against `NCMOE=32` at 24.9 tok/s, light desktop ([how-it-fits §12](../how-it-fits.md#12-let-a-cache-pick-the-experts-the-default-for-the-big-moes)).
Next to a ~1.7 GB daytime desktop the launcher shrinks the cache to ~1580 MiB: 38.7 → 35.3 tok/s (−9%), still
+62% over static offload at that VRAM ([step 16](../../bench/moe-cache/README.md)).

**Code check** (`merge_intervals`, tested against 500 random inputs): correct, 0/500 wrong,
but it took **3,558 tokens** to get there, and one of its own five doctests had a wrong
expected value. It thinks. A lot.

**[pibench](../pibench.md):** 16/18 solved, 96% of hidden tests passed, median 3.4 min per
run, median 3,480 output tokens. Both misses are described below.

**[Vision probe](../vision-probe.md):** 100% overall: perfect OCR, perfect understanding and
CAD reading, and boxes that land right on target, just not in the format you asked for (7% in
pixels as requested, 100% in its own 0–1000 format). Median 43 s per image, most of it the
projector chewing on the CPU.

## How it behaves

- **Fast and direct.** About 14 tool calls and 3.8K output tokens per pibench run on average (median 3.5K), fewer than
  Flint. On code tasks it reads, edits, writes tests, runs pytest, done.
- **Writes scrapers from memory.** On the JavaScript quotes page it never looked at the HTML,
  guessed the author selector (`span.small.text` instead of `small.author`), and every author
  came out as an empty string. Its check confirmed there were 30 items with the right keys,
  which there were, and it declared victory after 74 seconds. Confident and shallow.
- **Fixes what you report, not always what's hiding.** In one of three bug-fix runs it fixed
  both reported bugs and missed the hidden one (leftover text after the last unit).
- **Touches things you didn't ask it to.** Once it overwrote the provided `sample.txt` with its
  own text before testing. Harmless here; in a real repo, an unrequested change.
- **The rest was clean:** rounds 2 and 3 had only that one bug-fix miss.

## Gotchas

- It thinks for a long time. Short `max_tokens` limits end in `finish=length` with no answer.
- With `--static`, `NCMOE=32` leaves only ~0.5 GB of VRAM headroom. If your desktop is greedy, use `NCMOE=34`.
  (The cache adapts by itself: it shrinks if the desktop uses more than ~380 MiB at launch.)
- Box coordinates come back as `bbox_2d` on a 0–1000 grid, whatever you ask for. Convert.
- "Killed" right after a clean load is the host-RAM OOM killer, not VRAM. See
  [troubleshooting.md](../troubleshooting.md).

## Knobs

All are env vars for `scripts/llm qwen36` / `scripts/run-qwen.sh` (`-h` lists everything).

| Knob | Default | What it does |
|---|---|---|
| `NCMOE` | 32 | with `--static`: layers whose experts stay in RAM; lower = faster, more VRAM; empty = all in RAM (~4.5 GB VRAM) |
| `MOE_CACHE` | auto in `scripts/llm` (off with `--static` or in `run-qwen.sh` alone) | VRAM cache of the experts instead of `NCMOE`'s fixed layers |
| `CTX` | 131072 | context window |
| `KVQUANT` | q8_0 | KV cache type |
| `TEMP` / `TOP_P` / `TOP_K` | 0.6 / 0.95 / 20 | sampling, from the card |
| `--no-image` | projector on | skip the vision projector (text only) |
| `MMPROJ_GPU` | 0 | 1 = projector on the GPU (needs VRAM you don't really have) |
