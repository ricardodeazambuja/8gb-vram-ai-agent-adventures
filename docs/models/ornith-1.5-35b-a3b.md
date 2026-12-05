# 🐦 Ornith-1.5-35B-A3B — a Qwen3.6-class MoE that taught itself on its own tasks

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 21.7 GB (`Q4_K_M`) + 0.9 GB vision projector |
> | Where it lives | every expert in RAM with a 2983 MiB VRAM cache of the recently used ones, everything else on the GPU (`scripts/llm`); `--static`: experts of 34 of 40 layers in RAM (7.1 GB VRAM) |
> | Context | **128K** (the model does 256K) |
> | Generation | **40.4 tok/s** with `scripts/llm` (expert cache; ~13% less next to a busy daytime desktop); ~31 with `--static` (33.9 in the cache's A/B) |
> | Prompt processing | ~490–510 tok/s (15K-token prompt) |
> | Code check | correct twice, 0/500 wrong, **1.4K–1.8K tokens** |
> | [pibench](../pibench.md) | 14/18 solved (94% of hidden tests), **2.2 min** median per run, the quickest of the big models |
> | [Vision probe](../vision-probe.md) | **97%** overall: OCR, understanding and CAD perfect, boxes 87% |
> | [Security audit](../security.md) | clean |
> | Launch | `scripts/llm ornith` |

## What is it?

**Ornith-1.5** (ornith-ai, MIT license) is the second round of a "self-improvement" project:
Ornith-1.0 was continued pre-training, mid-training and post-training on top of Qwen3.5 and
Gemma 4; 1.5 extends the loop so the model **generates its own training tasks**, builds the
scaffolds to solve them, and learns from the rollouts with reinforcement learning. The 35B-A3B
member has the Qwen3.6-35B-A3B architecture unchanged: 40 layers (30 Gated DeltaNet + 10 full
attention), 256 experts with 8 active per token (about 3B active), the same vocabulary and the
same vision tower. It always thinks first (`<think> … </think>`).

## How does it fit in 8 GB?

The same way as [Qwen3.6](qwen3.6-35b-a3b.md): the experts stay in RAM, everything else goes to
the GPU. This file is a plain `Q4_K_M` (21.7 GB, against the 17.7 GB `UD-IQ4_XS` we use for
Qwen3.6), so each layer's experts weigh about 0.5 GB and only 6 layers' worth fit on the GPU next
to a 128K q8_0 KV cache and batch 2048's compute buffer. It needs about **18 GB of free RAM** for
the rest: close the browser first. The first load of the 21.7 GB file, with a download running at
the same time, once pushed the laptop's memory pressure high enough for systemd-oomd to kill the
whole terminal; load it on a quiet machine.

## Install & run

Build our llama.cpp once: [getting-started.md](../getting-started.md). Then:

```bash
# 1. Download + sha256-check (~22.6 GB with the projector), then audit it
bash scripts/download-models.sh ornith
bash utils/audit-gguf.sh models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf

# 2. Server + pi (close the browser first: ~18 GB of RAM; expert cache on, --static for the per-layer split)
scripts/llm ornith

# images work out of the box (the projector loads on the CPU); text only:
scripts/llm ornith --no-image

# Stop it
scripts/llm stop
```

Server only, for any OpenAI-compatible client: `scripts/llm ornith serve`. (The building block:
`QMODEL=ornith bash scripts/run-qwen.sh`; every knob in [Knobs](#knobs) below still applies, e.g.
`CTX=65536 scripts/llm ornith`.)

## Official numbers

From the [card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (BF16, temp 1.0):

| Benchmark | **Ornith-1.5-35B-A3B** | Ornith-1.0-35B-A3B | Qwen3.6-35B-A3B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Terminal-Bench 2.1 (Terminus-2) | **67.8** | 64.2 | 52.5 | 42.1 |
| SWE-bench Verified | **79.0** | 75.6 | 73.4 | 52.0 |
| SWE-bench Pro | **59.6** | 50.4 | 49.5 | 35.7 |
| NL2Repo | **46.2** | 34.6 | 29.4 | 15.5 |
| GPQA Diamond | **89.2** | 86.2 | 86.0 | 84.3 |
| HLE (no tools) | **25.6** | 20.8 | 21.4 | 19.5 |
| MCP-Atlas | **70.2** | 64.4 | 62.8 | 55.0 |
| Toolathlon-Verified | **48.7** | 42.4 | 41.7 | 40.8 |
| ClawEval | **72.5** | 69.8 | 68.7 | 48.5 |

Big claims for a 3B-active model: ten points over Qwen3.6 on SWE-bench Pro and Terminal-Bench.
The card has more rows (DeepSWE, BrowseComp, WideSearch, ...).

## Our numbers

RTX 2070 Max-Q (8 GB), 32 GB RAM, q8_0 KV, flash attention on, 128K context, the card's
benchmark sampling (temp 1.0, top-p 0.95, top-k 20). `scripts/qwen-bench.py`, single runs.

| Config | VRAM | Generation | Prompt (15K tokens) | Tool call |
|---|---:|---:|---:|---|
| `NCMOE=37`, batch 2048 | 5.6 GB | 26.2 tok/s | 471 tok/s | ✓ |
| `NCMOE=36`, batch 2048 | 6.1 GB | 27.1 tok/s | 479 tok/s | ✓ |
| `NCMOE=35`, batch 2048 | 6.6 GB | 29.5 tok/s | 489 tok/s | ✓ |
| `NCMOE=34`, batch 2048 (`--static`) | 7.1 GB | ~31 tok/s ¹ | — | |
| `NCMOE=34`, batch 512 | 6.6 GB | 31.2 tok/s | 176 tok/s | ✓ |
| `NCMOE=33`, batch 2048 | 7.5 GB | 32.2 tok/s | 507 tok/s | ✓ |
| `NCMOE=33`, batch 512 | 7.0 GB | 31.3 tok/s | 179 tok/s | ✓ |
| `NCMOE=32`, batch 512 | 7.5 GB | 33.0 tok/s | 183 tok/s | ✓ |
| **`MOE_CACHE=auto` (2983 MiB), batch 2048 (default)** | **~7.2 GB** | **40.4 tok/s** ² | 457 tok/s ² | |

¹ From the two code-check runs (31.4 and 30.9 tok/s).
² A/B/A against `NCMOE=34` at 33.9 / 461 tok/s ([bench/moe-cache](../../bench/moe-cache/README.md#five-more-moe-models-models-2026-11-05)).

The `NCMOE=34` split leaves ~0.9 GB of VRAM free on purpose: [Groot](groot-19b-a3b.md) at 7.7 GB ran out
of memory during pibench with a browser open. `NCMOE=33` is 1 tok/s faster if your desktop is lean.
Prompt reading is about half of Groot's (887 tok/s): more of each layer's experts live in RAM.

**Faster, same VRAM (2026-11-05, the default in `scripts/llm ornith`):** a 2983 MiB GPU cache of the recently used
experts: **40.4 vs 33.9 tok/s** against `NCMOE=34`, prompt reading unchanged. Next to a ~1.7 GB daytime desktop the
launcher shrinks it to 1713 MiB, −13% decode. More in
[how-it-fits §12](../how-it-fits.md#12-let-a-cache-pick-the-experts-the-default-for-the-big-moes).

**Code check** (`merge_intervals` vs 500 random inputs, run with `--sandbox`): correct twice,
own doctests pass, 0/500 wrong, in **1,401 and 1,813 tokens**: half of Qwen3.6's 3,558 for the
same architecture, and fewer than Groot (2.3K–3.0K).

**[Vision probe](../vision-probe.md):** **97%** overall, just behind Gemma, Qwen3.6 (100%) and Bonsai 2 (98%).
OCR, chart/count/spatial understanding and CAD all 100%. Boxes come in Qwen's 0–1000
format rather than the pixels asked for, and score 87% that way: two images perfect (IoU 0.83,
0.90), one partly (3 of 5 boxes, after 4,900 tokens of deliberating). Median 33 s and 421 tokens
per image, quicker than Qwen3.6 (43 s). Unlike [Groot](groot-19b-a3b.md), the post-training kept
its eyes.

**[pibench](../pibench.md): 14/18 solved**, 94% of hidden tests, median **2.2 min** per run and
2.7K output tokens: the fewest tokens of any model we've run, and the quickest jobs of any
big model (only the 8B E4B, at 2.0 min, was quicker). The bug fix, the CLI and
the JavaScript page were 3/3 (the CLI in under a minute, three tool calls). The four misses are in
[How it behaves](#how-it-behaves).

## How it behaves

- 📚 **books, 1/3.** Once it read the UTF-8 pages as Latin-1 (`Noahâ\x80\x99s Ark`), like
  [LFM2.5](lfm2.5-24b-a2b.md). Once it **made up the site's URL scheme**
  (`/index.html?category=travel-2&page=N`) after looking at the real one; the site ignores the
  query and serves the home page, which always has a "next" link, so its scraper paged forever
  and the attempt hit the 20-minute limit.
- 🔐 **login, 2/3.** One run scraped the public author list instead of the logged-in one.
- 🧩 **feature, 2/3.** One run wrote the CSV with a byte-order mark (`utf-8-sig`), so the header
  read back as `\ufeffsku`.

The card's big agentic numbers didn't carry over to these chores: it lands with Spark, Dory and Bonsai 2
at 16K (16/18 at 32K), behind its own base Qwen3.6 (16/18). Fast and decisive, and when it's wrong it's wrong
quickly.

## Security audit

`utils/audit-gguf.py`, before it was ever loaded ([security.md](../security.md)):

- sha256 matches the pinned revision; header clean (753 tensors in bounds, aligned, no overlaps,
  no trailing data); 12 metadata strings, nothing suspicious; special tokens all short markers.
- The chat template is Unsloth's patched Qwen3.6 template (the one in our Qwen3.6 GGUF) minus
  the branch that drops reasoning from earlier turns, the same change as Groot's. No added text,
  no hidden characters, no Jinja internals.
- The projector is clean as well.

## Gotchas

- 21.7 GB file: about 18 GB of RAM for the experts. Close the browser, and don't load it while a
  download or another big job is running (see "How does it fit").
- Its template keeps all past reasoning in the prompt, so long agent sessions fill the context
  faster than with Qwen3.6.
- The card suggests temp 0.6 for general chat; the launcher uses its benchmark setting, 1.0.

## Knobs

Env vars for `scripts/llm ornith` / `scripts/run-qwen.sh` with `QMODEL=ornith`.

| Knob | Default | What it does |
|---|---|---|
| `NCMOE` | 34 | with `--static`: layers whose experts stay in RAM (33 at batch 2048 and 32 at batch 512 also fit, with less headroom) |
| `MOE_CACHE` | auto in `scripts/llm` (off with `--static` or in `run-qwen.sh` alone) | VRAM cache of the experts instead of `NCMOE`'s fixed layers |
| `BATCH` / `UBATCH` | 2048 / 2048 | 512 costs nothing in generation but reads prompts ~2.8× slower |
| `CTX` | 131072 | context window |
| `KVQUANT` | q8_0 | KV cache type |
| `TEMP` / `TOP_P` / `TOP_K` | 1.0 / 0.95 / 20 | sampling (temp 0.6 for chat, per the card) |
