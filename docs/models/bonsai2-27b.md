# 🪨 Bonsai 2 27B — a 27B model on a 1.7-bit diet

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 5.95 GB (`PTQ1_0`) + 0.63 GB vision projector |
> | Where it lives | everything on the GPU (7.14 GB used) |
> | Context | **32K** (48K if you can spare the last 0.3 GB of VRAM) |
> | Generation | 38 tok/s (short prompt); 22 tok/s with 28K in context |
> | Prompt processing | 277 tok/s (15K-token prompt) |
> | [pibench](../pibench.md) | **16/18** at 32K (14/18 at 16K, where 13 of 18 runs ran out of context) |
> | [Vision probe](../vision-probe.md) | **98%**, the best at boxes in pixels (as asked) |
> | [Security audit](../security.md) | clean (`PTQ1_0` and `Q2_0` files) |
> | Launch | `scripts/llm bonsai2` |

## What is it?

Ternary-Bonsai-2-27B is PrismML's re-encoding of **Qwen3.8-27B**, Alibaba Qwen's dense 27B model
(Apache-2.0, published 2026-09-16). The architecture is untouched: 64 layers in Qwen's hybrid
layout, where three of every four layers are Gated DeltaNet (linear attention with a fixed-size
state) and only 16 use full attention with a KV cache. A vision tower comes as a separate,
optional `mmproj` file.

What's new is the diet. Every weight is −1, 0 or +1, with one FP16 scale per 128 weights,
stored in a Hadamard-rotated basis: about **1.72 bits per weight**. The same model is ~54 GB at
FP16 and 17.6 GB as a 4-bit `UD-Q4_K_XL`. Bonsai squeezes it into 5.95 GB, and by PrismML's own
numbers keeps 98.2% of the FP16 score doing it.

## How does it fit in 8 GB?

It's dense, so there's no MoE trick of parking experts in RAM: weights, KV cache and compute
buffers all have to fit on the card. The ternary weights make that possible, and a **q8_0** KV
cache leaves room for 32K of context: 7.14 GB in use. 48K also runs (7.70 GB), and 64K doesn't
start. PrismML's own build can't use a q8_0 cache on this card (see Gotchas), and with f16 it
stopped at 16K.

Before Bonsai, the only way to run Qwen3.8-27B here was a 10.4 GB `IQ3_XXS` with half its
layers in system RAM: **2.5 tok/s**. Bonsai does **38 tok/s**, about 15× faster. More on the
general tricks in [How it fits](../how-it-fits.md).

## Install & run

`PTQ1_0` is PrismML's own type, so stock llama.cpp rejects the file. We merged
[PrismML's fork](https://github.com/PrismML-Eng/llama.cpp) (at `5628c733`) into
[ours](https://github.com/ricardodeazambuja/llama.cpp/tree/adventures) (`adventures`, which our default build
contains), so the one build every other model uses runs it too. Build our llama.cpp once: [getting-started.md](../getting-started.md). Then:

```bash
# 1. Download the model + vision projector (~6.6 GB), pinned revision, sha256-checked
bash scripts/download-models.sh bonsai2
bash utils/audit-gguf.sh models/bonsai2-27b/Ternary-Bonsai-2-27B-PTQ1_0.gguf   # then audit it (and the mmproj)

# 2. Serve it and open pi (32K context, thinking level "medium" by default)
scripts/llm bonsai2

# One question, no chat:
scripts/llm bonsai2 -p "explain @README.md" --no-session

# Done? Free the GPU:
scripts/llm stop
```

(The building block: `bash scripts/start_bonsai2.sh`, or `QMODEL=bonsai2 bash scripts/run-qwen.sh` for the
server alone; every knob in [Knobs](#knobs) below still applies, e.g. `CTX=49152 scripts/llm bonsai2`.)

The download script needs the `hf` CLI inside the conda env it uses (`ENV_NAME`, default
`llamacpp`); see [Getting started](../getting-started.md). Free the GPU before building:
the build's smoke test fails with a misleading "failed to load model" if another server is
holding the VRAM.

**The plain `Q2_0` file** (7.63 GB, `bash scripts/download-models.sh bonsai2q2`, then
`QMODEL=bonsai2q2 bash scripts/start-qwen.sh`; it isn't in `scripts/llm`) runs on any llama.cpp from `b11556`. Older builds
load it and give garbage, without warning. It doesn't fully fit, so 60 of 64 layers go on the GPU:
14.3 tok/s, with a working tool call and 0/500 wrong on the code check. Use it only on a build
without PrismML's code.

## Official numbers

PrismML's own evaluation (EvalScope + vLLM on an H100, thinking mode), **not re-measured here**:

| Benchmark | Qwen3.8-27B FP16 | UD-Q4_K_XL | IQ2_XXS | Bonsai 2 (5.95 GB) |
|---|---:|---:|---:|---:|
| LiveCodeBench | 90.05 | 87.96 | 56.40 | 90.07 |
| AIME26 | 94.58 | 93.00 | 57.50 | 95.83 |
| MMLU-Redux | 91.46 | 93.35 | 88.93 | 89.09 |
| BFCL v3 (tool calling) | 76.74 | — | — | 74.92 |
| Average of 14 benchmarks | 86.32 | 85.18 | 72.59 | 84.78 (98.2% of FP16) |

For agentic coding you have to look at the **base model**, Qwen3.8-27B: SWE-bench Verified 75.6
(measured by Recursive), Terminal-Bench 2.1 73.0 (Qwen's card). That makes it the strongest
model in this repo on paper. Source: the
[PrismML card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) and the
[Qwen3.8-27B card](https://huggingface.co/Qwen/Qwen3.8-27B); comparisons across vendors are in
the [scoreboard](../scoreboard.md).

## Our numbers

On our fork (`7ff495f`), 2026-11-02:

| Test | Result |
|---|---|
| Server, q8_0 KV, 32K (the default) | **38.0 tok/s**, 15K-token prompt at 277 tok/s, 7.14 GB VRAM ([recheck](../../bench/recheck/results/2026-11-02/bonsai2.txt)) |
| Filling the context ([context fit](../../bench/bonsai-ctx/)) | 28K tokens: prefill 241 tok/s, then 22.4 tok/s; 48K: 7.70 GB, 207 and 17.9 tok/s, still answers right; 64K: doesn't start |
| Tool call | ✓ |
| Code check (`merge_intervals`, 500 random tests) | correct, 0/500 wrong |
| Same test, back to back, f16 KV, 16K ([raw](../../bench/recheck/results/2026-11-02-prism-ab/)) | PrismML's own build (`e3de715`) 28.5 tok/s, our fork 38.5: it carries PrismML's newer CUDA kernels |

Earlier, on PrismML's build at 16K: `llama-bench` pp512 322.3, tg64 28.47 tok/s; the server at 27.0 tok/s.

**[pibench](../pibench.md) at 32K, on our fork (2026-11-02): 16/18 solved, 97% of hidden tests passed, median 6.0 min per
run.** Bug fix, feature, login and JavaScript page 3/3, CLI 2/3 (one run at 5/6), books 2/3. Only 2 runs reached the
32K limit (28.7K tokens at most), and both had already passed. One books run took the full 20 minutes and still
passed; the other ran out of time just after finding its bug (relative links resolved against the site root), with
no CSV written. Details: [`stats-bonsai2-32k.txt`](../../bench/results/stats-bonsai2-32k.txt).

On PrismML's build at 16K (2026-10-23): 14/18 solved, 90% of hidden tests passed, median 4.9 min per run.
All code tasks 3/3, login 3/3, the JavaScript page 2/3, and the big-page book scraper 0/3.

With twice the room it ran more tools (18.8 calls a run against 12.2), thought more (20K characters against 14K)
and took a little longer, and the two chores that context had cost it, books and the JavaScript page, came back.

**[Vision probe](../vision-probe.md): 98% overall.** OCR 100%, boxes 100% (and 67% in pixels
exactly as asked, the best of any model), understanding 100%, CAD 93%. On one drawing it read
the hole pitch and edge offset as 25 instead of 30 and 20. 38 s per image (the projector runs
on the CPU).

## How it behaves

- **Smart, and constantly out of room (at 16K; 32K fixes most of this).** In pibench, 12 of its 18 runs ended because the
  conversation filled the 16K context, and one more was rejected outright when a page dump
  pushed a request to 22,482 tokens. Only 5 runs finished on their own.
- **It often finishes the job just before the lights go out.** Nine of those cut-off runs
  still passed, because it had already written the files. One run thought for 22,000
  characters in a single block, wrote the class and its tests, ran pytest, saw a failure, and
  was cut off before it could react. On a longer job, that's an unfinished job.
- **Big web pages were its kryptonite at 16K.** All three book-scraping runs failed: one context
  overflow, one garbled "Noah’s" plus a cut-off before it could notice, and one crashed
  script with an empty CSV.
- **It rarely runs tests** (0.3 pytest calls per run, the fewest), probably because there's no
  room left to read the output.
- **When it fits, the reasoning is good.** Its exploration of the sites was sound, and it was
  the model that best followed the "pixels please" instruction on the bounding boxes.

## Gotchas

- **On PrismML's own build, use f16 KV, not q8_0.** Its flash-attention kernel for a q8_0 cache
  has no code for Turing (sm_75), and the server aborts on the first request: `CUDA kernel
  flash_attn_ext_f16 has no device code compatible with CUDA arch 750`. On our fork q8_0 works,
  and it's the default.
- **It needs a quiet desktop.** The default needs about 7.1 GB of the 8 GB. With Chrome open (Xorg, GNOME
  and Chrome held ~1.85 GB on 2026-11-11) it doesn't load at all, not even at 8K: the weights alone are
  5.95 GB, and unlike the MoE models there is no expert cache to shrink. A "did not start" with a CUDA
  out-of-memory error means close the browser; check `nvidia-smi` before suspecting the build.
- **Unsloth's newer Qwen3.8 template (2026-11-11) changes nothing for pi.** Their "tool calling and
  developer role fixes" give byte-identical prompts on 18 real pi requests at every effort pi sends; the
  only difference is that it maps `high` to `xhigh`, which the pi mapping below already does
  ([bench/template-compare](../../bench/template-compare/README.md)). Our template is Qwen's own.
- **pi's thinking levels need translating.** The template only accepts `reasoning_effort`
  `xhigh`, `medium` or `low` (and the card says `low` behaves like `xhigh`). pi's `high` gets
  an HTTP 500. The pi model entry in `config/pi-provider.json` maps minimal/low/medium →
  `medium`, high/xhigh → `xhigh` and off → `none`. Without the `off` entry pi sends nothing, and the template
  then defaults to `xhigh`: "thinking off" was maximum thinking until 2026-12-22.
- **Stick to `medium` thinking** (the launcher's default). At `xhigh` it thinks for minutes per
  turn.
- **Even 32K fills fast.** One fetched JSON page once came back as ~146K tokens. A session that
  overflowed stays broken (every request resends the oversized turn): start a new one with
  `/new`.
- **Hangs that aren't hangs.** If a client gives up on a request, llama-server keeps generating
  it, and the next requests queue behind it on the single slot. Check
  `curl -s http://127.0.0.1:8080/slots` (`is_processing`) before blaming the client.

## Knobs

All optional; set them in front of the launcher (`CTX=… scripts/llm bonsai2`).

| Variable | Default | What it does |
|---|---|---|
| `CTX` | 32768 | Context window. 49152 also fits, with ~0.3 GB to spare; 65536 doesn't. |
| `KVQUANT` | `q8_0` | KV-cache type. `f16` halves the context that fits. |
| `NGL` | 99 | Layers on the GPU (all of them). |
| `TEMP` / `TOP_P` / `TOP_K` / `MIN_P` | 1.0 / 0.95 / 20 / 0.05 | Sampling, from the card. |
| `--thinking` (pi flag) | `medium` | pi's thinking level; `high` maps to the slow `xhigh`. |
