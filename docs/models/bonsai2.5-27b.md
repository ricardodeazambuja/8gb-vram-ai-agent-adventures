# 🪨 Bonsai 2.5 27B — the ternary model, retrained for agents

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 6.23 GB (`PTQ1_0` with the draft head) + 0.63 GB vision projector |
> | Where it lives | everything on the GPU (7496 MiB used) |
> | Context | **24K** with the draft head; 32K without (`MTP=0`) |
> | Generation | 46.1 tok/s at 1560 MHz; 39.5 at 885 MHz (31.1 without the draft head) |
> | Prompt processing | 257 tok/s at 1560 MHz; 186 at 885 MHz (197 without the draft head) |
> | [pibench](../pibench.md) | **18/18** in 35 min; 18/18 in 53 min without the draft head |
> | [Security audit](../security.md) | clean |
> | Launch | `scripts/llm bonsai25` |

Measured 2026-12-21/22, one run each. Where no clock is given, the GPU was held at 885 MHz (of 2100), pibench included.

[Bonsai 2](bonsai2-27b.md)'s successor from PrismML: same base (Qwen3.8-27B), same ternary format and size. At the
same clock it runs at the same speed (30.8 vs 31.0 tok/s), so the gain is in the work: 18/18 instead of 16/18, with
71,371 output tokens instead of 184,032.

The GGUF with `-mtp` in its name holds one more layer, a draft head that guesses the next token. Depth 1 is best
here; at a 20K context, depth 2 gave 37.5 tok/s and depth 3 gave 31.7. The head takes VRAM, so 32K no longer fits.
The largest pibench context was 13,818 tokens, so longer sessions than that are untested.

[Qwen4](qwen4-35b-a3b.md) is still quicker at the same tasks (24 min, 34,787 tokens; that run may have had a higher clock).

Rerun: `RAW=$PWD/bench/results/raw-bonsai25-mtp-24k MODELS=bonsai25 bash bench/run-bench.sh`

Raw output and the other commands: [`bench/new-models-2026-12/`](../../bench/new-models-2026-12/README.md) (`raw/bonsai25-*`).
