# ⚡ Nemotron 3.5 Lightning 30B-A3B — quick tokens, slow answers

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 18.90 GB (`Q4_0`) + 1.16 GB draft model |
> | Where it lives | experts in RAM, a 2300 MiB expert cache and the rest on the GPU (7022 MiB used) |
> | Context | 64K |
> | Generation | 38.3 tok/s at 1770 MHz; 36.6 at 885 MHz |
> | Prompt processing | 549 tok/s at 1770 MHz; 471 at 885 MHz |
> | [pibench](../pibench.md) | **14/18** in 79 min |
> | [Security audit](../security.md) | clean |
> | Launch | `scripts/llm lightning` |

Measured 2026-12-21/22, one run each. Where no clock is given, the GPU was held at 885 MHz (of 2100), pibench included.

NVIDIA's hybrid Mamba-2 mixture-of-experts model, text only, licensed under OpenMDW-1.1. With every expert in RAM and
no draft model it does 24.3 tok/s; the expert cache alone gives 30.6, and cache plus draft depth 2 gives 36.6.

It isn't our pick for agent work. It wrote 123,004 tokens on pibench, against Qwen4's 34,787, which cancels its
speed. Its four failures were coding mistakes: two `bugfix-durations` runs missed the same five input checks, one
scraper garbled accented text, and one `cli-wordfreq` run printed invalid JSON. It did pass the separate code check
(0 of 500 random tests wrong).

Rerun: `RAW=$PWD/bench/results/raw-lightning-64k MODELS=lightning MOE_CACHE=auto bash bench/run-bench.sh`

Raw output and the other commands: [`bench/new-models-2026-12/`](../../bench/new-models-2026-12/README.md) (`raw/lightning-*`).
