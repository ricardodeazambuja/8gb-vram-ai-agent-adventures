# 🔓 Qwen4-35B-A3B-OBLITERATED — retired

> **Retired on 2026-12-17.** Its launcher (`qwen4oblit`), download entry, pi provider entry, and GGUF weights are
> gone. On short, bounded benchmarks (`pibench`, vision, codecheck) it matched stock
> [Qwen4-35B-A3B](qwen4-35b-a3b.md), **but in real multi-step C debugging it struggled to stop thinking naturally**
> (`5/6` uncontrolled `<think>` spirals on an A/B replay vs `3/6` for stock `qwen4` under identical `k=8` + stock
> sampling), requiring hard token caps to force tool calls. Since stock `qwen4` behaves cleanly and carries all the
> same lossless speedups (`UD-IQ4_XS-fast` + NVMe shard placement + `pi` thinking-level fixes), keeping an
> abliterated duplicate wasn't worth the extra disk or debugging friction. This page records what we measured and
> what we learned.
>
> | | |
> |---|---|
> | Tested file | `PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF` `UD-IQ4_XS` (`acde1b84`, 20.5 GB shard 1 + shared 11.5 GB shard 2) & repacked `UD-IQ4_XS-fast` (20.27 GB) |
> | KL vs. stock `qwen4` | **`+4.0%` PPL** (`3.220` vs `3.096`), **Mean KLD `0.1905`**, **`88.1%`** same top-1 token (16K docs) |
> | [pibench](../pibench.md) | **17/18** (`160/162 = 99%`, `1.1 min` med, `k=8` `UD-IQ4_XS-fast`); `6/6` (`54/54 = 100%`, `~60 s` med) with stock sampling + `reasoning_budget_tokens=1024`; `4/6` (`51/54`) with opt-in `MOE_VIEW_K=7` |
> | [Vision probe](../vision-probe.md) | **100%** overall (100% OCR / pixels / understanding / CAD, `23 s` med, `MTMD_ONDEMAND=1`) |
> | [Security audit](../security.md) | clean template/vocab; 601/911 tensors byte-identical to stock Unsloth `UD-IQ4_XS`, weight edits confined to `L6–L39` + `<0.005%` of `output.weight` |

## What was it?

[`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
(Apache 2.0, derived from `Qwen/Qwen4-35B-A3B`) applies zero-LoRA directional refusal removal across layers
`L6–L39` (`linear_attn.out_proj`, `self_attn.o_proj`, `mlp.shared_expert.down_proj`, `mlp.experts.down_proj`) plus
a refusal-token lexotomy on `lm_head.weight`. We tested `PersonneAdmin`'s community `UD-IQ4_XS` GGUF rebuild
(`acde1b84`), which matched Unsloth's 911-tensor quant layout, grafted stock `blk.40` MTP back in, and reused
stock `qwen4`'s bit-identical shard-2 n-gram table (`419b9385…`) and audited `mmproj-F16.gguf`.

## Why it was retired (and what transferred back to stock `qwen4`)

In real interactive coding (building and debugging a pure-C terminal chess engine with `perft`), `qwen4oblit`
repeatedly fell into multi-thousand-token mental-simulation loops inside `<think>` instead of reading files or
running tests. Replaying two real failing turns (`~17K` and `~22K` context, 3 stochastic seeds each) across a
controlled A/B matrix isolated four causes:

| Replay arm (`reasoning_effort=low`, 3 seeds × 2 turns) | Clean finishes | Tool calls emitted | Decode (`tok/s`) |
|---|---:|---:|---:|
| `qwen4oblit`, `MOE_VIEW_K=7` + OBLITERATUS sampling (`0.7 / top_k=0 / min_p=0.08`) | 1/6 | 2/6 (`0/3` turn 2) | 31.6 |
| `qwen4oblit`, `MOE_VIEW_K=7` + stock Qwen4 sampling (`1.0 / top_k=20 / min_p=0`) | 0/6 | **0/6** | 32.9 |
| `qwen4oblit`, `k=8` + OBLITERATUS sampling | 0/6 | **0/6** | 28.9 |
| `stock qwen4`, `k=8` + **OBLITERATUS sampling** | **0/6** | **0/6** | 28.5 |
| `qwen4oblit`, `k=8` + stock Qwen4 sampling | 1/6 | 3/6 (`0/3` turn 2) | 31.5 |
| **`stock qwen4`, `k=8` + stock Qwen4 sampling** | **3/6** | **3/6** (`2/3` turn 2) | **31.9** |
| `qwen4oblit`, `k=8` + stock sampling + `reasoning_budget_tokens=1024` | 6/6 | 6/6 | 32.2 |

*(Testing `presence_penalty=1.5` and `preserve_thinking=false` did not stop the spirals, and `presence_penalty=1.5`
slowed decode to `27.4 tok/s`.)*

### Key lessons kept for stock [Qwen4-35B-A3B](qwen4-35b-a3b.md)

1. **Abliteration degrades natural `</think>` stopping under ambiguity:** Even at identical `k=8` and identical stock
   sampling, `qwen4oblit` (`KLD 0.191`, 59–82% of `L6–L39` output/expert-down projections altered) only terminated
   thinking naturally on `1/6` hard debugging trials vs `3/6` for stock `qwen4`, and in live `high`-effort sessions
   still hit the hard `3,072`-token ceiling mid-sentence. Removing refusal/inhibition directions in reasoning models
   weakens self-termination under uncertainty even when short-horizon benchmarks (`pibench` 17/18, vision 100%,
   codecheck 0/500) look unaffected.
2. **Avoid `top_k=0` + `min_p=0.08` on Qwen4:** The OBLITERATUS card's `temp=0.7 / top_k=0 / min_p=0.08` preset
   broke **even stock `qwen4`** (`3/6 → 0/6` clean) and cost **`−10–12%` decode speed** (`31.9 → 28.5 tok/s`) by
   forcing CPU `min_p` to sort all 248,320 vocab logits every token instead of truncating at `top_k=20`.
3. **Keep `MOE_VIEW_K=7` strictly opt-in (`MOE_VIEW_K=0` default):** While no-renorm `view_k=7` (`0c2932dbc`,
   `PPL 1.0082×`, `KLD 0.111`) pushed greedy 32K decode to `37.45 tok/s` (`−156 MiB` VRAM), stacking its `0.111`
   KLD on top of abliteration hurt multi-step debugging (`4/6` on `pibench` with `scrape-books` spiraling to
   `6,803` tokens / 34 calls; `0/6` tools on the C replay).
4. **Fixes kept in `config/pi-provider.json` and `scripts/run-qwen.sh` for stock `qwen4`:**
   - Lossless Track A repack (`UD-IQ4_XS-fast`, auto-selected when present: `−88 MiB` VRAM, `+2–8%` decode,
     `+1.9–18.7%` prefill, FP-floor `KLD 0.0485`) + NVMe symlink layout (`72.2 s → 25.1 s` cold boot).
   - Clean 4-level `pi` `thinkingLevelMap` (`off / low / high / xhigh`, hiding phantom `minimal`/`medium`) and fixing
     the `off → high` bug with automatic non-thinking sampling. *(The temporary `1024`/`3072`
     `reasoning_budget_tokens` caps that were needed for `qwen4oblit` were removed once `qwen4oblit` was retired,
     since stock `qwen4` stops cleanly on its own and was being clipped mid-design by those tight caps.)*

## Archived measurements & artifacts

All raw benchmark outputs remain in [`bench/qwen4-oblit/raw/`](../../bench/qwen4-oblit/raw/) and
[`bench/qwen4-speed/ledger.jsonl`](../../bench/qwen4-speed/ledger.jsonl):

- **Audit:** [`bench/audits/2026-12-16/qwen4-obliterated-ud-iq4_xs.txt`](../../bench/audits/2026-12-16/qwen4-obliterated-ud-iq4_xs.txt) (clean; 601/911 tensors byte-identical to stock Unsloth `UD-IQ4_XS`).
- **KL divergence:** [`kl-vs-stock.txt`](../../bench/qwen4-oblit/raw/kl-vs-stock.txt) (`PPL 1.040×`, `KLD 0.1905`) and [`kl-fast-vs-orig.txt`](../../bench/qwen4-oblit/raw/kl-fast-vs-orig.txt) (`PPL 1.0084×`, `KLD 0.0485` for the lossless Track A repack).
- **Quality & stability:** [`qwen-bench.txt`](../../bench/qwen4-oblit/raw/qwen-bench.txt), [`codecheck.txt`](../../bench/qwen4-oblit/raw/codecheck.txt) (0/500 wrong), [`leakcheck.txt`](../../bench/qwen4-oblit/raw/leakcheck.txt) (6/6 clean), [`api-contract.txt`](../../bench/qwen4-oblit/raw/api-contract.txt), [`vision-probe.txt`](../../bench/qwen4-oblit/raw/vision-probe.txt) (100% overall, 23 s med).
- **Sealed `pibench`:** 3-repeat `k=8` `UD-IQ4_XS-fast` **17/18** (`160/162 = 99%`, `1.1 min` med; [`results.csv`](../../bench/results/results.csv)); 1-repeat `MOE_VIEW_K=7` `4/6` ([`pibench-fast-vk7-r1-20261217.txt`](../../bench/qwen4-oblit/raw/pibench-fast-vk7-r1-20261217.txt)); 1-repeat `k=8` + stock sampling + `budget=1024` **`6/6` (`54/54 = 100%`)** ([`pibench-fast-stock-rb1024-r1-20261217.txt`](../../bench/qwen4-oblit/raw/pibench-fast-stock-rb1024-r1-20261217.txt)).
