# 🐲 Qwen4-35B-A3B — Qwen3.6's layout plus an n-gram table read from disk

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 32 GB in two shards (`UD-IQ4_XS`: 20.5 GB model + 11.5 GB n-gram table, read from disk on demand) + 0.9 GB vision projector |
> | Where it lives | All 40 main layers' experts (`NCMOE 40`) in RAM, n-gram table on disk, **`blk.40` MTP experts + everything else on GPU** (`--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`); ~21 GB RAM |
> | Context | **64K** default (`CTX=131072` for 128K opt-in; the model does 1M) |
> | Generation | **33–35 tok/s** (`qwen4-c2-avx2` `2a2acdc4c`, `GGML_OPENMP=OFF` + MTP depth 1 on GPU, 2026-12-13; 30–33 tok/s stock `b344b48b1`; 25.3 tok/s on 2026-12-04 build) |
> | Prompt processing | **688–699 tok/s** (16K–32K at `-ub 4096`; 273 tok/s on 2026-12-04 build); **~6.0 s** for a 3.5K tool result; **0.51 s** short Pi turn |
> | Code check | correct, 0/500 wrong, 991 tokens |
> | [pibench](../pibench.md) | **17/18** solved (`high`, 99% hidden tests, **1.2 min** median on Stage 2.5; 1.6 min on 2026-12-04); **18/18** (`low`, 100%, **1.1 min** median) |
> | [Vision probe](../vision-probe.md) | **95–100%** any format: **16 s** med with on-demand GPU ViT (OCR/CAD 100%, **89% pixels**); 34 s on CPU ViT (100% any format); 37 s on 2026-12-04 |
> | [Security audit](../security.md) | clean |
> | Launch | `scripts/llm qwen4` (needs a second, newer llama.cpp build: see Install & run) |

## What is it?

**Qwen4-35B-A3B** (Qwen, Apache 2.0, released 2026-12-03, revision `849378c`) keeps Qwen3.6-35B-A3B's
layout: 40 layers (30 Gated DeltaNet + 10 attention), 256 experts of size 512 with 8 + 1 shared active per
token (about 3B active), 2 KV heads of 256. On top of that it adds:

- a **20B-parameter n-gram embedding table** (`per_layer_token_embd`, used at layer 2: 16 heads × 128 dims);
- **sparse attention** in the attention layers (an indexer keeps a 2048-token budget);
- **4-branch hyper-connection residuals** (`hc_*` tensors);
- a one-layer **MTP head** for speculative decoding (inside Unsloth's shard 1).

It thinks first (`<think> … </think>`). The template takes `reasoning_effort` = `xhigh`, `high`, `low` or `off`
and rejects anything else, `medium` included (see Gotchas). GGUF architecture: `qwen4exp`.

## How does it fit in 8 GB?

The n-gram table is the big new piece, and llama.cpp's `--lazy-mode auto` (the default) never loads it: it
reads the rows each token needs from disk. Shard 2 (11.5 GB) is that table alone, so the server's RAM use is
the size of shard 1: **20.3 GB RSS** measured. The rest works like [Qwen3.6](qwen3.6-35b-a3b.md): experts in
RAM, everything else on the GPU.

What fit in the initial 2026-12-04 probe at 128K context with a q8_0 KV cache and ~1.5–2.1 GB of VRAM used by the
desktop:

| Setting | Result |
|---|---|
| NCMOE 34, `-ub 2048` | out of memory at the KV cache (1360 MiB) |
| NCMOE 38, `-ub 2048` | out of memory at the 1.5 GiB compute buffer (the 248K-token vocabulary makes it big) |
| NCMOE 38, `-ub 1024` (128K) | fits, own peak 7,356 MiB with the desktop — initial 2026-12-04 default |
| **NCMOE 40, `-ub 4096`, MTP1 GPU `blk.40` (64K)** | **fits at 5,265 MiB server VRAM (~5.7 GB total, 2.0 GiB free) — current 2026-12-13 default** |

Each layer's experts weigh 0.41 GiB in this file and the non-expert weights 2.0 GiB (sizes from the tensor table: [`bench/qwen4/gpu_size.py`](../../bench/qwen4/gpu_size.py)). Moving all 40 main layers' experts to RAM (`NCMOE 40`) at 64K default context (`CTX=131072` keeps 128K opt-in) frees enough VRAM for `-ub 4096` (2.5× faster prefill) plus the GPU-resident MTP head (`blk.40`, using `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`). With `MTMD_ONDEMAND=1`, the 858 MiB vision projector uses **0 MiB idle VRAM/RAM**, staging onto CUDA only while encoding an image and freeing immediately before decode.
It needs about **20–21 GB of free RAM**: close heavy browser sessions first.

## Install & run

It needs llama.cpp based on upstream `b344b48b1` (2026-12-13: sparse FA decode `#33682`, QSA row lists `#33007`, Qwen4 CUDA fusions, and MTP fixes `#33702`/`#33778`), which our default build (`adventures`) doesn't have. On this laptop Qwen4 runs from `../llama.cpp-qwen4-laptop/build/` on branch **`qwen4-c2-avx2`** (`0c2932dbc`: upstream `b344b48b1` + in-place AVX2 `IQ4_XS`/`Q4_K` `MUL_MAT_ID` kernels + `MTMD_ONDEMAND=1` ephemeral GPU ViT staging + env-gated `QWEN4_MOE_VIEW_K` [off for stock `qwen4`], built with `-DGGML_OPENMP=OFF -DGGML_NATIVE=ON`, pinned in [`config/llama-builds.conf`](../../config/llama-builds.conf)), or wherever `QWEN4_LLAMA` points. The self-contained 3-commit patch ([`patches/llama.cpp-qwen4-c2-avx2.patch`](../../patches/llama.cpp-qwen4-c2-avx2.patch)) reproduces the exact binary; stock upstream `b344b48b1` also works out of the box (~30–33 tok/s, CPU ViT).

```bash
# 0. Build the tuned llama.cpp for Qwen4 next to this repo (upstream + self-contained patch)
LLAMA_REPO=https://github.com/ggml-org/llama.cpp \
LLAMA_REF=b344b48b1fd6c54eaaf976d1743f7f0459e5d196 \
PATCH=patches/llama.cpp-qwen4-c2-avx2.patch \
SRC_DIR=../llama.cpp-qwen4-laptop \
CUDA_VER=12.2 \
CMAKE_EXTRA_ARGS="-DGGML_OPENMP=OFF -DGGML_NATIVE=ON" \
bash scripts/build-llama-cuda.sh

# 1. Download + sha256-check (~33 GB), then audit it
bash scripts/download-models.sh qwen4
bash utils/audit-gguf.sh models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ref bench/audits/2026-12-04/qwen4-35b-a3b-ref-chat_template.jinja

# 1b. Optional (recommended, ~2 min, zero C++): lossless Track A repack into UD-IQ4_XS-fast/
#     (-88 MiB VRAM, faster prefill/decode, FP-floor KL ~0.048; auto-selected by scripts/run-qwen.sh)
mkdir -p models/qwen4-35b-a3b/UD-IQ4_XS-fast
python3 bench/qwen4-speed/repack_qwen4_gguf.py \
  --merge-gate-up --merge-qkv --bf16-to-f16 --router-f16 --blk40-exps-type q3_K \
  models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  models/qwen4-35b-a3b/UD-IQ4_XS-fast/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# 2. Register pi provider (once; configures real off/low/high/xhigh levels + off non-thinking sampling)
CTX=65536 bash scripts/configure-pi.sh

# 3. Server + pi
scripts/llm qwen4

# images work out of the box (MTMD_ONDEMAND=1 stages ViT to GPU per image, 0 MiB idle VRAM, auto CPU fallback); text only:
scripts/llm qwen4 --no-image

# Server only
QMODEL=qwen4 bash scripts/run-qwen.sh
```

For clean-reinstall host extras (X11 `xclip` clipboard for pi, Dell `smbios-thermal-ctl --set-thermal-mode=performance`, shell aliases), see [Getting started — Host extras](../getting-started.md#host-extras-clean-reinstall-checklist).

## Official numbers

Qwen's chart compares it with Qwen3.8-Flash-Next, Qwen3.8-27B and Inkling 2 Mini, not with Qwen3.6, and it beats
Inkling 2 Mini on most rows. Three of its rows: DeepSWE 61.8, Terminal-Bench 4.1 21.2, NL2Repo 51.7. Their
numbers, not checked here.

## Our numbers

All on the laptop (RTX 2070 Max-Q 8 GB, 32 GB RAM), q8_0 KV: initial 2026-12-04 baseline (128K, raw output in [`bench/qwen4/raw/`](../../bench/qwen4/raw/)) and 2026-12-13 optimization runs (64K default, raw output in [`bench/qwen4-speed/raw/`](../../bench/qwen4-speed/raw/) and [`ledger.jsonl`](../../bench/qwen4-speed/ledger.jsonl)).

| Setup | Decode | Prompt (16K tokens) | VRAM |
|---|---:|---:|---|
| **Current default (2026-12-13, `f754e88ba` `qwen4-c2-avx2`, `GGML_OPENMP=OFF`, 64K, `-ub 4096`, `NCMOE 40`, MTP 1 `blk.40` GPU + `-dub 256`, `offload=192`, `MTMD_ONDEMAND=1`)** | **32.9 prose / 35.3 code (48K)** | **699 tok/s** (3.5K tool: **6.0 s**, short turn: **0.51 s**) | **5.3 GB server** (~5.7 GB total, 0 MiB idle ViT) |
| Stage 2.5 stock upstream (2026-12-13, `b344b48b1`, same flags) | 29.8 prose / 33.3 code (48K) | 699 tok/s (3.5K tool: 5.9 s) | 5.3 GB server |
| Initial 2026-12-04 default (static, `NCMOE 38`, `-ub 1024`, 128K) | **25.3 tok/s** | **273 tok/s** | own peak 7356 MiB with the desktop |
| Expert cache 1100 MiB, max batch 128 (same VRAM, 2026-12-04) | 25.5 tok/s | 159 tok/s | |
| Initial MTP depth 1 (`NCMOE 39`, MTP experts on CPU, 2026-12-04) | 24.7 tok/s | 246 tok/s | 7321 MiB |

Full 2026-12-13 optimization report and infographic: [`docs/qwen4-laptop-speed.md`](../qwen4-laptop-speed.md) ([infographic](../qwen4-laptop-speed-infographic.png)).

- **Expert cache:** no gain. It gets 1100 MiB here against 2900 MiB on Qwen3.6, about 6% of the 18 GB of experts,
  and prompt processing suffers. Static `NCMOE 40` it is.
- **MTP:** on 2026-12-04 (before upstream fixes `#33702`/`#33778`, with `blk.40` MTP experts on CPU at `NCMOE 39`),
  draft depth 1 was slightly slower (24.7 vs 25.3 tok/s) because the draft context's default compute buffer cost ~1.1 GiB
  VRAM. On 2026-12-13, `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0` shrunk the draft buffers by ~1,020 MiB so
  `blk.40` fits on the GPU, turning MTP depth 1 (~91% acceptance on code) into a **+18.6% (+12.6% further from GPU `blk.40`)**
  win. Depth 2 was tested and rejected (−8% prose on DDR4-2667).
- **Code check** ([`qwen-codecheck.py`](../../scripts/qwen-codecheck.py), sandboxed): doctests pass, 0/500 random
  inputs wrong, 991 tokens at 27.9 tok/s.
- **[Vision probe](../vision-probe.md)** (through `scripts/llm qwen4`, projector on the CPU): **97%** on 2026-12-04 (OCR, understanding and
  CAD 100%; boxes 89% in any format and **78% in pixels as asked**, median 37 s and 380 tokens; Qwen3.6: 7% pixels, 43 s, 445 tok).
  Re-verified on Stage 2.5 defaults (2026-12-13, [`vision-stage2p5.txt`](../../bench/qwen4-speed/raw/vision-stage2p5.txt)): **100%** overall in any format (OCR, understanding, CAD, boxes all 100%; 73% pixels as asked; median **34 s**, 414 tokens).
  With on-demand GPU ViT (`f754e88ba`, `MTMD_ONDEMAND=1`, [`vision-stage3-ondemand.txt`](../../bench/qwen4-speed/raw/vision-stage3-ondemand.txt)): median time plunged **2.1×** to **16 s** (prompt+image eval `3.8–5.1 s` vs `10.9–22.4 s` CPU, decode `33.6–36.7 tok/s`), **0 MiB idle VRAM/RAM** (`20,050 MiB` startup RSS, `5,825–5,861 MiB` post-image VRAM across all 12 images), OCR 100%, CAD 100%, **89% boxes in pixels**, 95% overall (automatic CPU fallback if VRAM is tight).
  Since 2026-12-05 the projector loads by default. Loading it costs no VRAM or decode speed (6131 vs 6129 MiB,
  27.0 vs 27.2 tok/s), and without it an image from pi ended the turn with a 500 ([`bench/qwen4/vision-default/`](../../bench/qwen4/vision-default/)).
- **pibench:** 17/18, 99% of hidden tests; median 1.6 min and 1,774 output tokens a run on 2026-12-04 (Qwen3.6: 3.4 min, 3,480).
  Re-verified on Stage 2.5 defaults (2026-12-13): **`high`** ([`pibench-stage2p5-high.txt`](../../bench/qwen4-speed/raw/pibench-stage2p5-high.txt)) held **17/18** (161/162 hidden tests, 99%) with median time down 25% to **1.2 min** (0 timeouts, 0 API errors); **`low`** ([`pibench-stage2p5-low.txt`](../../bench/qwen4-speed/raw/pibench-stage2p5-low.txt)) hit **18/18** (162/162, **100%**) in **1.1 min** median (total batch 32% faster: 24.5 vs 36.0 min, half the thinking chars and peak context).

## How it behaves

Short and direct on pibench: about half of Qwen3.6's output tokens and time per run, 2–17 tool calls a task.
The one miss, `login-goodreads` r3, scraped only part of the author list (1 of 3 tests): the other two
attempts at the same task passed. Not analysed further yet.

## Security audit

Both shards and the projector are **clean** ([audits](../../bench/audits/2026-12-04/), [security.md](../security.md)).
Unsloth's chat template differs from Qwen's `chat_template.jinja` in one place: past assistant turns put
`<think>`/`</think>` inside the `{% generation %}` block (which only matters for training loss masks). Rendered
on 180 combinations of conversation, effort, `preserve_thinking`, generation prompt and tools, both produce
identical text ([`render_cmp.py`](../../bench/audits/2026-12-04/render_cmp.py)).

## Unsloth's guide

[Unsloth's Qwen4 page](https://unsloth.ai/docs/models/qwen4) (read 2026-12-07; it says last updated 2026-12-04).
Their numbers, not verified. What we already do matches it: thinking-mode sampling, the four efforts, the n-gram
table kept off the GPU (they use `-ot per_layer_token_embd=CPU`; we leave it on disk with `--lazy-mode auto`), the
projector loaded. The page has nothing on 8 GB cards with experts in RAM (`--n-cpu-moe`, `-ot …exps=CPU`). The rest:

- **Thinking off samples differently:** temp 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5 (see Gotchas).
- **A smaller quant may decode faster here.** Our decode is bound by reading experts from RAM. Their table gives
  14.4 GB of experts for `UD-IQ3_XXS` (28.7 GB download) against 17.7 GB for our `UD-IQ4_XS`. Accuracy (GSM8K,
  MATH-500, CRUXEval-O, MMLU-Pro; 300 questions × 4, thinking on): BF16 95.3%, `UD-IQ4_XS` 95.2%, `UD-IQ2_XS` 93.8%,
  `UD-IQ1_S` 89.6%; `UD-IQ3_XXS` isn't in that table. Tested here: slower, not faster ([speed report, phase 4](../qwen4-laptop-speed.md)).
- **Expert cache:** a table on the page shows decode with and without `--moe-cache-mib` at 95 vs 53 tok/s for
  8 GB, 127 vs 70 for 16 GB, with no GPU, quant or context given. We measured 25.5 vs 25.3 on the laptop (above);
  their gain doesn't carry over to a laptop GPU with experts in RAM, at least not with our settings.
- **MTP:** they recommend draft depth 2 (`--spec-type draft-mtp --spec-draft-n-max 2`), about 1.3× faster, with
  acceptance ~0.89 at depth 1, 0.68 at 2 and ~0.5 at 3 (RTX 5090, M5 Max, A100). Here even depth 1 was slower, since
  each verified token reads more experts from RAM; depth 2 should be worse. Retry only once #33673 is fixed.
- **Higher-precision n-gram table:** `--ple <file>` swaps it; their `engram-Q8_0` (21.8 GB, vs our IQ4_NL 11.5 GB)
  cut mean KLD by ~6% on `UD-Q4_K_XL`, no speed number. It's read from disk, so it costs disk, not VRAM.
- **The smallest quants loop:** for `UD-IQ1_S`, `UD-IQ1_M` and `UD-IQ2_XXS` they use min-p 0.01 and presence
  penalty 1.5.

### Training (Unsloth)

[Unsloth's Qwen4 training page](https://unsloth.ai/docs/models/qwen4/train) (read 2026-12-18). Their numbers, not
verified, and nothing tried here yet ([up-next](../up-next.md), "Specialized models as LoRA adapters").

- **LoRA on the GGUF itself:** they train on `UD-IQ1_S` up to `UD-Q4_K_XL` GGUFs (also BF16, FP8, NF4). They say
  `UD-Q4_K_XL` fits in 8 GB VRAM + 32 GB RAM with LoRA on attention only and `offload_layers = "auto"`; `UD-IQ1_S`
  peaked at 12.4 GB on a T4 (14.5 s/step). Our `UD-IQ4_XS` isn't named. This laptop has 31 GB of RAM in all, so
  it is at the edge (see the systemd-oomd notes).
- **VRAM, rank-16 LoRA including experts, 1,024 tokens, RTX PRO 6000:** BF16 84 GB, FP8 57, `UD-Q4_K_XL` 44,
  NF4 41–42, `UD-IQ2_XXS` 33.
- **Recipe:** targets `q_proj`, `k_proj`, `v_proj`, `o_proj` plus the Gated DeltaNet projections `in_proj_qkv`,
  `in_proj_z`, `out_proj`; `r = 16`, `lora_alpha = 16`, dropout 0, lr 2e-4, `adamw_8bit`, batch 1 × 4 accumulation,
  `max_seq_length = 1024`, 30 steps in the quickstart. Data is `{"messages": [...]}` JSONL through the chat
  template; the quickstart trains on the whole conversation (assistant-only masking is in their notebooks).
- **Experts and the n-gram table are frozen by default.** Experts train with
  `target_parameters = ["gate_up_proj", "down_proj"]`; `UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK=1` lets it drop
  their rank to 8 or 4 when 16 doesn't fit. Vision layers stay frozen.
- **Serving:** `save_pretrained_gguf(..., save_method = "lora", quantization_method = "q8_0")` writes an adapter
  GGUF, loaded with `--lora` on the same GGUF it was trained on. Whether our fork's `qwen4exp` loads it is
  untested.
- **Needs** `transformers>=5.18` and `gguf>=0.17.0`. Unsloth is repo code: only a pinned install in its own
  environment, run through a no-network sandbox like `bench/finetune/sandbox.sh`, and only with the user's OK.
- The FP16 NaN fix (`UNSLOTH_FP16_INIT_SCALE=8192`) is for cards without bf16 (T4, V100); not needed here.

## Gotchas

- **`reasoning_effort` must be `off`, `low`, `high`, or `xhigh`.** `config/pi-provider.json` hides `minimal`/`medium` (`null`) so `pi` exposes only Qwen4's real 4 levels, and maps `"off": "off"` with non-thinking sampling (`temp=0.7, top_p=0.8, presence_penalty=1.5` via `samplingParamsByThinkingLevel`, fixing an earlier bug where unmapped `off` fell back to `high`). Thinking stays uncapped so stock Qwen4 stops naturally without mid-thought truncation. Both `scripts/llm` and `bench/run-bench.sh` default Qwen4 to `--thinking low` (18/18 on pibench in 32% less batch time).
- **`preserve_thinking` defaults to true**: earlier turns' reasoning stays in the prompt.
- **Sampling is set for thinking.** The launcher sets thinking-mode sampling (`temp=1.0, top_p=0.95, top_k=20, min_p=0`). In `pi`, choosing `off` automatically sends Qwen4's non-thinking sampling (`temp=0.7, top_p=0.8, presence_penalty=1.5`); direct API callers using `reasoning_effort: "off"` should send them in the request or start the server with `TEMP=0.7 TOP_P=0.8 PRESENCE_PENALTY=1.5`.
- **Different llama.cpp build** from every other model (see Install). Bonsai 2, Dory and LocateAnything need the
  default build, so the two coexist.
- `--lazy-mode auto` needs mmap (the default). With `--load-mode none` or `--no-mmap` the 11.5 GB table would have
  to fit in RAM.
- **Optional NVMe symlink for `~3×` faster cold boot (dual-drive laptops):** If your repo and `models/` sit on a secondary SATA SSD while `/` is an NVMe SSD, copying the `20.27 GB` `UD-IQ4_XS-fast` Shard 1 + `11.52 GB` Shard 2 (`31.8 GB` total) onto the NVMe (e.g. `~/.local/share/qwen4-nvme/`) and symlinking both into `models/qwen4-35b-a3b/UD-IQ4_XS-fast/` (keeping untouched originals on the SATA drive) cut measured boot from **`72.21 s` (SATA) → `24.29–25.07 s` (NVMe)** (`scripts/llm` uses `stat -Lc %s`, so the RAM guard follows symlinks cleanly). Verified on stock `qwen4` `UD-IQ4_XS-fast` (2026-12-17, `848` tensors, `BF16/F32→F16` max RMS error `5.5e-10`): `24.29 s` NVMe boot, `5,543 MiB` load / `5,617 MiB` peak VRAM, `0/500` wrong on `qwen-codecheck.py`, `555 tok/s` 16.2K prefill, and clean `low`/`high` `pi` runs.
- **Opt-in active MoE expert count (`MOE_VIEW_K`, default `0` = full `k=8`):** pass `MOE_VIEW_K=7 scripts/llm qwen4` for opt-in no-renorm top-7 speed (`+11.5%` raw decode, `PPL 1.0082×`, `−68 MiB` VRAM; trades some multi-step debugging reliability — see [qwen4-laptop-speed.md](../qwen4-laptop-speed.md#track-b-cpp-sweep)).
- **Opt-in 2× wider sparse attention (`+127 MiB` VRAM):** `EXTRA_ARGS="--override-kv qwen4exp.attention.indexer.top_k=int:4096" scripts/llm qwen4`.
- **Instant KV-Vault startup pinning (`235.5 ms` restore for ~25K tokens):** `EXTRA_ARGS="--slot-save-path $HOME/.cache/qwen4-vault/slots --cache-ram 1024" scripts/llm qwen4 serve` — see [prompt-imprinting-vs-caching.md §3.1](../prompt-imprinting-vs-caching.md#31-pinning-a-book-or-knowledge-vault-in-qwen4s-kv-cache-at-startup).
- Disk: about 33 GB for both shards and the projector.

## Knobs

| Variable | Default | Notes |
|---|---|---|
| `CTX` | 65536 | 64K Pi default; set `CTX=131072` for 128K opt-in (auto-steps `BATCH`/`UBATCH` to `2048`) |
| `NCMOE` | 40 | All 40 main expert layers on CPU; frees VRAM for `-ub 4096` + MTP depth 1 |
| `UBATCH` | 4096 | Auto-steps to `2048` when `CTX > 65536` |
| `MTP` | 1 | Depth-1 speculative decoding with `blk.40` MTP experts on GPU + `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0` (`MTP=0` disables) |
| `GGML_OP_OFFLOAD_MIN_BATCH` | 192 | Keeps short turns (<192 tokens) on CPU (2.4× faster `pp32`, 1.8× faster `pp64`) |
| `KVQUANT` | q8_0 | 64K = ~853 MiB (KV + indexer), 128K = ~1,705 MiB |
| `QWEN4_LLAMA` | `../llama.cpp-qwen4-laptop` | local `qwen4-c2-avx2` (`0c2932dbc`, `GGML_OPENMP=OFF`, AVX2 `MUL_MAT_ID` + `MTMD_ONDEMAND=1` + env-gated `QWEN4_MOE_VIEW_K`) on upstream `b344b48b1` (`config/llama-builds.conf`) |
| `MTMD_ONDEMAND` | 1 | Stages `mmproj-F16.gguf` onto GPU per image and frees immediately (0 MiB idle VRAM/RAM, auto CPU fallback) |
| `EXTRA_ARGS` | | extra flags passed through to `llama-server` |
