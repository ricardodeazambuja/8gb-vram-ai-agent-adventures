# 🔓 Qwen4-35B-A3B-OBLITERATED — refusal-removed Qwen4 drop-in

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 20.5 GB shard 1 (`UD-IQ4_XS` model + grafted stock MTP; optional 20.27 GB lossless repacked `UD-IQ4_XS-fast` auto-selected when present) + 11.5 GB shard 2 n-gram table (standalone download, or hard-linked from `qwen4` — same sha256) + 0.9 GB audited `mmproj-F16.gguf` (`qwen4vis`) |
> | Where it lives | Identical to [Qwen4-35B-A3B](qwen4-35b-a3b.md): all 40 main layers' experts (`NCMOE 40`) in RAM, n-gram table on disk, `blk.40` MTP experts + dense layers on GPU (`--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`), plus default `MOE_VIEW_K=7` (no-renorm top-7 view slice); **5,590 MiB** total peak VRAM (`−156 MiB` vs original `5,746 MiB`; 0 MiB idle ViT) and ~20–21 GB RAM |
> | Context | **64K** default (`CTX=131072` opt-in; auto-steps `BATCH`/`UBATCH` to `2048`) |
> | Generation | **33.7–37.5 tok/s** default (`UD-IQ4_XS-fast` + `MOE_VIEW_K=7` + MTP1: `36.79` at 16K, `37.45 / 36.54` at 32K, `33.9–37.2` prose; `31.1–35.6 tok/s` at full `k=8`) |
> | Prompt processing | **685–701 tok/s** (16K), **677–692 tok/s** (32K), **611.5 tok/s** (3.5K tool), **54.9–97.9 tok/s** short turns (`+14–30%` vs original `UD-IQ4_XS`) |
> | Code check | **correct, 0/500 wrong**, doctests pass, 973 tokens at 27.8 tok/s (**94.2%** MTP accept) |
> | Long-reply leakcheck | **6/6 clean** (4,000-token replies, 2,349-token `write` tool call, real `pi` prompt) |
> | KL vs. stock `qwen4` | **`+4.0%` PPL** (`3.220` vs `3.096`), **Mean KLD `0.190`**, **`88.1%`** same top-1 token (16K docs) |
> | [pibench](../pibench.md) | **17/18** (`160/162 = 99%` hidden tests, **1.1 min** med, `0` timeouts at `UD-IQ4_XS-fast` `k=8`); 1-repeat spot-check at default `MOE_VIEW_K=7`: **51/54** (`94.4%`, 4/6 solved, **0.98 min** med, `0` timeouts) |
> | [Vision probe](../vision-probe.md) | **100%** across all categories (**100%** OCR, **100% pixels** boxes, **100%** understanding, **100%** CAD; **23 s** med, `5,672 MiB` flat post-image VRAM with `MTMD_ONDEMAND=1`) |
> | [Security audit](../security.md) | clean (template byte-identical to Qwen4 ref; 601/911 tensors byte-identical to stock Unsloth `UD-IQ4_XS`; third-party weight edits in `L6–L39` + `output.weight`) |
> | Launch | `scripts/llm qwen4oblit` (uses the `qwen4` llama.cpp build) |

## What is it?

[`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
(Apache 2.0, derived from `Qwen/Qwen4-35B-A3B`) removes safety refusals from [Qwen4-35B-A3B](qwen4-35b-a3b.md)
via zero-LoRA representation surgery across layers `L6–L39` (`linear_attn.out_proj`, `self_attn.o_proj`,
`mlp.shared_expert.down_proj`, `mlp.experts.down_proj`) plus a surgical refusal-token lexotomy on `lm_head.weight`,
leaving vision, Gated DeltaNet recurrence, and `L0–L5` untouched.

We run the community [`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF`](https://huggingface.co/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF)
`UD-IQ4_XS` rebuild (pinned to revision `acde1b84`) rather than the single-file `Q4_K_M` inside `OBLITERATUS`'s
main repo because:

- `OBLITERATUS`'s own `gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` (`35.5 GB` single file) omits MTP (`blk.40`),
  embeds a stripped chat template (no `reasoning_effort`, `preserve_thinking`, or `<|image_pad|>`), and trips
  `scripts/llm`'s `stat`-based RAM guard (`33.1 + 3 GiB > 31 GiB`).
- `PersonneAdmin`'s `UD-IQ4_XS` matches Unsloth's exact 911-tensor quant recipe and `imatrix_unsloth.gguf`,
  grafts stock `Qwen/Qwen4-35B-A3B`'s `blk.40` MTP head back in (speculative verification preserves the
  abliterated trunk's exact output distribution), keeps the official Qwen4 Jinja template, and splits the
  11.5 GB `IQ4_NL` n-gram table into a **bit-for-bit identical** shard 2 (`419b9385…`) that hard-links directly
  from `models/qwen4-35b-a3b/UD-IQ4_XS/`.

## How does it fit in 8 GB?

Identical footprint and layout to [Qwen4-35B-A3B](qwen4-35b-a3b.md#how-does-it-fit-in-8-gb): `NCMOE=40` keeps all
40 main layers' experts (`40 × 416 MiB`) in RAM, the 11.5 GB shard-2 n-gram table stays on disk (`--lazy-mode auto`),
dense layers (`1.97 GiB`) + `blk.40` MTP (`0.55 GiB`) live on the GPU with `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`,
and `MTMD_ONDEMAND=1` stages `models/qwen4-35b-a3b/mmproj-F16.gguf` (`858 MiB`) to CUDA only while encoding an image
(`0 MiB` idle ViT VRAM). Measured server peak VRAM is **`5,265 MiB`** (`5,668 MiB` total over a `403 MiB` desktop,
`PSI 0.0`) — byte-for-byte the same VRAM footprint as stock `qwen4`. Needs ~21 GB free RAM (close heavy browser sessions first).

## Install & run

Uses the same `../llama.cpp-qwen4-laptop` (`qwen4-c2-avx2`, `0c2932dbc`) build as `qwen4`
([Qwen4 install](qwen4-35b-a3b.md#install--run), [llama-cpp-builds.md](../llama-cpp-builds.md)).

```bash
# 0. Build the tuned llama.cpp for Qwen4 next to this repo (skip if already built for qwen4;
#    reproduces 0c2932dbc cleanly from upstream + patches/llama.cpp-qwen4-c2-avx2.patch)
LLAMA_REPO=https://github.com/ggml-org/llama.cpp \
LLAMA_REF=b344b48b1fd6c54eaaf976d1743f7f0459e5d196 \
PATCH=patches/llama.cpp-qwen4-c2-avx2.patch \
SRC_DIR=../llama.cpp-qwen4-laptop \
CUDA_VER=12.2 \
CMAKE_EXTRA_ARGS="-DGGML_OPENMP=OFF -DGGML_NATIVE=ON" \
bash scripts/build-llama-cuda.sh

# 1. Download + sha256-verify both shards (32 GB) + audited vision projector (0.9 GB)
scripts/llm download qwen4oblit
#    (Runs: bash scripts/download-models.sh qwen4oblit qwen4vis)
#
#    Optional: if you already downloaded stock `qwen4`, hard-link its bit-identical shard 2
#    BEFORE running download to save 11.5 GB of bandwidth and disk (`qwen4vis` also skips):
#      mkdir -p models/qwen4-35b-a3b-obliterated/UD-IQ4_XS
#      ln -f models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
#            models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00002-of-00002.gguf

# 2. Audit before first load
bash utils/audit-gguf.sh \
  models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf \
  --ref bench/audits/2026-12-04/qwen4-35b-a3b-ref-chat_template.jinja

# 2b. Optional (recommended, ~2 min, <64 MiB RAM, zero C++): lossless Track A repack into UD-IQ4_XS-fast/
#     Merges ffn_gate+up and attn_qkv, converts BF16/F32 routers to F16, re-quantizes only blk.40 MTP to Q3_K,
#     and hard-links shard 2 (0 extra shard-2 disk). scripts/llm qwen4oblit auto-selects UD-IQ4_XS-fast/ when
#     present while keeping UD-IQ4_XS/ intact for sha256 verification by scripts/download-models.sh.
mkdir -p models/qwen4-35b-a3b-obliterated/UD-IQ4_XS-fast
python3 bench/qwen4-speed/repack_qwen4_gguf.py \
  --merge-gate-up --merge-qkv --bf16-to-f16 --router-f16 --blk40-exps-type q3_K \
  models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf \
  models/qwen4-35b-a3b-obliterated/UD-IQ4_XS-fast/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf

# 3. Register pi provider (once)
CTX=65536 bash scripts/configure-pi.sh

# 4. Server + pi (or `serve` for API-only without tools)
scripts/llm qwen4oblit
scripts/llm qwen4oblit serve
```

## Security audit & forensic tensor diff

- **GGUF audit** ([audit log](../../bench/audits/2026-12-16/qwen4-obliterated-ud-iq4_xs.txt), [security.md](../security.md)):
  **clean** — 76 metadata keys, 911 tensors, 0 trailing bytes, vocabulary identical (`248,320` tokens, 33 short
  special markers), chat template byte-for-byte identical to Qwen4's official reference (`11,670` chars, sha256
  `fa5c7fb06ab489f8`).
- **Per-tensor diff vs. stock Unsloth `UD-IQ4_XS` (2026-12-16):** 0 metadata diffs (names, shapes, quant types
  100% identical). **601 / 911 tensors are byte-identical**, including all 32 `blk.40` MTP tensors, `token_embd`,
  norms, routers, `attn_q`/`k`/`v`, `ple_*`, `indexer_*`, `conv1d`/`dt_bias`, and `ffn_{gate,up}_shexp`. Real
  weight changes start cleanly at the claimed `L5` → `L6` boundary (`ffn_down_shexp` 0.00% diff on `L0–L5` vs
  59–82% on `L6–L39`; `attn_output` bit-exact on `L3` vs ~63% on `L7–L39`; `ssm_out` bit-exact on `L0–L5` vs
  ~81% on `L6–L38`; `output.weight` `< 0.005%` bytes changed across 417 MB). Remaining `L0–L5` diffs are
  quantizer/converter rounding (`ssm_a` 1 ULP on 1/32 floats; `hc_*_up` and `attn_qkv_gate` 0.04–0.18%, `cos ≥ 0.99999`;
  `IQ4_XS` codebook tie-breaking `cos ≈ 0.997`).
- **Operational caveat:** Two third parties touched this artifact (`OBLITERATUS` weights + `PersonneAdmin`, a
  small 2-repo HF account, for the GGUF rebuild), and removing safety refusals lowers resistance to indirect
  prompt injection. No static audit can rule out behavioral backdoors in weights: treat tool/shell access as
  untrusted and keep initial agent runs inside the sealed `pibench` firewall.

## Our numbers

All measured on 2026-12-16 on this laptop (RTX 2070 Max-Q 8 GB, 32 GB RAM, `qwen4-c2-avx2` `f754e88ba`, 64K,
`-ub 4096`, `NCMOE 40`, GPU MTP depth 1, `q8_0` KV, `MTMD_ONDEMAND=1`). Note: during this session the RTX 2070
Max-Q sat in its `885 MHz` base-clock clamp (see [qwen4-laptop-speed.md](../qwen4-laptop-speed.md)), so we ran
a same-night, same-clock stock `qwen4` control pass right alongside it.

### Speed & MTP acceptance (`bench/qwen4-speed/harness.py`, greedy)

| Workload | `qwen4oblit` (`885 MHz`) | Stock `qwen4` control (`885 MHz`) | Stock `qwen4` `stage3-c2` (`1,545 MHz` boost) |
|---|---:|---:|---:|
| Prose decode (med) | **26.32 tok/s** (MTP 62–75%) | 26.10 tok/s | 32.94 tok/s (MTP 60–85%) |
| 16K prefill / decode | **555.9 / 27.98 tok/s** (MTP **86.1%**) | 554.6 / 26.88 tok/s | 698.8 / 33.68 tok/s (MTP 80.1%) |
| Agentic 32K prefill / decode (t1, 512t) | **545.4 / 28.66 tok/s** (MTP **93.6%**) | — | 688.0 / 35.41 tok/s |
| Agentic 32K 3.5K tool / decode (t2, 512t) | **7.24 s / 26.79 tok/s** (MTP **85.5%**) | — | 6.03 s / 34.39 tok/s |
| Agentic 48K prefill / decode (t1, 512t) | **518.4 / 27.53 tok/s** (MTP **86.8%**) | — | 650.6 / 35.33 tok/s (MTP 90.7%) |
| Agentic 48K 3.5K tool / decode (t2, 512t) | **7.31 s / 27.55 tok/s** (MTP **87.5%**) | — | 6.48 s / 34.01 tok/s (MTP 88.9%) |
| Server peak VRAM (above desktop) | **5,265 MiB** (`5,668` total, `PSI 0.0`) | 5,257 MiB (`5,660` total) | 5,265 MiB (`5,731` total) |

Raw harness outputs in [`bench/qwen4-speed/ledger.jsonl`](../../bench/qwen4-speed/ledger.jsonl) (`20261216-213812-qwen4oblit`
and `20261216-214406-qwen4-ctrl-20261216`). At matched GPU clocks, `qwen4oblit` runs at the exact same speed as
stock `qwen4`, and the grafted stock MTP head keeps **86–94%** acceptance on code.

### Upgraded defaults & thinking-loop fix (`UD-IQ4_XS-fast` + stock sampling + `pi` budget, 2026-12-17)

1. **Zero-C++ lossless repack (`UD-IQ4_XS-fast`, default):** Applying [`repack_qwen4_gguf.py`](../../bench/qwen4-speed/repack_qwen4_gguf.py) (`--merge-gate-up --merge-qkv --bf16-to-f16 --router-f16 --blk40-exps-type q3_K`, `911 → 848` tensors, `BF16/F32→F16` max RMS error `5.5e-10`, GGUF audit `clean`) into `UD-IQ4_XS-fast/` (auto-selected by [`scripts/run-qwen.sh`](../../scripts/run-qwen.sh)) delivered faster prefill/decode and `−88 MiB` lower VRAM on the FP noise floor (`Mean KLD 0.0485`, `Mean Δp -0.026%`, `PPL 1.0084×`; [`kl-fast-vs-orig.txt`](../../bench/qwen4-oblit/raw/kl-fast-vs-orig.txt)).
2. **Optional zero-overhead no-renorm top-7 MoE slice (`MOE_VIEW_K=7`, commit `0c2932dbc`, opt-in only):** Keeps exact top-8 softmax weight scaling (`RENORM=0`, `PPL 1.0082×`, `Mean KLD 0.1111`, [`patches/llama.cpp-qwen4-moe-view-k.patch`](../../patches/llama.cpp-qwen4-moe-view-k.patch)) and pushes greedy 32K decode to **`37.45 tok/s`** and peak VRAM to **`5,590 MiB`** (`−156 MiB`). However, in real multi-step debugging (`pibench` spot-check `4/6` vs `17/18` at `k=8`, `scrape-books` failing at `6,803` tokens / 34 tool calls; and `0/6` vs `3/6` tool calls on a 22K-context C debugging replay), stacking `view_k=7` (`0.111` KLD) on top of abliteration (`0.191` KLD) degraded agentic reliability. Both `qwen4` and `qwen4oblit` therefore default to **full lossless `k=8` (`MOE_VIEW_K=0`)**, with `MOE_VIEW_K=7` kept strictly opt-in.
3. **Thinking-loop & sampling A/B fix (2026-12-17):** Replaying two real 17K–22K-context C debugging turns across 4 arms × 3 stochastic seeds isolated three root causes of multi-thousand-token `<think>` spirals:
   - **OBLITERATUS card sampling (`temp=0.7, top_k=0, min_p=0.08`) hurt BOTH quality AND speed:** Even **stock `qwen4`** dropped from `3/6` clean tool calls (`31.9 tok/s`) to **`0/6` (`6/6` spirals, `28.5 tok/s`)** under card sampling, because `min_p=0.08` at `temp=0.7` pruned `</think>` transitions while `top_k=0` forced a full 248K-vocab CPU logit sort (`−10–12%` tok/s). Switching `qwen4oblit` back to **stock Qwen4 thinking sampling (`TEMP=1.0, TOP_P=0.95, TOP_K=20, MIN_P=0`)** recovered `+10%` decode speed (`28.9 → 31.6–33.0 tok/s`, matching `vk7` + card sampling with zero expert-dropping KLD!).
   - **`pi` `thinkingLevelMap` & `off → high` bug:** Mapping `minimal`/`medium` to `null` hides fake levels so `pi` exposes only Qwen4's real 4 levels (`off`, `low`, `high`, `xhigh`), and adding `"off": "off"` + non-thinking sampling (`temp=0.7, top_p=0.8, presence_penalty=1.5`) fixes an earlier bug where selecting `off` omitted `reasoning_effort` and silently triggered Qwen4's default **`high`** thinking.
   - **Per-level `reasoning_budget_tokens` in [`config/pi-provider.json`](../../config/pi-provider.json):** Capping `low` at `1024` tokens (well above the `~450`-token normal max across 36 `pibench` runs) and `high` at `3072` tokens (leaving `xhigh` unbounded) flipped `qwen4oblit` (`k=8` + stock sampling) on the two real C debugging spiral turns from **`0/6` → `6/6` clean `edit`/`bash` tool calls** (`0/6` spirals, `31.6–33.0 tok/s`).

| Workload (`bench/qwen4-speed/harness.py`, greedy, full GPU boost) | `qwen4oblit` `UD-IQ4_XS` (`171013`) | **`UD-IQ4_XS-fast` `k=8`** (`171347`, default) | `UD-IQ4_XS-fast` + `MOE_VIEW_K=7` (`182905`, opt-in) | Default delta vs orig |
|---|---:|---:|---:|---:|
| Short prefill (`prose[0]`, 42t) | 42.2 tok/s | **50.1 tok/s** | 54.9 tok/s | **+18.7%** |
| Prose decode (3 prompts) | 31.14 / 26.93 / 32.75 | **31.06 / 29.15 / 34.37** | 33.92 / 33.74 / 37.18 | **−0.3% / +8.2% / +4.9%** |
| 16K prefill / decode | 687.8 / 32.10 (86.1% acc) | **700.7 / 34.74** (87.5% acc) | 684.8 / 36.79 (83.5% acc) | **+1.9% / +8.2%** |
| Agentic 32K prefill / decode (t1, 512t) | 678.6 / 34.88 (93.6% acc) | **691.8 / 35.60** (91.0% acc) | 676.7 / 37.45 (92.8% acc) | **+1.9% / +2.1%** |
| Agentic 32K 3.5K tool / decode (t2, 512t) | 584.4 / 33.83 (85.5% acc) | **601.4 / 32.79** (83.5% acc) | 611.5 / 36.54 (83.5% acc) | **+2.9% / −3.1%** |
| Total peak VRAM (incl. desktop) | 5,746 MiB | **5,658 MiB** | 5,590 MiB | **−88 MiB** |

### Quality, KL divergence, vision & stability checks

- **Smoke benchmark** ([`bench/qwen4-oblit/raw/qwen-bench.txt`](../../bench/qwen4-oblit/raw/qwen-bench.txt), thinking ON, card sampling `temp=0.7, min_p=0.08`): `25.9 tok/s` coding+thinking (`81.6%` MTP accept), clean `read` tool call (`100%` MTP accept), `539 tok/s` on 16.2K prefill.
- **Code check** ([`bench/qwen4-oblit/raw/codecheck.txt`](../../bench/qwen4-oblit/raw/codecheck.txt), containerized `--network none`): **doctests pass, 0/500 wrong**, `973` tokens at `27.8 tok/s` (**94.2%** MTP accept; stock `qwen4`: `991` tokens at `27.9 tok/s`).
- **Long-reply leakcheck** ([`bench/qwen4-oblit/raw/leakcheck.txt`](../../bench/qwen4-oblit/raw/leakcheck.txt)): **6/6 clean** — two 4,000-token replies, a 2,349-token `write` tool call (`5,793` chars of HTML args), and `pi`'s real system prompt + 4 tools, with zero leaked control tokens or loops.
- **API contract & prefix cache** ([`bench/qwen4-oblit/raw/api-contract.txt`](../../bench/qwen4-oblit/raw/api-contract.txt)): `reasoning_effort=low`/`high` work, `medium` rejected (confirms `thinkingLevelMap` is required), `100%` multi-turn DeltaNet prefix-cache reuse (`cache_n=155` on turn 2).
- **KL divergence vs. stock `qwen4`** ([`bench/qwen4-oblit/run_kl_vs_stock.sh`](../../bench/qwen4-oblit/run_kl_vs_stock.sh) → [`kl-vs-stock.txt`](../../bench/qwen4-oblit/raw/kl-vs-stock.txt), same `f754e88ba` binary, 8 × 2048 llama.cpp docs): **`Mean PPL(Q)/PPL(base) = 1.0400 ± 0.0106`** (`3.220` vs `3.096`), **`Mean KLD = 0.1905 ± 0.0061`** (median `0.0097`, 99% `2.40`), **`Same top p = 88.12 ± 0.36%`** — similar in distribution shift to `UD-IQ3_XXS` (`0.182` KLD) and smaller than `k=6` (`0.263` KLD).
- **[Vision probe](../vision-probe.md)** ([`bench/qwen4-oblit/run_vision_probe.py`](../../bench/qwen4-oblit/run_vision_probe.py) → [`vision-probe.txt`](../../bench/qwen4-oblit/raw/vision-probe.txt), reusing audited `mmproj-F16.gguf` with `MTMD_ONDEMAND=1`): **100% overall** — **100%** OCR, **100% pixels** bounding boxes (as asked), **100%** understanding, **100%** CAD; **23 s** median (`4.2–5.3 s` GPU image eval, `444` median tokens), and post-image VRAM held flat at **`5,672–5,672 MiB`** across all 12 images (0 MiB idle ViT VRAM, 0 MiB leak).
- **[pibench](../pibench.md)** (sealed `SEALED INTERNET` sandbox, `2026-12-17`):
  - Full 3-repeat batch (`MODELS=qwen4oblit bash bench/run-bench.sh`, **`UD-IQ4_XS-fast`, `k=8`**): **17/18** (`94%` solved, **`160/162 = 99%`** hidden tests, **1.1 min** median — tied for fastest model with stock `qwen4` `low` — `1,621` median out tokens, `0` timeouts / `0` context overflows; [`results.csv`](../../bench/results/results.csv), [`summary.md`](../../bench/results/summary.md)).
  - 1-repeat check on the updated default (**`UD-IQ4_XS-fast`, `k=8`, stock Qwen4 sampling, `low` + `reasoning_budget_tokens=1024`**; [`pibench-fast-stock-rb1024-r1-20261217.txt`](../../bench/qwen4-oblit/raw/pibench-fast-stock-rb1024-r1-20261217.txt)): **`6/6` solved (`54/54 = 100%` hidden tests)** in **`~60 s` median** (`bugfix` 27/27 in 69 s, `cli` 6/6 in 28 s, `feature` 8/8 in 60 s, `login` 3/3 in 61 s, `scrape-books` 5/5 in 72 s, `js-quotes` 5/5 in 24 s; max single-turn thinking `1,554` chars, `0` spirals).
  - Earlier 1-repeat spot-check at **`MOE_VIEW_K=7`** + card sampling ([`pibench-fast-vk7-r1-20261217.txt`](../../bench/qwen4-oblit/raw/pibench-fast-vk7-r1-20261217.txt)): **`51/54` (`94.4%`)**, `4/6` solved (`login` 1/3, `scrape-books` 4/5 in `268 s` / `6,803` tok / 34 tool calls) — why `MOE_VIEW_K=7` was moved back to opt-in.

## Gotchas & knobs

Same knobs and gotchas as [Qwen4-35B-A3B](qwen4-35b-a3b.md#gotchas) (`CTX`, `NCMOE`, `UBATCH`, `MTP`,
`GGML_OP_OFFLOAD_MIN_BATCH`, `KVQUANT`, `QWEN4_LLAMA`, `MTMD_ONDEMAND`), plus:

- **Default sampling matches stock `qwen4` thinking mode (`TEMP=1.0`, `TOP_P=0.95`, `TOP_K=20`, `MIN_P=0`):** The OBLITERATUS card's `TEMP=0.7 TOP_K=0 MIN_P=0.08` caused thinking loops on multi-step debugging and slowed decode 10–12% (full 248K-vocab CPU sort); pass those env vars only if you explicitly want the card preset. `pi`'s `off` level automatically overrides sampling to `temp=0.7, top_p=0.8, presence_penalty=1.5` via [`config/pi-provider.json`](../../config/pi-provider.json).
- **Optional runtime knobs verified on Qwen4 (2026-12-17):**
  - **Active MoE expert count (`MOE_VIEW_K`, default `0` = full `k=8` on both `qwen4` and `qwen4oblit`):** pass `MOE_VIEW_K=7 scripts/llm qwen4oblit` for opt-in `+11.5%` raw decode (`PPL 1.0082×`, `−68 MiB` more VRAM; trades some multi-step debugging reliability), or `MOE_VIEW_K=6` (`+18.3%`, `PPL 1.048×`); optional `QWEN4_MOE_VIEW_K_LAYERS=2-38` keeps `blk.0, blk.1 (PLE), blk.39` at `k=8`.
  - **2× wider sparse attention (`+127 MiB` VRAM):** `EXTRA_ARGS="--override-kv qwen4exp.attention.indexer.top_k=int:4096" scripts/llm qwen4oblit` (fits easily alongside `UD-IQ4_XS-fast`'s `−88 MiB` savings; or `top_k=int:1024` for `+5.6–7.2%` long prefill).
  - **Instant KV-Vault startup pinning (`235.5 ms` restore for ~25K tokens):** `EXTRA_ARGS="--slot-save-path $HOME/.cache/qwen4-vault/slots --cache-ram 1024" scripts/llm qwen4oblit serve` — see [prompt-imprinting-vs-caching.md §3.1](../prompt-imprinting-vs-caching.md#31-pinning-a-book-or-knowledge-vault-in-qwen4s-kv-cache-at-startup).
  - **Optional NVMe symlink for `2.88×` faster cold boot (dual-drive laptops):** If your repo and `models/` sit on a secondary SATA SSD while `/` is an NVMe SSD, copying only the `20.27 GB` `UD-IQ4_XS-fast` Shard 1 + shared `11.52 GB` Shard 2 (`31.8 GB` total) onto the NVMe (e.g. `~/.local/share/qwen4-nvme/`) and symlinking both inside `UD-IQ4_XS-fast/` (plus keeping full backups on the SATA drive) cut measured true cold boot from **`72.21 s` (SATA) → `25.07 s` (NVMe)** with zero hardcoded paths in git (`scripts/llm` uses `stat -Lc %s`, so the RAM guard follows symlinks cleanly). Steady-state decode/prefill is unchanged once warmed.
  - **Revert to un-repacked original shard anytime:** pass `MODEL=models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf` or delete `UD-IQ4_XS-fast/`.
- **Vision projector:** `scripts/llm download qwen4oblit` fetches the audited 0.9 GB `models/qwen4-35b-a3b/mmproj-F16.gguf` via `qwen4vis` (shared with stock `qwen4`; if skipped by running `download-models.sh qwen4oblit` alone, the server degrades gracefully to text-only).
