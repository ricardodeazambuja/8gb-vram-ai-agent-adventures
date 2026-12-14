# Qwen4 laptop speed investigation: state

Plan, results and the phase 5 implementation plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md).
Read this file first on any restart.

## Now (2026-12-13)

- **Stage 2.5 quality guardrails PASSED (on stock upstream `b344b48b1`, Dell `Performance`, sealed Docker firewall):**
  - **`pibench` `high`** (`raw/pibench-stage2p5-high.txt`): **17/18 solved**, **161/162 hidden tests (99%)**, median **1.2 min** (−25% vs `1.6 min` on 2026-12-04), 0 timeouts, 0 API errors, 178 tool calls, 3.1K thinking chars/job, peak ctx `24,929` (only miss: `login-goodreads r1` 2/3).
  - **`pibench` `low`** (`raw/pibench-stage2p5-low.txt`): **18/18 solved**, **162/162 hidden tests (100%)**, median **1.1 min**, total batch **32% faster** (`24.5` vs `36.0 min`), 0 timeouts, 0 API errors, 135 tool calls, 19 tool errors (vs 27), 1.5K thinking chars/job, peak ctx `13,886`.
  - **Vision probe** (`raw/vision-stage2p5.txt`, `vision_stage2p5.py`): **100% overall** any format (OCR 100%, Understanding 100%, CAD 100%, Boxes 100% any format / 73% pixels as asked; median **34 s** vs `37 s`, 414 tok).
- **Stage 3 — C2 Coffee Lake AVX2 `MUL_MAT_ID` + `GGML_OPENMP=OFF` implemented, verified, and pinned:**
  - `../llama.cpp-qwen4-laptop` on local branch **`qwen4-c2-avx2`** at commit **`2a2acdc4c294cd1874991202223340e070567c20`** (3 files, `+358/-1` on top of upstream `b344b48b1`), built with `-DGGML_OPENMP=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON`, pinned in `config/llama-builds.conf` (`scripts/llm qwen4` `pin_check` green).
  - **In-place zero-repack design:** Works directly on mmapped `CPU_Mapped` `block_iq4_xs` and `block_q4_K` experts (0 extra RAM, preserves full ~700 tok/s CUDA `-ub 4096` prefill). Combines `NR=1` sequential DRAM stream per core for `M=1` (256-bit `vpshufb`, 7-op vectorized 8-scale decode, hoisted `Q4_K` `q8s`), compile-time specialized zero-spill `M=2,3,4` multi-token kernels, and `chunk_size=64` for `nr1<=4`.
  - **Correctness & lossless KL guardrail:**
    - `test-backend-ops test -o MUL_MAT_ID -b CPU -p "type_a=(iq4_xs|q4_K)"`: **162/162 passed**.
    - `kl_check.sh stage3-c2` (`raw/kl-stage3-c2.txt`, 100% CPU path `-ncmoe 40 -b 64 -ub 64`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, 16,384 tokens vs `base.kld`): **`PPL(Q)/PPL(base) = 0.9919 ± 0.0047`**, **`mean KLD = 0.0447 ± 0.0015`** (on the `0.040–0.041` FP noise floor of `base-ub512`/`up1213`), `99% KLD = 0.623`, **`same top = 94.2%`**.
  - **ABBA `llama-bench` (`raw/c2-abba-20261213.txt`, Dell `Performance`, `NCMOE 40`):**
    - `stock-omp` → `stock-noomp` → **`c2-v4`**: `pp32` `86.53 → 86.35 → 95.45` (**+10.3%**), `pp64` `97.52 → 99.26 → 104.14` (**+6.8%**), `tg256` `26.22 → 29.15 → 29.64` (**+13.0%** vs `stock-omp`, GPU SM `1,358 → 1,590 → 1,628 MHz`).
  - **Acceptance (`stage3-c2`, 2 full runs, `greedy_check.py stage3-c2 --ref stage3-c2`: `all same`, `llama_commit=2a2acdc4c`, `dirty=False`):**
    - Prose decode / short-turn TTFT: **`32.94 tok/s`** (**+10.6%** vs Stage 2.5, **+42.8%** vs `base`; peak prompt `36.20 tok/s`) / **`507.3 ms`** (**−11.1%** vs Stage 2.5, **2.28×** faster than `base`)
    - 16K decode / prefill: **`33.68 / 698.81 tok/s`** (**+4.9%** decode vs Stage 2.5, **+65.7%** / **2.53×** vs `base`)
    - 32K prefill / 3.6K tool: **`687.98 tok/s / 6.03 s`** (`t1` decode `35.41`, `t2` `34.39 tok/s`)
    - 48K code decode (512 tok, t1 / t2) / tool: **`35.33 / 34.01 tok/s`** (**+6.1% / +5.9%** vs Stage 2.5, **+120.5% / +116.9% = 2.21× / 2.17× vs `base`!**) / **`6.48 s`** on `4,010` tok (`618.8 tok/s`, **+5.1%** per-token vs Stage 2.5's `588.7 tok/s`)
    - Peak VRAM: **`5,265 MiB` server (`5,731 MiB` total)** — zero extra RAM or VRAM; GPU SM **`1,560–1,598 MHz`** med (up from `1,530–1,545 MHz` in Stage 2.5), max `76–77 °C`.
- **Stage 3 — On-Demand GPU Vision Encoder (`MTMD_ONDEMAND=1`, `f754e88ba`) implemented, verified, and pinned:**
  - `../llama.cpp-qwen4-laptop` on branch **`qwen4-c2-avx2`** at commit **`f754e88ba79a1800b984c61905a9b301f0a1eb32`** (`2a2acdc4c` + `f754e88ba`, 3 files in `tools/mtmd/`, `+159/-27`), pinned in `config/llama-builds.conf` and enabled by default for `qwen4` in `scripts/run-qwen.sh` (`MMPROJ_GPU=1`, `MTMD_ONDEMAND=1`).
  - **0 MiB idle VRAM/RAM:** Startup idle `5,749 MiB` VRAM (`2,037 MiB` free), `20,050 MiB` RSS (−1.2 GiB vs pinned CPU ViT). Stages `mmproj-F16.gguf` onto `CUDA0` per image (~315 ms load + 0.4–1.4 s Tensor Core ViT) and immediately frees all VRAM before LLM prefill/decode; automatically falls back to ephemeral CPU if free VRAM is tight (verified with `MTMD_ONDEMAND_HEADROOM_MIB=3500`).
  - **12-image vision probe (`raw/vision-stage3-ondemand.txt`):** Median time cut **2.1×** (`34 s → 16 s`), prompt+image eval `3.8–5.1 s` (vs `10.9–22.4 s` CPU), decode **`33.6–36.7 tok/s`** right after every image (avoiding the `13.7 tok/s` VRAM-spill drop of permanently pinned GPU ViT), post-image VRAM steady **`5,825–5,861 MiB`** across all 12 images (zero leak), OCR 100%, CAD 100%, **89% pixels**, 95% overall.
- Pi default thinking level: `config/pi-provider.json` now maps `qwen4-35b-a3b` `medium → low` (synced to `~/.pi/agent/models.json`; `high` and `xhigh` remain selectable).
- Numbers: `python3 bench/check_numbers.py` and `python3 utils/check_docs.py` both pass.
- Downloads: ~196 GiB of superseded/unused models deleted on 2026-12-13 (disk 268 GiB free, 71% used on `/dev/sda1`); `UD-IQ4_XS` (both shards) and `mmproj-F16.gguf` remain intact.

## Next / optional follow-ups (waiting on the user)

- **Stage 3 — C3 vs C4a decision:** Run a 5-min CUDA-event per-op GPU breakdown on `2a2acdc4c` (MTP1 + GPU `blk.40`) to decide whether **C3** (async CPU/GPU intra-layer overlap for `shexp` + pinned spin sync) or **C4a** (double-buffered PCIe H2D upload for prefill, fitting comfortably in the `~2 GiB` VRAM headroom) has higher ROI next.
