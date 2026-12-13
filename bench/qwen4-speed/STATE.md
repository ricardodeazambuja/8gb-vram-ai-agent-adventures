# Qwen4 laptop speed investigation: state

Plan, results and the phase 5 implementation plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md).
Read this file first on any restart.

## Now (2026-12-13)

- **Stage 2.5 (zero-C++ defaults) implemented, verified, and committed:**
  - `../llama.cpp-qwen4-laptop` at pure stock upstream `b344b48b1fd6c54eaaf976d1743f7f0459e5d196` (branch `qwen4-laptop`, `pin_check` green); Dell SMBIOS thermal mode set to **`Performance`**.
  - `scripts/run-qwen.sh` defaults for `qwen4`: `CTX=65536`, `-ub 4096`, `NCMOE=40`, `MTP=1` (**`--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`**, **`blk.40` MTP experts on GPU**), `GGML_OP_OFFLOAD_MIN_BATCH=192`; `CTX=131072` opt-in auto-steps `-ub 2048` (`6,289 MiB` total / `1,498 MiB` free at startup).
  - Acceptance (`stage2p5-default`, 2 full runs, `greedy_check.py stage2p5-default --ref stage2-default`: **`all same`**, 8/8 identical):
    - Prose decode: **29.77 tok/s** (+29.0% vs `base`)
    - 16K decode / prefill: **32.12 / 699.10 tok/s** (+58.0% / 2.53×)
    - 32K prefill / 3.5K tool: **686.08 tok/s / 5.85 s** (2.61× / −64.6%)
    - 48K code decode (t1 / t2) / 3.5K tool: **33.29 / 32.13 tok/s** (+107.8% / +104.9%, 2.08×!) / **5.94 s** (−66.9%, 3.02× faster)
    - Server VRAM peak: **5,265 MiB** (`5,731 MiB` total — **−538 MiB below `base`**, **−620 MiB below Stage 2**); GPU SM `1,530–1,545 MHz` med, max `73–74 °C`.
- **Pre-Stage-3 validation suite completed (4 tests):**
  - **C5 VRAM goal solved with zero C++:** `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0` reclaimed `~1,020 MiB` (`1,112 → 167 MiB` MTP compute, `160 → 85 MiB` draft KV), fitting `blk.40` (`528 MiB`) on GPU with `−560 MiB` net VRAM savings.
  - **C2 CPU hotspots pinned (`perf record`):** Excluding OpenMP spin (`36.96%` `n=1`, `25.80%` `n=2`), **`ggml_vec_dot_iq4_xs_q8_K` (`47.01%`) + `ggml_vec_dot_q4_K_q8_K` (`22.95%`)** are **96%+ of all CPU matmul compute** (`quantize_row_q8_K < 0.5%`). ABBA proved both `--poll 0` (−8.7%) and `GOMP_SPINCOUNT=0` (−24.2%) hurt via CPU-gap → GPU-downclock; keep default spin and test `GGML_OPENMP=OFF` in Stage 3.
  - **10-min `sustain` (`stage2p5-perf-sustain`, Dell `Performance`):** 33 turns (vs 26), **`28.72 tok/s`** median (+23.3%), zero 10-min fade (`29.16 → 28.72`), steady `1,290 MHz` GPU at `73–75 °C`, `3,109 MHz` CPU, `5,243 MiB` server VRAM peak.
- Numbers: `python3 bench/check_numbers.py` and `python3 utils/check_docs.py` both pass.
- Downloads: ~196 GiB of superseded/unused models deleted on 2026-12-13 (disk 268 GiB free, 71% used on `/dev/sda1`); `UD-IQ4_XS` (both shards) and `mmproj-F16.gguf` remain intact.

## Next / waiting on the user

- **Stage 2.5 guardrails:** Full `pibench` (`high` vs `low` thinking) and vision probe on the new defaults.
- **Stage 3 (custom C++/AVX2 — starting directly at C2, C5 C++ skipped!):**
  1. Quick A/B of `GGML_OPENMP=OFF` (native `ggml_threadpool` spin-polling vs `libgomp` team entry/exit overhead).
  2. **C2:** Coffee Lake AVX2 repacked + multi-token (`M=1,2,4`) `MUL_MAT_ID` for `ggml_vec_dot_iq4_xs_q8_K` (67% of matmul) and `ggml_vec_dot_q4_K_q8_K` (33% of matmul).
  3. Only after C2: CUDA-event GPU op profile → decide on **C3** (async overlap) vs **C4a** (double-buffered PCIe prefill, now comfortably fitting in VRAM thanks to −560 MiB saved!).
