# Qwen4 laptop speed investigation: state

Plan, results and the phase 5 implementation plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md).
Read this file first on any restart.

## Now (2026-12-13)

- Phases 0-4 done and committed; phase 5 (the plan, 6 items) written, plus plan review annotations (A1–A9),
  hardware-specific custom-software roadmap (C1–C7), diagnostic probe runbooks (P1a–P3), and **non-root probe
  results** added to [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md). Nothing of phase 5 or C1–C7 is
  landed in repo configs/code yet.
- Key non-root probe results (2026-12-13, Chrome closed: 28.5 GiB RAM / 7.1 GiB VRAM free):
  - GPU boosts freely to `1,605–1,815 MHz` (`60–90 W`) right now without root: plain `llama-bench` `NCMOE 40` hit
    `29.59 tok/s` (`33.27` at `NCMOE 32`); boosted split is `18.7 ms` CPU (55%) vs `15.1 ms` GPU (45%), flipping the
    primary decode bottleneck to the CPU (`C2`)!
  - `GGML_OP_OFFLOAD_MIN_BATCH=192` speeds up short turns `2.39×` (`pp32`: 842→352 ms), `1.77×` (`pp64`: 1,078→608 ms),
    `1.20×` (`pp128`: 1,295→1,075 ms).
  - Live 5-turn Pi simulation (`64K`, `-ub 4096`, `MTP1`, `NCMOE 40`, `offload=192`, `--mmproj`, `temp=1.0`, thinking ON):
    `28.1–32.5 tok/s` code/tool decode, `640–669 tok/s` 14.6K prefill, `0.71–0.75 s` short-turn TTFT, **100.0% DeltaNet
    prefix-cache reuse** across all 5 turns, `73–100%` MTP acceptance, clean multimodal image turn; peak VRAM `5,825 MiB`
    server (`+1,338 MiB` MTP buffer at `-ub 4096`), peak RSS `24,950 MiB` during big CPU image encode.
  - CPU `MUL_MAT_ID` at `n=4/8` collapses in GFLOPS for BOTH `q4_K` (`210 → 138 GFLOPS`) and `iq4_xs` (`164 → 131 GFLOPS`),
    making **C2** (repacked multi-token AVX2 kernel) even higher ROI; hard `taskset -c 0-5` pinning was slower (`27.8 tok/s`).
- Numbers: `python3 bench/check_numbers.py` (qwen4-speed sections) recomputes every figure in the doc from
  ledger.jsonl and raw/.
- Builds: ../llama.cpp-qwen4-laptop is on branch `qwen4-laptop-mtp-shard` (upstream b344b48b1 + two loader probe
  commits that act only when an MTP block is passed with --shard), tests enabled for test-backend-ops.
  ../llama.cpp-sync1204 untouched (the A/B baseline).
- Downloads: the ~23 GB of unused Phase 4 probe downloads (`UD-IQ3_XXS`, Unsloth MTP Q8_0 + DFlash, CodeMTP BF16)
  and other superseded Tier 1/2/3 models (`flint`, `bonsai2`) were deleted on 2026-12-13 (disk now 268 GiB free,
  71% used on `/dev/sda1`); `UD-IQ4_XS` (both shards) and `mmproj-F16.gguf` remain intact.

## Waiting on the user

- Root-only probes (when at desk for `peekexec`, which timed out earlier):
  - `bench/qwen4-speed/root_readonly.sh` (`dmidecode` + `smbios-thermal-ctl -i/-g`),
  - P1b CPU `max_perf_pct=75` sustain check (to stop warm GPU clock drift from `1,755 → 1,305 MHz`),
  - P2 `sudo perf stat` dTLB check (`perf_event_paranoid = 4`).
- Ready to implement whenever approved:
  - **Stage 2 (zero-C++ wins):** switch Qwen4 to upstream (`run-qwen.sh` + `config/llama-builds.conf`), 64K default
    (`-ub 4096` or `2048` + `MTP1` + `GGML_OP_OFFLOAD_MIN_BATCH=192`), `harness.py` `llama_commit` fix, plus `pibench`
    check (`low` vs `high` thinking).
  - **Stage 3 (custom C++/CUDA/AVX2):** **C2** (repacked multi-token `IQ4_XS`/`Q4_K` AVX2 `MUL_MAT_ID`) is now #1 decode
    priority at boosted clocks, followed by **C5** (shared MTP compute buffer, −1.34 GiB VRAM), **C3** (async shared-expert
    overlap), and **C4** (double-buffered / layer-first PCIe prefill).
