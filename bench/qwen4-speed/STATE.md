# Qwen4 laptop speed investigation: state

Plan, results and the phase 5 implementation plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md).
Read this file first on any restart.

## Now (2026-12-13)

- **Stage 2 (zero-C++ defaults) implemented, verified, and committed:**
  - `../llama.cpp-qwen4-laptop` checked out to pure upstream branch `qwen4-laptop` (`b344b48b1fd6c54eaaf976d1743f7f0459e5d196`) and rebuilt.
  - Updated `config/llama-builds.conf`, `scripts/run-qwen.sh` (`CTX=65536`, `-ub 4096`, `NCMOE=40`, `MTP=1` with `blk.40` on CPU, `GGML_OP_OFFLOAD_MIN_BATCH=192`; `CTX=131072` auto-steps `-ub 2048`), `bench/qwen4-speed/harness.py` (`llama_commit` fix), and docs (`qwen4-laptop-speed.md`, `models/qwen4-35b-a3b.md`, `llama-cpp-builds.md`, `getting-started.md`).
  - Acceptance (`harness.py --tag stage2-default`, 2 runs, `greedy_check.py`: `all same`, `llama_commit = b344b48b1`):
    prose **28.21 tok/s** (+22%), 16K decode **29.98** (+48%) / prefill **694.09** (2.51×), 32K prefill **680.40** (2.59×) / 3.5K tool **6.01 s** (−64%), 48K code decode **30.96 / 30.17 tok/s** (+93%, 91% draft accept) / 3.5K tool **6.00 s** (−67%); server VRAM peak **5,825–5,885 MiB**; GPU boosted `1,410–1,462 MHz` med (max `1,815 MHz`, `77 °C`, Dell `Balanced` mode).
- **Root checks #1 & #2 done (`raw/root-readonly-20261213.txt`, `raw/root-p1b-p2-20261213.txt`):**
  - RAM: 2 × 16 GB dual-channel dual-rank DDR4-2667 (`42.67 GB/s` theoretical, `37.5 GB/s` = 87.9%); Dell thermal mode is `Balanced` (`Performance` supported).
  - `perf stat`: `IPC = 1.11`, **`dTLB-load-misses = 0.09%`** (huge pages dropped from C2 — AVX2 compute is the real CPU bottleneck).
  - Thermal/turbo (`tg256 r=2`): `Balanced 100%` (`30.18 tok/s`, `1,680 MHz`) == `Performance 100%` (`30.15 tok/s`, `1,680 MHz`) on short bursts; `max_perf_pct=75` **hurt −16%** (`25.33 tok/s`, GPU dropped `1,680 → 1,298 MHz` because slower CPU widens GPU split gaps — CPU turbo cap dropped from C1, and C2 gets a double win!).
- Numbers: `python3 bench/check_numbers.py` and `python3 utils/check_docs.py` both pass.
- Downloads: ~196 GiB of superseded/unused models deleted on 2026-12-13 (disk 268 GiB free, 71% used on `/dev/sda1`); `UD-IQ4_XS` (both shards) and `mmproj-F16.gguf` remain intact.

## Waiting on the user

- Optional: whether to switch Dell thermal mode permanently to `Performance` (loud fans, helps only on multi-minute sustained soak; currently left in `Balanced`).
- Remaining Stage 2 guardrails: full `pibench` (`high` and `low` thinking) and vision probe on the new defaults.
- **Stage 3 (custom C++/CUDA/AVX2):** Ready to start in order of measured ROI: **C2** (Coffee Lake AVX2 repacked multi-token `IQ4_XS`/`Q4_K` `MUL_MAT_ID` — no huge pages, no hard `taskset`) → **C5** (shared MTP compute buffer, −1.34 GiB VRAM) → **C3** (async shared-expert overlap) → **C4** (double-buffered / layer-first PCIe prefill).
