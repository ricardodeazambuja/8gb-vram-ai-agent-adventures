# Qwen4 laptop speed investigation: state

Plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md). Read this file first on any restart.

## Now

- Phase: 0 (measurement harness), runs 2-3 of the baseline in progress
- Next action: when 3 `base` runs are in the ledger, compute noise (`summarize.py --tags base`), write the
  phase 0 section, add checks to `bench/check_numbers.py`, commit. Then phase 1: `phase1_sweep.sh` (no server
  running), then build `../llama.cpp-qwen4-laptop` (branch `qwen4-laptop` = upstream `b344b48b1`) with `build.sh`.

## Findings so far (raw evidence under raw/)

- RAM read bandwidth: best 37.5 GB/s at 5 threads, 22.9 at 1 thread (`raw/membw-*.txt`).
- Routed experts read per token at NCMOE 38: 494 MiB (`raw/bytes_per_token-iq4xs-ncmoe38.txt`): ceiling
  ~72 tok/s at 37.5 GB/s; measured 22-25 tok/s = ~31-35% of bandwidth. Not RAM-bound as assumed.
- The CPU reaches 100 C (throttle point) within ~30 s of every workload (first baseline run). Throttle
  counters added to the sampler from run 3 on.
- CPU MUL_MAT_ID already reads a shared expert once per batch (16x16 blocking), but computes each token's dot
  products separately. Expert gate/up are IQ4_XS (no repacked AVX2 kernel); down are Q4_K (repack exists).
- Our build has `--draft-p-min`, `--spec-type draft-mtp|draft-dflash|draft-dflash2`, `--lazy-mode`,
  `--ple`. Upstream since `df636cd87` (252 commits, `raw/upstream-since-df636cd87.txt`): Qwen4 MTP input
  normalization fix #33778, d2t draft vocabulary for qwen35 MTP #29143, CUDA hc/GDN fusions, sparse FA decode
  for q8_0 KV #33682. MTP depth >= 2 crash #33673 still open.
- Ideas from the two repos: `ideas-sources.md`.

## Waiting on the user (root, via peekexec)

- `dmidecode -t memory` (phase 1.1): timed out 2026-12-12 21:3x (user away). Not essential: measured
  bandwidth (37.5 GB/s) points to dual-channel DDR4-2666 (42.7 GB/s peak). Retry when the user is back.
- `perf` needs root (`perf_event_paranoid` = 4); batch with the above.

## Open questions

- No RAM temperature sensor (hwmon: coretemp, acpitz, pch_cannonlake, nvme).
- No `nsys`; `ncu` needs root (`RmProfilingAdminOnly: 1`).
- RAPL power limits: PL1 200 W, PL2 90 W (firmware): the limit is thermal, not power.
