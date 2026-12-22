# Bonsai 2.5 and Nemotron Lightning, 2026-12-21/22

What we measured before adding [Bonsai 2.5](../../docs/models/bonsai2.5-27b.md) and
[Nemotron 3.5 Lightning](../../docs/models/nemotron-lightning-30b-a3b.md). One run each. The sweep and pibench ran with
the GPU held at 885 MHz (of 2100); the `*-llm-defaults` files are from the next morning, at 1,560 and 1,770 MHz.

| Setup (GPU at 885 MHz) | Decode, tok/s | Prompt, tok/s | File in `raw/` |
|---|---:|---:|---|
| Bonsai 2, 32K | 31.0 | 196 | `bonsai2-32k-plain` |
| Bonsai 2.5, 32K | 30.8 | 195 | `bonsai25-32k-plain` |
| Bonsai 2.5, 20K, batch 256 | 31.1 | 191 | `bonsai25-20k-b256-plain` |
| Bonsai 2.5, 20K, batch 512, depth 1 | 37.8 | 189 | `bonsai25-20k-b512-depth1` |
| Bonsai 2.5, 20K, batch 256, depth 2 | 37.5 | 185 | `bonsai25-20k-b256-depth2` |
| Bonsai 2.5, 20K, batch 256, depth 3 | 31.7 | 185 | `bonsai25-20k-b256-depth3` |
| **Bonsai 2.5, 24K, batch 256, depth 1 (default)** | **39.5** | 186 | `bonsai25-24k-b256-depth1` |
| Bonsai 2.5, 32K, draft head | out of memory, or started without finishing the test | | `bonsai25-32k-*` |
| Qwen4, 64K | 28.4 | 557 | `qwen4-64k` |
| Lightning, experts in RAM | 24.3 | 446 | `lightning-all-ram` |
| Lightning, experts in RAM, depth 1 | 28.6 | 426 | `lightning-all-ram-depth1` |
| Lightning, cache 3300 MiB | 30.6 | 508 | `lightning-cache3300` |
| Lightning, `NCMOE=47`, depth 1 | 31.4 | 462 | `lightning-ncmoe47-depth1` |
| Lightning, `NCMOE=47`, depth 2 | 32.5 | 461 | `lightning-ncmoe47-depth2` |
| Lightning, cache 2300 MiB, depth 1 | 34.2 | 462 | `lightning-cache2300-depth1` |
| **Lightning, cache 2300 MiB, max batch 128, depth 2 (default)** | **36.6** | 471 | `lightning-cache2300-maxbatch128-depth2` |

## Rerun

- Defaults: `scripts/llm bonsai25 serve` (or `lightning`), then `python3 scripts/qwen-bench.py`.
- A sweep row: `CTX=… BATCH=… MTP=… MOE_CACHE=… AB_EXTRA="…" bash bench/new-models-2026-12/ab.sh OUT bonsai25`. `ab.sh` is
  the script the sweep used, when the launcher had no tuned defaults: set `MTP=0` for the rows without a draft head.
- Code check: `python3 scripts/qwen-codecheck.py`. Expert sizes: `expert_sizes.py`, from the repo root.
- pibench: `RAW=$PWD/bench/results/raw-lightning-64k MODELS=lightning MOE_CACHE=auto bash bench/run-bench.sh`;
  `RAW=$PWD/bench/results/raw-bonsai25-mtp-24k MODELS=bonsai25 bash bench/run-bench.sh`, and with `MTP=0` and
  `raw-bonsai25-32k` for the plain file. Stats: `bench/batch_stats.py`, committed as `bench/results/stats-*.txt`.
- Audits: `utils/audit-gguf.py`, output in `audits/`. Bonsai 2.5's 32K recheck is in `bench/recheck/results/2026-12-21/`.
- `fetch-ipv4.sh KEY`: downloads the pinned files over IPv4 when `hf download` hangs on a network with broken IPv6,
  then `download-models.sh` checks the sha256.
