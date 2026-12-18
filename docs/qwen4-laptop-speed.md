# 🧭 Qwen4-35B-A3B on this laptop: optimization report & plan

Started 2026-12-12. **Status: completed & shipped as `scripts/llm qwen4` default (2026-12-13) — phases 0–4, Stage 2 / 2.5 zero-C++ defaults, Stage 3 C2 (`GGML_OPENMP=OFF` + in-place AVX2 `MUL_MAT_ID`, `2a2acdc4c`), and Stage 3 On-Demand GPU Vision (`MTMD_ONDEMAND=1`, `f754e88ba`) all verified lossless; follow-up Track B2b opt-in `QWEN4_MOE_VIEW_K` (`0c2932dbc`, 2026-12-17, off by default on both `qwen4` and `qwen4oblit`) is pinned on top in [`config/llama-builds.conf`](../config/llama-builds.conf).** Run state: [`bench/qwen4-speed/STATE.md`](../bench/qwen4-speed/STATE.md).

> **Quick links:** [Final results (Stage 3 C2)](#stage3-c2) · [On-Demand GPU Vision (`MTMD_ONDEMAND=1`)](#stage3-ondemand-vit) · [Rebuild & install](models/qwen4-35b-a3b.md#install--run) · [Patch](../patches/llama.cpp-qwen4-c2-avx2.patch)

<p align="center">
  <a href="qwen4-laptop-speed-infographic.png"><img src="qwen4-laptop-speed-infographic.png" alt="Qwen4-35B-A3B laptop optimization monograph: eight lossless improvements taking 48K code decode 16.02 to 35.33 tok/s (2.21x), 16K prefill 276.5 to 698.8 tok/s (2.53x), short turn TTFT 1,155 to 507 ms (2.28x), 12-image vision median 36.7 to 15.6 s (2.36x) with 0 MiB idle ViT VRAM, and server peak VRAM down 538 MiB." width="100%"></a>
</p>

Projects like [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (RTX 3060 12 GB + 16 GB RAM) and
[qwen4-vulkan-880m](https://github.com/enruben/qwen4-vulkan-880m) (Radeon 880M iGPU + 64 GB DDR5) tune
llama.cpp for one machine and one model. The 880M repo reports 19 → 42–47 tok/s code decode in agentic
sessions on the same model. This plan finds out what a build tuned for **this** laptop could gain, and in
what order to do it. Its output is an **implementation plan**, written only after phases 0–4 below.

Rules that hold for every phase: ideas only, no code or binaries from other repos
([ideas-not-code]); every new GGUF goes through [security.md](security.md) before it loads; never load
Qwen4 while a download runs (oomd); every number comes from a committed script plus committed raw output
([reproduce.md](reproduce.md)).

## The machine and the starting point

| | |
|---|---|
| GPU | RTX 2070 Max-Q, 8 GB, SM75 (Turing: no FP8/FP4 hardware) |
| CPU | i7-8750H, 6 cores / 12 threads |
| RAM | 32 GB (type, channels and real bandwidth: phase 1) |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS, build `adventures-sync-2026-12-04` |
| Today | 25.3 tok/s decode, 273 tok/s prefill at 16K, NCMOE 38, `-ub 1024`, q8_0 KV, 128K context ([model page](models/qwen4-35b-a3b.md#our-numbers)) |
| Already tried | expert cache 1100 MiB: 25.5 tok/s, prefill 159; MTP depth 1: 24.7 tok/s (90% acceptance, but twice the expert reads) |

Working hypothesis, to be tested and not assumed: decode is bound by the CPU reading routed experts from RAM.

## What "better" means (fixed before measuring)

Primary metrics, all from the phase 0 workloads:

1. **Code decode** in an agentic session at 32K context (tok/s);
2. **Time to first token after a ~3.5K-token tool result** at 32K context;
3. **Prose decode** with a short prompt (tok/s, median);
4. **Prefill** at 16K (tok/s).

Guardrails that every change must respect:

- Output quality: greedy output token-identical to the baseline on the fixed prompts, or, for a change that
  can't be (other precision, other quant, k=4 routing), KL divergence on a fixed text no worse than a stated
  bound, plus pibench ≥ 17/18;
- RAM ≤ about 21 GB RSS, VRAM inside the daytime budget (~1.7 GB taken by the desktop);
- 128K context still available (a smaller context may be offered as a separate profile).

## Phase 0: measurement harness (before any change)

Without a harness, the gains reported below can't be compared with ours.

- **Workloads**, committed under `bench/qwen4-speed/workloads/`: short prose prompts; decode after a 16K prompt;
  an agentic session like the 880M repo's (real source files as `read_file` results, ask for code, append a
  ~3.5K tool result, ask again) at 32K and 48K; a pibench run.
- **Protocol:** server restarted for each run, ABBA order for A/B pairs, ≥ 3 samples, median and spread.
- **Thermals:** log CPU package temperature, CPU clock, GPU clock and temperature, and power source every
  second during each run. Find out whether this laptop throttles (the 880M repo lost up to 40% to hot RAM)
  and set a cool-down rule.
- **Ledger:** one JSON line per run (git hash of both repos, build flags, server flags, workload, metrics,
  thermals, time of day) in `bench/qwen4-speed/ledger.jsonl`.
- **Exit:** the harness reproduces 25.3 ± noise tok/s decode and 273 ± noise prefill, and we know the
  run-to-run noise. A change smaller than the noise counts as no change.

### Phase 0 result (2026-12-12): done

The harness is [`bench/qwen4-speed/harness.py`](../bench/qwen4-speed/harness.py). One run starts the server
in its own systemd scope, samples temperatures, clocks, throttle counters, VRAM and memory pressure every second,
runs the workloads and appends a line to [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl). Every request is
greedy with thinking off, sent as token ids, so the prompt is identical across configs. The long contexts are
llama.cpp source files read at a fixed commit (`7fd00690b`). The agentic session reads 8 files as `read_file` tool
results up to 32K or 48K tokens, asks for 512 tokens of C++, then adds a 3,497-token tool result and asks again.

Baseline: launcher defaults (NCMOE 38, `-ub 1024`, q8_0 KV, 128K context), 3 runs, server restarted each time:

| Metric | Median | Spread (max − min) |
|---|---:|---:|
| Prose decode | 23.29 tok/s | 5.9% |
| Decode after a 16K prompt | 20.51 tok/s | 3.8% |
| Prefill, 16K prompt | 276.46 tok/s | 1.6% |
| Agentic 32K, code decode (turn 1) | 17.71 tok/s | 3.4% |
| Agentic 32K, prefill of the first prompt | 263.01 tok/s | 1.3% |
| Agentic 32K, time to process the 3,497-token tool result | 16.53 s | 0.8% |
| Agentic 48K, code decode (turn 1) | 16.03 tok/s | 3.1% |
| Agentic 48K, prefill of the first prompt | 225.63 tok/s | 1.5% |
| Agentic 48K, time to process the tool result | 17.95 s | 0.0% |

- **Reproduces the old numbers:** 276 vs 273 tok/s prefill. Decode is lower than the old 25.3 because that one
  was sampled with thinking on; this one is greedy with thinking off.
- **Greedy output is identical in all 3 runs** (every reply, [`greedy_check.py`](../bench/qwen4-speed/greedy_check.py)).
  A config whose text differs from these has changed the computation.
- **Noise rule:** a decode change under 6% or a prefill / time-to-first-token change under 3% is no change. An
  effect under 10% needs an ABBA pair before it counts.
- **Heat:** the CPU package reaches 100 °C, its throttle point, within about 30 s of every workload, and is
  throttled 57% of the time during prose decode and 16–36% during the agentic sessions ([`thermals.py`](../bench/qwen4-speed/thermals.py)).
  There is no RAM temperature sensor. Cool-down rule: each workload starts with the package at ≤ 60 °C. The firmware
  power limits are 200 W / 90 W (PL1 / PL2), so the limit is heat, not power.
- **VRAM:** peak 6,178 MiB in total, of which 374–375 MiB was the desktop's (measured at night), so the server
  uses ~5.8 GB. With the ~1.7 GB the desktop takes by day, that's ~7.5 of 8 GB: it fits.

## Phase 1: where the time goes

Questions, each with the evidence that answers it:

| # | Question | How |
|---|---|---|
| 1.1 | What RAM bandwidth does the CPU really get, and with how many threads? | memory bandwidth test (read-only, 1–12 threads); `dmidecode` for type and channels (needs peekexec) |
| 1.2 | How many bytes are read from RAM per decoded token? | from the tensor table: 8 routed experts × 38 CPU layers × expert size, plus the n-gram rows from disk; script it like `bench/qwen4/gpu_size.py` |
| 1.3 | What is the decode ceiling then? | 1.1 ÷ 1.2. If 25.3 tok/s is near it, only fewer bytes per token help (smaller quant, k=4, grouped verify). If far below, the CPU kernels or threading are leaving speed on the table |
| 1.4 | How does one token's time split between CPU experts, GPU layers, transfers and sync? | `perf` on the CPU side, `nsys` on the GPU side, per-op timings from llama.cpp (`GGML_SCHED`/eval callback). GPU counters (`ncu`, CUPTI) need root today: the driver reports `RmProfilingAdminOnly: 1`. Either run `ncu` through peekexec, or set `NVreg_RestrictProfilingToAdminUsers=0` in a modprobe file (needs a module reload, so a reboot) |
| 1.5 | Does the n-gram table read from disk (lazy mode) cost decode time? | page-cache hit rate and disk reads per token during decode |
| 1.6 | Where does prefill time go at 16K and after a tool result? | same tools; expert weights copied over PCIe vs computed on the CPU, attention share, compute buffer size |
| 1.7 | How do these change with heat over a 10-minute session? | phase 0 thermal log |

**Exit:** a committed breakdown with a ceiling for decode and for prefill. This is what ranks the ideas in
phase 3.

### Phase 1 result (2026-12-12)

Scripts and raw output: [`membw.c`](../bench/qwen4-speed/membw.c), [`bytes_per_token.py`](../bench/qwen4-speed/bytes_per_token.py),
[`pcie_bw.py`](../bench/qwen4-speed/pcie_bw.py), [`phase1_sweep.sh`](../bench/qwen4-speed/phase1_sweep.sh) (`llama-bench`
tg128 sweeps), and [`phase1_model.py`](../bench/qwen4-speed/phase1_model.py), which derives every number below
from them ([its output](../bench/qwen4-speed/raw/phase1-model.txt)).

**The hypothesis was wrong: decode is not bound by RAM bandwidth.**

| Measured | Value |
|---|---|
| RAM read bandwidth (1.1) | 37.5 GB/s best (5 threads), 22.9 GB/s from 1 thread: dual-channel DDR4 (`dmidecode` needs root, not run yet) |
| Routed expert bytes per token (1.2) | 494 MiB (8 experts × 38 CPU layers; one expert 1.6–2.1 MiB) |
| Decode ceiling from RAM (1.3) | 72 tok/s; we get 23–24 (`llama-bench`), a third of it |
| PCIe (1.6) | Gen3 x8: 6.5 GB/s host to GPU, 6.6 back; a small round trip 32 µs |

Where a 42 ms decode step goes (1.4):

- **CPU experts, ~18 ms.** Moving 8 expert layers from the CPU to the GPU (NCMOE 38 → 30) saves 0.47 ms a layer, so
  the 38 CPU layers cost ~18 ms. While they run they read at ~29 GB/s, 78% of the RAM's best. More threads stop
  helping at 3 (21.3 tok/s at 3, 23.2 at 6, 23.4 at 12). One thread gets 11.4 tok/s, reading only 5.9 GB/s, so a
  single thread is limited by compute.
- **Everything else, ~24 ms**, and the GPU is busy about 22 ms of it (52% utilization during prose decode). The
  token's graph has 5,510 nodes in 78 splits: each layer goes GPU → CPU experts → GPU. CUDA graphs are captured
  and reused for every split ([debug log summary](../bench/qwen4-speed/raw/phase1-cuda-graphs-summary.txt)), and turning them
  off changes nothing (23.6 vs 22.6 ± 2.4 tok/s), so CPU launch overhead isn't it. The PCIe hops cost ~1.2 ms a
  token (38 × 32 µs). That leaves GPU work: thousands of small kernels per token. **The GPU runs at 885 MHz**
  (max 2,100) at ~40 W of its 80 W limit, with no throttle reason reported: its clock governor sees a GPU that
  idles half the time, waiting for the CPU.
- **No effect:** `--poll` 0/50/100 (23.8 / 23.7 / 23.6 tok/s), `--repack` off/on (23.8 / 23.1).
- **How the CPU does a 2-token batch:** `MUL_MAT_ID` groups the tokens by expert and works through each
  expert in 16-row blocks, so an expert two tokens share is read from RAM once, but each token's dot products are
  computed separately. The gate/up experts are IQ4_XS (no repacked AVX2 kernel); the down experts are Q4_K.

So decode has two halves of similar size. The GPU half is the bigger one, and nothing has worked on it so far.

**Prefill is PCIe-bound (1.6).** For a batch of ≥ 32 tokens, llama.cpp copies every CPU-held expert to the GPU and
computes there: ~18.8 GB per ubatch, 2.9 s at 6.5 GB/s. At `-ub 1024`, 16K tokens need 15.6 ubatches, 45 s of
copying, which caps 16K prefill at ~354 tok/s; we measure 276. `-ub 2048` would raise the cap to ~708 tok/s,
`-ub 4096` to ~1,416, if the compute buffer fits in VRAM (`-ub 2048` didn't fit at 128K context).

## Phase 2: what is already upstream or already ours

Several ideas from the two repos may already exist in a newer llama.cpp or in our fork. Before planning
any patch:

- List what the 2026-12-04 build already has: MTP (`--spec-type draft-mtp`), lazy mode, expert cache,
  `--moe-cache-max-batch`, any draft probability threshold (`--draft-p-min` or similar), sparse attention
  in prefill, op fusions for Gated DeltaNet and hyper-connections.
- Check upstream since `df636cd87` for the same, and for Turing-specific kernels.
- Check upstream issue #33673 (MTP crash at draft depth ≥ 2): fixed or not.

**Exit:** a table of ideas with "already have", "upstream since X", or "needs a patch".

### Phase 2 result (2026-12-12)

| Idea | Status |
|---|---|
| MTP drafting (`--spec-type draft-mtp`), probability cutoff (`--spec-draft-p-min`), DFlash / DFlash2 drafters (`-md`, `draft-dflash`, `draft-dflash2`) | already have (2026-12-04 build) |
| n-gram table read from disk on demand (`--lazy-mode auto`), extra shards (`--ple` / `--shard`) | already have |
| Expert cache (`--moe-cache-mib`), thread / poll / affinity flags | already have; no gain here (phase 1) |
| Qwen4 MTP fixes: hidden input normalized over the full hc × n_embd width (#33778), `eh_proj` as one matmul (#33702) | upstream since 2026-12-05 |
| CUDA fusions for Qwen4: hyper-connection pre/post weights (#34052), SIGMOID → SCALE → HC_POST (#33707), Gated DeltaNet conv state and prologue (#33868, #34076) | upstream since 2026-12-07/09 |
| Sparse flash-attention decode for a q8_0 KV cache (#33682); QSA selection through K/V row lists (#33007) | upstream since 2026-12-07/10 |
| A separate MTP head as an extra shard (Unsloth ships them under `MTP/`) | upstream (`common/download.cpp` treats `mtp-*` files as shards) |
| d2t trimmed draft vocabulary | upstream for `qwen35` / `qwen35moe` only (#29143); **needs a patch** for `qwen4exp` and a d2t tensor |
| Verify batch grouped by expert | CPU: **already has** the shared reads (phase 1); the GPU path isn't used for experts during decode |
| MTP draft depth ≥ 2 | **broken upstream** (#33673, CUDA illegal memory access, still open on 2026-12-12) |

The full list of upstream commits since `df636cd87` that touch these areas is in
[`raw/upstream-since-df636cd87.txt`](../bench/qwen4-speed/raw/upstream-since-df636cd87.txt).

**Upstream `b344b48b1` against our 2026-12-04 build** (branch `qwen4-laptop`, built with
[`build.sh`](../bench/qwen4-speed/build.sh); 2 runs against 4, interleaved):

| Metric | Ours | Upstream | Change |
|---|---:|---:|---:|
| Prose decode | 23.07 tok/s | 24.15 | +4.7% (noise) |
| Decode after a 16K prompt | 20.33 | 22.99 | +13.1% |
| Agentic 32K code decode | 17.67 | 22.84 | +29.3% |
| Agentic 48K code decode | 16.02 | 22.56 | +40.8% |
| Agentic 32K / 48K, time for the tool result | 16.53 / 17.95 s | 14.35 / 14.48 s | −13.2% / −19.3% |
| Prefill 16K / 48K | 276.45 / 225.68 | 281.09 / 270.89 | +1.7% / +20.0% |

Decode no longer slows down as the context grows: on upstream it's 22.4–24.2 tok/s from short prompts to 48K.
That is the sparse attention decode path. Its VRAM peak is lower too: 5,775–5,896 vs 6,177–6,178 MiB in total, desktop included.
The greedy text differs from ours in every reply, from a few dozen characters in, as new kernels give slightly
different numbers; the replies read as equally sensible. A KL-divergence check against our build is the
quality guardrail for adopting it (phase 4).

A `llama-bench` decode probe ([`probe_build_clock.sh`](../bench/qwen4-speed/probe_build_clock.sh)) gave
24.62 vs 23.03 tok/s for the same pair, and confirmed the GPU stays at 885 MHz on both builds. Setting the GPU's
PowerMizer mode to "prefer maximum performance" failed (`nvidia-settings`: Unknown Error, the GPU only renders
offloaded work here). Reading the firmware's thermal mode (`smbios-thermal-ctl`) needs root: queued.

## Phase 3: the idea list

Collect candidates from: the two repos above (read their docs and `optim/PLAN.md` / benchmark pages, ideas
only); the entries already in [up-next.md](up-next.md) (k=4 routing with the "Watch Your Norms" rescale,
UD-IQ3_XXS, Strata, Kintsugi-27B, llama-modchip, the inference-optimisation skill, looped middle layers,
shorter thinking); and anything phase 1 points to.

Starting list (to be checked, not trusted):

| Idea | Source | Targets | Lossless? |
|---|---|---|---|
| Fewer expert bytes: UD-IQ3_XXS (14.4 vs 17.7 GB of experts) | Unsloth | decode | no: quality check |
| k=4 routing with the Eq. 4 rescale | arXiv 2612.13386 | decode | no: quality check |
| Draft rule: 1 token, then more only while p ≥ 0.35 | 880M | decode | yes |
| Better draft head (self-distilled CodeMTP) | 880M, via beanscrack | decode on code | yes (draft only) |
| Unsloth's standalone MTP heads (Q4_K–Q8_0, 1.6–2.0 GB) and DFlash drafters (Q4_K_M 0.24 GB, Q8_0 0.43 GB), in `MTP/` of the same repo | Unsloth | decode | yes (draft only) |
| 64K-token draft vocabulary (d2t) | 880M | draft cost | yes |
| Verify batch grouped by expert: each expert read once | 880M | decode with a draft | yes |
| KV cache in RAM, VRAM freed for experts | Betelgeuse | decode, context | yes if the precision stays |
| Expert cache sizing and policy | Betelgeuse | decode | yes |
| Sparse attention in prefill past 8K; 2048-token batches | 880M | prefill, TTFT | check |
| CPU-side: thread count and pinning, huge pages, NUMA-free layout | phase 1 | decode | yes |

For each idea the phase writes down: the mechanism, which phase 1 bottleneck it attacks, the gain it could
give at most on this machine (from the phase 1 numbers, not from the source's), whether it needs a new GGUF
(security), a kernel, or only flags, and the risk.

**Exit:** the table filled in and ranked by "most gain at most for least work".

Looked at and left out: [nvdriver](https://github.com/nvdriver/nvdriver) (MIT, read 2026-12-12), a Rust
replacement for NVIDIA's kernel driver. Its speed gains come from memory overclocks on V100/P100/A100 HBM2
and Pascal GDDR5X, nothing for a Turing laptop with GDDR6, and our decode is bound by CPU RAM, not VRAM.
It does run on our chip family: RTX 2060 desktops (TU106, like our `10de:1f10`) boot and pass CUDA parity
checks against the stock driver (issues #436, #1157), and our display runs on the Intel iGPU. But Turing is
marked 75% and "not fully validated", no mobile TU106 has been reported, and parity is all it promises
there. A third-party kernel module on the daily-use laptop is too much risk for no speed gain. Its one useful feature
here, profiling without root, the stock driver already has as a module option (phase 1, 1.4).

### Phase 3 result (2026-12-12)

What the two repos did and why it worked there: [`bench/qwen4-speed/ideas-sources.md`](../bench/qwen4-speed/ideas-sources.md).
The best case for each idea here comes from the phase 1 model: a 42.2 ms token = ~17.7 ms of CPU experts +
~24.5 ms of everything else (~1.2 ms PCIe hops, the rest GPU work); prefill at `-ub 1024` = ~78% expert uploads.

| Rank | Idea | Bottleneck it attacks | Best case here | Work | Lossless |
|---:|---|---|---|---|---|
| 1 | **Upstream build** (`b344b48b1`) | long-context attention, GPU kernel count | measured: +29–41% decode at 32–48K, −13–19% tool-result time | done, needs a KL check | numerics change |
| 2 | **Bigger prefill batches**: `-ub 2048` (or 4096), paying for the compute buffer with NCMOE 40 (−2% decode in phase 1) or a smaller context | PCIe uploads | prefill +64% (`-ub 2048`), +141% (`-ub 4096`) | flags | yes |
| 3 | **MTP depth 1 on the upstream build**, with `--spec-draft-p-min` and a better head (Unsloth Q8_0, CodeMTP) | per-token GPU cost, shared across 2 tokens | +11% to +42% by the model; measured −2% on the old build, so the draft step costs something the model misses | flags + downloads | yes (target's output) |
| 4 | **k = 4 experts with the Eq. 4 rescale** ([up-next](up-next.md)) | CPU expert reads and compute | +27% | override + a small routing patch | **no** |
| 5 | **GPU clock**: the GPU sits at 885 MHz of 2,100 | GPU work (~22 ms) | +12% at 1.25×, +23% at 1.5× | firmware thermal mode or locked clocks (root) | yes |
| 6 | **UD-IQ3_XXS** (14.4 vs 17.7 GB of experts) | CPU expert reads | +8%, plus room for one more expert layer on the GPU | download + audit | **no** |
| 7 | **Fewer threads for less heat**: 4–5 threads give the same speed as 6 | thermal throttling | only on long runs (phase 1.7) | flag | yes |
| 8 | d2t draft vocabulary for `qwen4exp` | draft head cost | +2–7% on top of MTP if the LM head matters | port #29143 + build a d2t tensor | yes |
| 9 | DFlash drafter (Unsloth Q8_0) | as MTP, more tokens per step | deep verify multiplies CPU expert reads; 880M measured it below MTP | download | batched verify is not bit-exact |
| 10 | Repacked AVX2 kernel for the IQ4_XS gate/up experts | CPU compute per thread | small: the CPU half already reads at ~78% of bandwidth with 6 threads | patch (ggml-cpu) | yes |

Ruled out by phase 1: the expert cache (no VRAM to make it large, and the CPU path is the faster one for single
tokens), `--poll`, `--repack`, CUDA graphs (already on), more than 3–6 threads, and the n-gram table
(~57 KB of page-cache reads per token, no major faults).

## Phase 4: cheap probes

One probe per top idea, each a flag change or a small throwaway hack on a scratch branch, measured with the
phase 0 harness. They test whether the mechanism works here, not how well a finished version would run.
Examples:

- **Grouped verify:** decode with MTP depth 1, counting distinct experts per verify batch. The gain at most is
  set by how often the 2 tokens share experts.
- **Draft rule:** MTP depth 2 with a probability cutoff, if the build has one (only after #33673 is resolved).
- **Expert bytes:** decode with `expert_used_count` overridden to 4, tool-less (Next item 1 in up-next).
- **Threads:** decode at 4, 6, 8, 12 threads, pinned and not.
- **KV in RAM:** decode and prefill with KV on the CPU, using the freed VRAM for more GPU layers.

Probes that need a new GGUF (UD-IQ3_XXS, the CodeMTP head) wait for its pin and audit.

**Exit:** each probe gives "works here, measured +X%", "no gain", or "can't tell, because …".

### Phase 4 results (2026-12-12/13)

**Quality guardrail, calibrated first.** [`kl_check.sh`](../bench/qwen4-speed/kl_check.sh) runs `llama-perplexity`
over a fixed text (llama.cpp docs at `7fd00690b`, 8 chunks of 2048 tokens) and compares each config's token
distributions with our build's at `-ub 1024`. Changing nothing but the batch size on our own build (`-ub 512`)
already gives a mean KL divergence of 0.040 and the same top token 94.6% of the time: this model's outputs are
that sensitive to the order of the sums. That's the noise floor.

| Config vs our build | Perplexity ratio | Mean KLD | 99% KLD | Same top token |
|---|---:|---:|---:|---:|
| Our build, `-ub 512` (noise floor) | 0.9987 ± 0.0045 | 0.0399 | 0.539 | 94.6% |
| Upstream `b344b48b1` | 0.9987 ± 0.0046 | 0.0410 | 0.583 | 94.4% |
| Upstream, 6 experts a token (k=6) | 1.119 ± 0.013 | 0.263 | 3.09 | 85.7% |
| Upstream, 4 experts a token (k=4) | 1.436 ± 0.027 | 0.725 | 6.69 | 75.5% |
| Upstream, UD-IQ3_XXS | 0.902 ± 0.009 | 0.182 | 2.14 | 88.0% |

**1. Upstream build: works here.** Measured gains in phase 2, quality at the noise floor ([`raw/kl-up1213.txt`](../bench/qwen4-speed/raw/kl-up1213.txt),
[`raw/kl-base-ub512.txt`](../bench/qwen4-speed/raw/kl-base-ub512.txt)).

**2. Bigger prefill batches: works here.** Upstream build, one run each, `ctx16k` and `agentic32k` workloads
(tags `u-ub*` in the ledger). "Day VRAM" = the server's own peak + the ~1.7 GB the desktop takes by day.

| Config | Context | Prefill 16K | Prefill 32K | Tool result (3.5K) | Decode 16K / 32K | Day VRAM |
|---|---|---:|---:|---:|---:|---:|
| upstream default (`-ub 1024`, NCMOE 38) | 128K | 281 tok/s | 280 | 14.35 s | 23.0 / 22.8 | 7.1–7.2 GB |
| `-ub 2048`, NCMOE 38 | 128K | 423 | 420 | 9.48 s | 23.3 / 22.6 | 7.3 GB |
| `-ub 2048`, NCMOE 40 | 128K | 426 | 421 | 9.52 s | 23.0 / 22.1 | 6.5 GB |
| `-ub 4096`, NCMOE 40 | 128K | 581 | 574 | 6.96 s | 19.8 / 20.9 (2 runs) | 7.1 GB |
| `-ub 4096`, NCMOE 40 | 64K | 583 | 575 | 6.97 s | 22.7 / 22.1 | 6.0 GB |

`-ub 2048` at 128K fits on the upstream build (it didn't on ours: upstream uses ~400 MiB less VRAM) and makes
prefill 1.5× faster with no cost to decode. `-ub 4096` doubles prefill and halves the time to read a tool result.
At 128K that needs NCMOE 40, and decode drops 8–14% (two runs agree; not explained, perhaps VRAM within ~1 GB of full); at 64K it fits with VRAM to spare,
enough to put 2–3 expert layers back on the GPU. The phase 1 model predicted 452 and 665 tok/s for
`-ub 2048` and `4096` at 16K; measured 423 and 584.

**3. MTP: works here now, at depth 1.** Upstream build, the model's own MTP head, its experts on the CPU
(`--spec-type draft-mtp -ot blk\.40\.ffn_.*_exps=CPU`), one run each against upstream without MTP:

| Config | Prose decode | Agentic 32K code decode | Turn 2 decode | Draft accepted (prose / code) | VRAM peak |
|---|---:|---:|---:|---:|---:|
| no MTP (upstream) | 24.15 tok/s | 22.84 | 22.40 | | 5,775–5,896 MiB |
| depth 1 | 25.82 (+7%) | 27.09 (+19%) | 26.29 (+17%) | 68% / 92% | 6,585 |
| depth 1, `--spec-draft-p-min 0.5` | 25.68 (+6%) | 27.22 (+19%) | 25.51 (+14%) | 80% / 95% | 6,585 |
| depth 2 | 22.20 (−8%) | 25.63 (+12%) | 24.53 (+10%) | 45% / 70% | 6,587 |

On our old build the same depth-1 setup was 2% slower, with about the same acceptance (90%), so the draft
and verify steps got cheaper, not the draft better. Upstream changed both the MTP path (#33778, #33702) and the
GPU kernels (the fusions); I didn't isolate which matters. The phase 1 model's range (+11% to +42%) holds for code. Depth 2 no longer
crashes (#33673 is still open, but this build ran it), but the second token is right too rarely to pay.
Two costs: ~700 MiB more VRAM (the MTP context's compute buffer), which puts the 128K default at ~7.9 GB by day,
too close to 8; and greedy text changes, as with any change of batch shape here (`-ub 2048` alone changes
it too), so token identity can't be the check: both builds are deterministic run to run, and the KL check
above is the guardrail.

Depth 2 with `--spec-draft-p-min 0.5` (23.46 prose, 26.58 code) is no better than depth 1, so depth 1 it is.
Together with `-ub 2048` and NCMOE 40 at 128K (tag `u-mtp1-ub2048-nc40`, all four workloads, ~7.4 GB by day):

| Metric | Our build (base) | Upstream | Upstream + MTP 1 + `-ub 2048` + NCMOE 40 |
|---|---:|---:|---:|
| Prose decode | 23.07 tok/s | 24.15 | 25.55 (+11% vs base) |
| Decode after 16K | 20.33 | 22.99 | 26.60 (+31%) |
| Agentic 32K code decode | 17.67 | 22.84 | 26.61 (+51%) |
| Agentic 48K code decode | 16.02 | 22.56 | 26.76 (+67%) |
| Prefill 32K | 262 | 280 | 402 (+53%) |
| Tool result, 32K / 48K | 16.53 / 17.95 s | 14.35 / 14.48 | 9.92 / 10.15 (−40% / −43%) |

MTP's draft pass also runs on prompt tokens, so turn 2's prefill drops from 420 to 353 tok/s next to plain `-ub 2048`.

**4. k=4 experts (lossy): fast, and visibly worse.** `--override-kv qwen4exp.expert_used_count=int:4` on upstream,
no rescale: prose decode 31.17 tok/s (+29% vs upstream), agentic 32K code 28.96 (+27%), tool result 13.05 s.
But the coding reply changes in kind: it "finds" a bug that isn't one (`batch.seq_id[i]` → `batch.seq_id[i]`),
stops after 141 tokens instead of 512, and turn 2 is a 32-token tool call instead of the code. Prose stays
fluent. In the KL check (table above) k=4 raises perplexity 44% and its divergence is 18× the noise floor; k=6 is
still +12% and 6.6×. Out, both. The paper's rescale of the kept experts' weights (Eq. 4) would need code and
could only win back part of that.

**5. Fewer threads for heat: no gain.** 10 minutes of back-to-back 512-token prose replies on upstream (tag
`u-sustain-t6`/`-t4`): with 6 threads decode holds at 23.3 tok/s (median of 26 replies, 22.5–24.1, the last
three no slower than the first three) while the package sits at 100 °C and is throttled 84% of the time;
with 4 threads 23.0 (21.7–23.3), 87% throttled. Heat costs no decode speed over 10 minutes: the CPU clocks
down to ~2.4–2.8 GHz and the expert work still keeps up.

**6. Other MTP heads: no gain.** Both downloaded heads replace the model's own MTP block (`blk.40`, Q5_K in the
UD-IQ4_XS file). Stock llama.cpp only lets an extra shard replace the n-gram table, so a probe branch
(`qwen4-laptop-mtp-shard`, commits `e91b23f4a`, `e76e2e94a`) lets a shard that holds an MTP block replace the model's
whole block and ignores the shard's copies of `output`/`token_embd`. Greedy text stays the same as with the built-in
head, so the main model is untouched; only the draft changes. Depth 1, one run each:

| Head | Prose decode | Agentic 32K code | Turn 2 | Accepted: prose / code / turn 2 | VRAM peak |
|---|---:|---:|---:|---:|---:|
| built-in (Q5_K) | 25.82 tok/s | 27.09 | 26.29 | 68% / 92% / 86% | 6,585 MiB |
| Unsloth `mtp-…-Q8_0` (same weights, Q8_0) | 23.58 | 26.14 | 26.18 | 63% / 88% / 88% | 6,701 |
| CodeMTP (self-distilled for code, BF16) | 22.45 | 25.70 | 23.42 | 69% / 90% / 80% | 7,059 |

Neither accepts more than the built-in head, and both cost more. CodeMTP is an older tensor layout (separate
`hc_*_down` and `hc_*_inject`, which the model still loads), so it needed the second probe commit.

**7. UD-IQ3_XXS (lossy): slower.** Upstream build, one run each (tags `u-iq3`, `u-iq3-nc36`):

| Config | Prose decode | Agentic 32K code | Prefill 32K | Tool result | Day VRAM |
|---|---:|---:|---:|---:|---:|
| UD-IQ4_XS, NCMOE 38 (upstream) | 24.15 tok/s | 22.84 | 280 | 14.35 s | 7.1–7.2 GB |
| UD-IQ3_XXS, NCMOE 38 | 19.26 | 17.94 | 308 | 13.10 s | 6.9 GB |
| UD-IQ3_XXS, NCMOE 36 | 19.84 | 18.97 | 323 | 12.52 s | 7.6 GB |

Decode drops ~20% although each token reads ~19% fewer expert bytes: the IQ3_XXS dot product (a lookup grid per
8 weights) costs more CPU time than the bytes it saves. Only prefill gains, from smaller uploads. Its mean KLD
is 4.6× the noise floor (perplexity on this text even comes out lower, 0.90×, which a KLD that high doesn't make
a better model). Out. What it shows: **the CPU experts are bound by the kernel's compute, not by RAM**, which
fits phase 1 (they read at ~29 GB/s of 37.5 while running) and makes a faster CPU kernel worth a probe (below).

**8. DFlash drafter: no gain.** Unsloth's DFlash drafter (`--spec-type draft-dflash -md …`, on the GPU), upstream,
one run each (tags `u-dflash4`, `u-dflash8`): with blocks of 4 it is accepted 23% of the time on prose and 39% on
code, decode 17.90 / 20.08 tok/s (−26% / −12% against upstream); blocks of 8 are worse (12.70 / 13.44). It also
peaks at 7.3 GB at night, too much by day. Out.

**9. The CPU expert kernel: a lead, not measured end to end.** `test-backend-ops perf` on the CPU, `MUL_MAT_ID`
at batch 1 with 8 of 128 experts, 2048 → 768 (its Qwen3-30B-A3B case, the nearest to Qwen4's shapes; the weights fit
in L3, so this is the kernel's compute alone, [`raw/mmid-cpu-perf.txt`](../bench/qwen4-speed/raw/mmid-cpu-perf.txt)):
IQ4_XS 149 µs, Q4_0 153, Q6_K 149, **Q4_K 115** (−23%). Qwen4's gate and up experts are IQ4_XS and its down
experts Q4_K. If gate/up were Q4_K, the phase 1 model gives ~2.7 ms of a 42.2 ms token, +7% at most, against 6%
more bytes to read. Loading without mmap (`--load-mode none`, which lets the CPU tensors be repacked; tag
`u-nommap`) changed nothing: prose 24.33, code 21.80 tok/s, tool result 14.0 s, all within noise of upstream.
Testing the Q4_K idea needs a file with Q4_K gate/up experts (a Q4_K_M download, or a requantization from a
higher-precision source; requantizing IQ4_XS would add its own error).

**10. GPU clock: can't tell yet, because it needs root.** Setting PowerMizer from user space fails ("Unknown
Error"); the firmware thermal mode and locked clocks need root, and the read-only first step
([`root_readonly.sh`](../bench/qwen4-speed/root_readonly.sh)) timed out twice in peekexec overnight. It stays in
phase 5 as item 4, probe first.

## Phase 5: the implementation plan

Written from phases 1–4: the ideas that survived, in order, each with its patch scope (fork branch, files),
the expected gain, the acceptance test (phase 0 metrics + guardrails), and how it lands (`patches/`, model
page, launcher defaults). Then the user decides what to build.

### The plan (2026-12-13)

Not built: this is the list to choose from. Gains are against our build's phase 0 numbers (`base`), measured in
phase 4 unless marked "estimate". "Guardrails" below means: the KL check ([`kl_check.sh`](../bench/qwen4-speed/kl_check.sh))
within the noise floor (mean KLD ≤ 0.05, same top token ≥ 94%); pibench Qwen4 ≥ 17/18 solved (the model page's
result); the vision OCR check unchanged; a run filled to ~120K tokens by day without running out of VRAM;
greedy text deterministic run to run.

| # | Change | Scope | Expected gain | Acceptance test | Lossless |
|---:|---|---|---|---|---|
| 1 | **Run Qwen4 on current upstream** instead of `adventures-sync-2026-12-04` | a fork branch `qwen4-upstream` on upstream `b344b48b1` or newer, carrying only the patches Qwen4 needs (none so far: the launcher's Qwen4 flags all ran on stock upstream in phase 2); `QWEN4_LLAMA` default in `scripts/run-qwen.sh`; model page; `docs/reproduce.md` | code decode +29% at 32K, +41% at 48K; tool result −13% / −19%; prose +5% (noise) | harness `prose,ctx16k,agentic32k,agentic48k`, 2 runs, every metric within noise of `up1213` or better; guardrails (KL measured: 0.041) | at the noise floor |
| 2 | **New Qwen4 defaults: `-ub 2048`, NCMOE 40, MTP depth 1** (needs #1) | `scripts/run-qwen.sh` `qwen4)` block; the launcher's MTP switch is dense-only today, so allow it for `qwen4` with `--spec-draft-n-max 1 -ot blk\.40\.ffn_.*_exps=CPU`; model page | measured together (`u-mtp1-ub2048-nc40`): code decode +51% at 32K and +67% at 48K, prose +11%, prefill +53%, tool result 16.5 → 9.9 s; ~7.4 GB by day | the same harness runs, 2 runs, ≥ 25 tok/s code decode at 48K and ≤ 11 s tool result; VRAM by day with the real desktop, filled to 120K; guardrails | yes (speculative decoding keeps the target's output; greedy text changes only as any batch change does) |
| 3 | **Optional long-prompt profile: `-ub 4096`, NCMOE 40, 64K context** (needs #1) | a `QWEN4_PROFILE=prefill` (or `CTX=65536` + flags) in the launcher; model page | prefill 2.1×, tool result 16.5 → 7.0 s, 6.0 GB by day; not measured with MTP | as #2 at 64K, with MTP on; check whether NCMOE 38 fits (≈1 GB spare) | yes |
| 4 | **GPU clock**: the GPU runs at 885 MHz of 2,100 at half its power limit | root: Dell thermal mode (`smbios-thermal-ctl`) or `nvidia-smi -lgc`; probe first (batched in `root_readonly.sh`, waiting for the user) | estimate +12% at 1.25× clock, +23% at 1.5× (phase 1 model) | 10-minute `sustain` run: decode +6% or more, GPU ≤ 87 °C, no throttle | yes |
| 5 | **d2t draft vocabulary for `qwen4exp`** (on top of #2) | port upstream's d2t (#29143, qwen35 only) to `qwen4exp`, build the d2t tensor from token counts | estimate +2–4%: the draft's 248K-row LM head is ~1 ms of a ~37 ms token | as #2, acceptance rate within 2 points of the full head | yes |
| 6 | **Q4_K gate/up experts** instead of IQ4_XS: probe first | find or make a file with Q4_K `ffn_gate_exps`/`ffn_up_exps` (a pinned Q4_K_M download + audit, ~21 GB; disk permitting); then flags only | estimate ≤ +7% decode (CPU kernel 23% faster, 6% more bytes); VRAM by day must be rechecked | harness 2 runs vs `up1213`: decode +6% or more; guardrails, KL against the same reference | no (a different quantization) |

**Measured and dropped in phase 4:** k=4 and k=6 experts (perplexity +44% / +12%); MTP depth 2, with or without
p-min (prose −8%, code below depth 1); Unsloth's Q8_0 MTP head and CodeMTP (no better acceptance, slower);
fewer threads for heat (no loss over 10 minutes to begin with); `-ub 4096` at 128K (decode −8–14%); UD-IQ3_XXS
(decode −20%, KLD 4.6× the floor); the DFlash drafter (decode −12% to −26%); loading without mmap (no change).
**Dropped in phase 1:** expert cache, `--poll`, `--repack`, CUDA graphs on/off, more than 3–6 threads, the n-gram
table.

### Plan review annotations (2026-12-13)

Annotations on Phase 5 for running Qwen4 with Pi at a reasonable context size; existing Phase 0–5 numbers and text above are left intact.

1. **A1 — Benchmark and validate under real Pi conditions (thinking on, stochastic sampling, `/v1/chat/completions`, vision projector loaded)**
   - **Revision:** Add a Pi-realistic validation workload to Phase 5 acceptance tests (for items #1–#3): `/v1/chat/completions` with `reasoning_effort` on (`low` and `high`), thinking-mode sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`), multi-turn tool calls, and the vision projector loaded (no `--no-image`), measuring end-to-end multi-turn wall-clock time alongside decode tok/s.
   - **Evidence / references:**
     - [`harness.py`](../bench/qwen4-speed/harness.py) runs `/completion` with `reasoning_effort: "off"`, `enable_thinking: False` (line 206), greedy `temperature: 0`, `top_k: 1` (lines 215–216), and always passes `--no-image` (line 176).
     - Real Pi sessions via [`scripts/llm`](../scripts/llm) and [`scripts/run-qwen.sh`](../scripts/run-qwen.sh) (lines 345, 355, 556–557, 571, 643) load the 0.9 GB CPU vision projector by default and use thinking-mode sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`); [`config/pi-provider.json`](../config/pi-provider.json) (lines 178–193) enables `reasoning: true` and maps Pi's default `medium` to `high`.
     - In [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl) (`u-ub2048-nc40` vs `u-mtp1-ub2048-nc40`), MTP's draft pass on prompt tokens reduces `agentic32k` turn-1 prefill from 421.4 to 401.9 tok/s (−4.6%) and turn-2 prefill from 367.4 to 352.7 tok/s (−4.0%, 9.52 s → 9.92 s) — note that Phase 4 above compared turn-1 (420) against turn-2 (353).
   - **Justification:** Draft acceptance and `--spec-draft-p-min` behave differently under stochastic sampling (`temp=1.0`) and `<think>` prose than under greedy non-thinking code; in a 2–17-turn Pi tool loop ([`pibench.md`](pibench.md), [`models/qwen4-35b-a3b.md`](models/qwen4-35b-a3b.md)), the ~4–5% MTP prefill tax compounds on every tool result; and loading `--mmproj` must be verified against both the 21 GB RAM guardrail and MTP multimodal compatibility.

2. **A2 — Verify 100% prompt-cache reuse in multi-turn Pi sessions (30 recurrent Gated DeltaNet layers)**
   - **Revision:** Add a pre-implementation check on live Pi tool sessions verifying `cache_n` / `prompt_n` in `llama-server` logs across 5+ turns (and across thinking blocks / tool results). If any unexpected re-prefill occurs, inspect chat-template rendering (`preserve_thinking`) and llama.cpp recurrent-state checkpoint settings.
   - **Evidence / references:**
     - Qwen4 has 30 Gated DeltaNet (recurrent) layers + 10 sparse attention layers ([`models/qwen4-35b-a3b.md`](models/qwen4-35b-a3b.md)).
     - [`scripts/llm`](../scripts/llm) (lines 22–23, 56) previously needed a custom chat-template fix for Gemma to prevent prompt reprocessing in Pi agent loops.
     - [`models/qwen4-35b-a3b.md`](models/qwen4-35b-a3b.md) notes `preserve_thinking` defaults to `true`.
   - **Justification:** Unlike pure-attention KV caches where partial prefix shifts are recoverable, recurrent state cannot be sliced arbitrarily without a saved checkpoint. A single silent prefix mismatch in Pi would re-prefill the entire 32K–64K conversation on every turn, dwarfing every decode optimization in Phase 5.

3. **A3 — Probe `reasoning_effort=low` vs `high` as a Pi wall-clock lever**
   - **Revision:** Add a cheap probe comparing `reasoning_effort=low` vs `high` on pibench (pass rate, hidden tests, median task time, and output tokens).
   - **Evidence / references:**
     - [`config/pi-provider.json`](../config/pi-provider.json) (lines 186–192) maps Pi's default `medium` thinking level to `high`.
     - [`models/qwen4-35b-a3b.md`](models/qwen4-35b-a3b.md) reports Qwen4 already scores 17/18 (99% hidden tests) in 1.6 min median / 1,774 output tokens per task; [`pibench.md`](pibench.md) shows ThinkingCap Gemma halved thinking tokens for 17/18.
   - **Justification:** Wall-clock time in Pi is `output_tokens / decode_tps + prefill_time`. If `low` preserves 17–18/18 while cutting thinking tokens significantly, it delivers a larger end-to-end Pi speedup than Items #4–#6 combined with zero code changes.

4. **A4 — Flip the default Pi context profile from 128K to 64K (keep 128K opt-in)**
   - **Revision:** Merge and invert Items #2 and #3 for Pi: make **64K** the primary Pi default (`scripts/llm qwen4`) and keep **128K** as the opt-in long-context profile (`CTX=131072`, `-ub 2048`, `NCMOE 40`). Measure `-ub 4096` + MTP depth 1 and `-ub 2048` + MTP depth 1 at 64K to find the lowest safe `NCMOE` within the daytime VRAM budget.
   - **Evidence / references:**
     - In [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl), `u-ub4096-nc40` (128K, runs `20261212-230239` and `20261212-233627`) peaks at 5,785 MiB total (5,411 MiB server above 374 MiB desktop), whereas `u-ub4096-nc40-c64k` (64K, run `20261212-230525`) peaks at 4,661 MiB total (4,287 MiB server) — saving **1,124 MiB** of VRAM.
     - VRAM scaling caveat from [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl): MTP depth 1 added ~689–810 MiB at `-ub 1024` (`u-mtp1` 6,211 MiB vs `up1213` 5,401–5,522 MiB server), but **1,076 MiB** at `-ub 2048` (`u-mtp1-ub2048-nc40` 5,875 MiB vs `u-ub2048-nc40` 4,799 MiB server). Because the MTP compute buffer scales with `-ub`, `-ub 4096` + MTP 1 at 64K must be measured directly rather than assumed to add only 700 MiB.
     - [`scripts/start-qwen.sh`](../scripts/start-qwen.sh) (lines 159–179, `SYNC_PI=1`) already syncs Pi's `contextWindow` to the server's actual `n_ctx` from `/props`.
     - Each expert layer moved from CPU to GPU saves 0.465 ms/token ([`phase1-model.txt`](../bench/qwen4-speed/raw/phase1-model.txt), line 4) and weighs ~0.41 GiB ([`bench/qwen4/gpu_size.py`](../bench/qwen4/gpu_size.py), [`models/qwen4-35b-a3b.md`](models/qwen4-35b-a3b.md)).
   - **Justification:** 64K is a practical agentic context window for Pi and frees ~1.1 GB of VRAM to spend on bigger prefill batches (`-ub 4096` halves tool-result time to ~7 s) and/or 2–3 extra GPU expert layers, while avoiding the unexplained −8–14% decode drop seen at `-ub 4096` + 128K.

5. **A5 — Tune `GGML_OP_OFFLOAD_MIN_BATCH` for short Pi turns (32–256 tokens)**
   - **Revision:** Add a short-turn TTFT probe (64, 128, 256, 512 prompt tokens) sweeping `GGML_OP_OFFLOAD_MIN_BATCH` (e.g., 32, 128, 256, 512) and set the optimal value in [`scripts/run-qwen.sh`](../scripts/run-qwen.sh) for `qwen4`.
   - **Evidence / references:**
     - [`phase1-model.txt`](../bench/qwen4-speed/raw/phase1-model.txt) (lines 2–5, 14–15): for batches ≥ 32 tokens, llama.cpp uploads all ~18.8 GB of CPU-held experts over PCIe 3 x8 at 6.5 GB/s = **2.89 s** per ubatch. On CPU, experts take ~17.7 ms/token (reading 494 MiB/token at ~29.3 GB/s effective).
     - Scaling linearly from single-token CPU time, 32 tokens take ~0.57 s (`32 × 17.7 ms`) vs 2.89 s PCIe upload (~5× faster), and 128 tokens take ~2.27 s (`128 × 17.7 ms`) vs 2.89 s upload, putting the estimated crossover around ~128–160 tokens rather than 32. Because IQ4_XS CPU experts are compute-bound and compute each token's dot products separately even when experts are shared (Phase 1 / Phase 4 #7), sharing saves RAM reads rather than dot-product compute, so the actual crossover must be measured.
     - [`scripts/run-qwen.sh`](../scripts/run-qwen.sh) (line 604) already uses `GGML_OP_OFFLOAD_MIN_BATCH` for the MoE cache path.
   - **Justification:** Pi sessions constantly send short user replies and short tool outputs (`ls`, `git status`, small diffs, test summaries) in the 32–256 token range. Raising the offload threshold is a zero-code env var that should cut short-turn TTFT from ~3 s to <1 s.

6. **A6 — Profile the 22 ms GPU decode half and explain the `-ub 4096` @ 128K decode cliff before writing C++ patches**
   - **Revision:** Before committing to Item #5 (d2t) or any kernel work, run the deferred Question 1.4 per-op timing breakdown (`nsys` or llama.cpp eval callback) on `up1213` + MTP depth 1, and record CUDA free/total VRAM on `-ub 4096` @ 128K vs 64K.
   - **Evidence / references:**
     - [`phase1-model.txt`](../bench/qwen4-speed/raw/phase1-model.txt) (lines 4, 12): GPU work is ~22 ms of a 42.2 ms decode token (52% GPU util), larger than the ~17.7 ms CPU expert half; Phase 1 above records the GPU running at 885 MHz of 2,100 MHz at ~40 W of its 80 W limit.
     - Phase 4 noted `-ub 4096`, `NCMOE 40` at 128K dropped decode 8–14% across 2 runs without explanation (19.8 / 20.9 vs 22.7 / 22.1 at 64K).
   - **Justification:** Per-op GPU timings directly measure (a) the true cost of the 248K draft LM head (validating or ruling out Item #5 before spending 0.5–2 days porting d2t) and (b) whether the 22 ms GPU half is clock-bound (predicting Item #4's gain). Identifying the VRAM oversubscription cliff prevents silent 10–15% decode regressions during daytime Pi use.

7. **A7 — Re-rank Phase 5: promote Item #4 (GPU clock), defer Item #5 (d2t), drop Item #6 (Q4_K gate/up)**
   - **Revision:**
     - **Promote Item #4 (GPU clock)** ahead of #5 and #6: it targets the >50% GPU half running at 885 / 2,100 MHz with +12% to +23% lossless estimated upside and zero fork maintenance.
     - **Defer Item #5 (d2t)** unless A6's GPU profile shows the draft LM head is >5% of decode time: +2–4% estimated for 0.5–2 days of custom C++ porting + maintaining a fork patch + auditing a custom d2t tensor is low ROI.
     - **Drop Item #6 (Q4_K gate/up experts):** Phase 4 estimated ≤ +7% decode (barely above Phase 0's 6% decode noise floor) at the cost of +6% more RAM/PCIe bytes (hurting PCIe-bound prefill), a ~21 GB download on 74 GB free disk ([`STATE.md`](../bench/qwen4-speed/STATE.md)), a full GGUF security audit, and losing Unsloth's dynamic imatrix calibration.
   - **Justification:** Focuses effort on high-ROI, lossless, low-maintenance changes that stack cleanly for Pi.

8. **A8 — Fix missing scope in Item #1 (`config/llama-builds.conf`)**
   - **Revision:** Add [`config/llama-builds.conf`](../config/llama-builds.conf) (line 7, `qwen4` pin) to Item #1's scope alongside [`scripts/run-qwen.sh`](../scripts/run-qwen.sh).
   - **Evidence / references:** [`scripts/llm`](../scripts/llm) (lines 161–173, 269–270) reads [`config/llama-builds.conf`](../config/llama-builds.conf) to set `QWEN4_LLAMA` when launching `scripts/llm qwen4` and warns in `pin_check` if `/props` `build_info` does not match the pinned commit (`7fd00690ba372756c6f5d98f319e3aedfc4fc293`).
   - **Justification:** Updating only `scripts/run-qwen.sh` would leave `scripts/llm qwen4` still launching `../llama.cpp-sync1204` or printing a pin-mismatch warning.

9. **A9 — Harness & disk hygiene before Phase 5 acceptance runs**
   - **Revision:**
     1. Fix `llama_commit` logging in [`harness.py`](../bench/qwen4-speed/harness.py) (lines 21, 380): resolve `LLAMA` from `env.get("QWEN4_LLAMA", ...)` rather than hardcoding `../llama.cpp-sync1204`.
     2. Align Phase 5 acceptance run counts with Phase 0's protocol (≥ 3 samples, or ABBA for effects <10%, instead of 2 runs).
     3. Delete the ~23 GB of unused Phase 4 probe downloads (`UD-IQ3_XXS`, Unsloth MTP Q8_0, DFlash, CodeMTP BF16) after user confirmation.
   - **Evidence / references:**
     - In [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl), all `up1213` and `u-*` runs logged `"llama_commit": "7fd00690b"` (the old sync1204 commit) even though `env.QWEN4_LLAMA` pointed to `../llama.cpp-qwen4-laptop`.
     - [`STATE.md`](../bench/qwen4-speed/STATE.md) (lines 14–15, 22) records the ~23 GB of unused downloads and 74 GB free disk.
   - **Justification:** Keeps the committed ledger trustworthy for Phase 5 acceptance and recovers ~23 GB of disk headroom.

### Custom-software & hardware-deep-dive roadmap (2026-12-13)

Hardware-specific findings and custom-software opportunities for running Qwen4-35B-A3B (`UD-IQ4_XS`) with Pi on **this** laptop, recorded here so future sessions do not re-investigate them.

#### Hardware & GGUF ground truths verified on this machine

- **Machine profile:** Dell Inc. G7 7590 (BIOS `1.22.0`), Intel Core i7-8750H (Coffee Lake 6C/12T, AVX2/FMA/F16C, no AVX-512/AVX-VNNI, 192 KiB L1d, 1.5 MiB L2, 9 MiB L3; `scaling_governor=powersave`, `epp=performance`), 32 GB dual-channel DDR4 (37.5 GB/s peak read at 5 threads, [`membw-20261212-2125.txt`](../bench/qwen4-speed/raw/membw-20261212-2125.txt)), RTX 2070 Max-Q (TU106 SM75, 7,785 MiB usable VRAM, GDDR6 at 6,000 MHz = 384 GB/s theoretical, 80 W enforced power limit, driver `580.196.07` / CUDA 13.0 with OpenRM/GSP `EnableGpuFirmware: 18`, `OpenRmEnableUnsupportedGpus: 1`, `HW Power Braking: 76129 us`, `Notebook Dynamic Boost: Not Supported`), PCIe Gen3 x8 (`max_link_width = 16`, `current_link_width = 8`, 6.50 GB/s H2D / 6.58 GB/s D2H, 32 µs 8 KiB round-trip, [`pcie_bw-20261212-2201.txt`](../bench/qwen4-speed/raw/pcie_bw-20261212-2201.txt)).
- **Hard 885 MHz GPU base-clock clamp (refutes Phase 1's idle-governor hypothesis):** Across all 27 runs in `bench/qwen4-speed/raw/*/samples.jsonl`, `gpu_sm_mhz` never exceeded **885.0 MHz** even once — including `ctx16k` and `agentic32k` prefill at **98–99% GPU utilization**, 61–63 °C GPU temp, and 40–58 W (well under the 80 W limit). Suspects: Dell G7 7590 EC/SMBIOS thermal mode (`smbios-thermal-ctl`), NVIDIA OpenRM/GSP P2 boost clamping on Turing Mobile (`EnableGpuFirmware: 18`), or AC-adapter power-brake clamping (`HW Power Braking`).
- **~14.5 ms of the 22 ms GPU decode half is NOT VRAM bandwidth:** Parsing shard 1's tensor table gives **2,015.5 MiB (2.113 GB)** of non-expert GPU weights across `blk.0..39` + `output` (excluding CPU `token_embd` and `blk.40` MTP): `attn_qkv_gate` 495.0 MiB (`Q5_K`), `output.weight` 397.9 MiB (`Q6_K`), `ssm_out` 255.0 MiB (`Q8_0`), `attn_q/o/k/v` 294.1 MiB, `hc_*` 309.4 MiB (41 layers), `shexp` 129.6 MiB (41 layers), `ffn_gate_inp` 82.0 MiB (`F32`, 41 layers), and BF16 `ple`/`indexer` weights 65.0 MiB main + 2.5 MiB MTP. Adding the 63.09 MiB recurrent state and sparse KV gives ~2.25 GB/token → **~7.5 ms** VRAM-bandwidth floor at ~300 GB/s effective GDDR6, leaving **~14.5 ms** of SM-clock / small-kernel / 78-split overhead at 885 MHz.
- **Exact per-layer expert sizes & `-ub 4096` prefill split:** Every main layer `blk.0..39` holds exactly **416.0 MiB** of routed experts (`ffn_gate_exps` + `ffn_up_exps` `IQ4_XS`, `ffn_down_exps` `Q4_K`); only `blk.40` (MTP, `Q5_K`) is **528.0 MiB** (`mtp_dense` = 38.4 MiB). Note that [`phase1_model.py`](../bench/qwen4-speed/phase1_model.py) (line 44) averaged `(min + max)/2`, overestimating 38 main CPU layers as 18.8 GB instead of `38 × 416 MiB = 16.58 GB` (`2.55 s/ubatch`) or `40 × 416 MiB = 17.45 GB` (`2.68 s/ubatch` at 6.50 GB/s). At `-ub 4096`, `NCMOE 40` (16K prefill = 27.6 s at 581 tok/s), true PCIe upload is **~10.5 s** (38%) while **GPU compute at 885 MHz is ~17.1 s (62%)** — strictly serialized.
- **O(1) recurrent state, KV scaling, and Turing-hostile BF16 weights:** From the untracked verbose debug log (`bench/qwen4-speed/raw/phase1-sync1204-graphdebug.log`, lines 1537, 1582, 1626), all 30 Gated DeltaNet layers' recurrent state is only **63.09 MiB** (`R` 2.81 + `S` 60.00 + `P` 0.28 MiB), and the 10-layer KV + indexer cache is `2.66 + 0.67 = 3.33 MiB` per 256 cells (**853 MiB** at 64K, **1,705 MiB** at 128K). Shard 1 also contains **67.5 MiB** of BF16 weights (`ple_key` 32.0, `indexer.q_proj` 22.0, `ple_value` 8.0, `indexer.k_proj` 5.5 MiB) which SM75 cannot execute on FP16 Tensor Cores.

#### Custom-software & system-level tracks (C1–C7)

1. **C1 — GPU boost clock & Dell G7 7590 thermal mode (zero C++; probed & narrowed 2026-12-13):**
   - **Verified working without driver changes:** P1a showed the RTX 2070 Max-Q boosts to `1,605–1,815 MHz` (`1,410–1,462 MHz` median on `stage2-default` acceptance) out of the box on stock OpenRM/GSP `580.196.07` (`Balanced` mode).
   - **Dropped CPU `max_perf_pct=75` turbo capping:** Root probe P1b ([`root-p1b-p2-20261213.txt`](../bench/qwen4-speed/raw/root-p1b-p2-20261213.txt)) measured **−16.0% decode** (`30.15 → 25.33 tok/s`) because slowing CPU experts widens GPU idle gaps between splits, causing the GPU boost governor to downclock (`1,680 → 1,298 MHz`).
   - **Remaining optional tweak:** Dell `smbios-thermal-ctl --set-thermal-mode=performance` matches `Balanced` on 17 s bursts (`30.15` vs `30.18 tok/s`, both `1,680 MHz`), so it is only worth enabling permanently if multi-minute sustained soak throttling matters more than fan noise.

2. **C2 — Custom Coffee Lake AVX2 in-place multi-token `IQ4_XS` & `Q4_K` `MUL_MAT_ID` kernel + `GGML_OPENMP=OFF` (`ggml-cpu`, LANDED 2026-12-13, `2a2acdc4c`):**
   - `ffn_gate_exps` and `ffn_up_exps` (11,232 MiB across 41 layers) are `IQ4_XS` with no repacked AVX2 kernel ([`mmid-cpu-perf.txt`](../bench/qwen4-speed/raw/mmid-cpu-perf.txt): `IQ4_XS` 149.4 µs vs `Q4_K` 114.7 µs at `n=1`). On Coffee Lake AVX2 (no AVX-512/VNNI), `vpshufb` runs only on Port 5 while `vpmaddubsw`/`vpmaddwd` run on Ports 0+1; stock `vec_dot_iq4_xs_q8_K` unpacks 6-bit `scales_l`/`scales_h` inside the inner loop and processes 1 token at a time. Furthermore, P2 `test-backend-ops` showed multi-token (`n=4/8`) efficiency collapses for **both** `IQ4_XS` (`163.9 → 139.7 / 131.3 GFLOPS`) and `Q4_K` (`210.3 → 141.0 / 138.3 GFLOPS`), and root `perf stat` (`IPC = 1.11`, `dTLB-load-misses = 0.09%`) + `perf record` confirmed AVX2 compute (`IQ4_XS` 47.0% + `Q4_K` 23.0% = 96%+ of CPU matmul) + OpenMP barrier spin (`37.0%`) as the bottleneck.
   - **Implemented in-place (zero repacking, zero extra RAM, preserves ~700 tok/s CUDA `-ub 4096` prefill!):** Because all 40 CPU expert layers are still uploaded to CUDA over PCIe when `batch >= 192`, repacking weights into a custom CPU-only layout would either break CUDA prefill or double RAM past 32 GB. Instead, commit `2a2acdc4c` (local branch `qwen4-c2-avx2`, 3 files `+358/-1`) operates directly on mmapped `block_iq4_xs` and `block_q4_K` weights with **`GGML_OPENMP=OFF`** (native `ggml_threadpool`): `NR=1` sequential DRAM stream per core for `M=1` (256-bit `vpshufb`, 7-op vectorized 8-scale decode, hoisted `Q4_K` `q8s`), compile-time specialized zero-spill `M=2,3,4` loops reusing weight unpacks `2×–4×` for MTP verify & short turns, and `chunk_size=64` for `nr1<=4`.
   - **Dropped from C2 (falsified 2026-12-13):** Hard `taskset -c 0-5` core pinning (measured slower: `27.77` vs `29.59 tok/s`), 2 MiB huge pages `MADV_HUGEPAGE` (`perf stat` measured `dTLB-load-misses = 0.09%`, ~0.6% of cycles), inner-loop `_mm_prefetch` (polluted Coffee Lake LSQ and regressed `n=4..32`), and `NR=2` row unrolling on `M=1` (12 concurrent DRAM streams regressed DRAM-bound `tg256`).
   - **Measured impact (see Stage 3 section below):** `IQ4_XS n=1` `149.38 → 101.67 µs` (**+46.9%**, `247.5 GFLOPS`), ABBA `pp32 +10.3%` / `tg256 +13.0%` vs `stock-omp`, full acceptance **`32.94 tok/s`** prose (**+10.6%** vs Stage 2.5, **+42.8%** vs `base`), **`35.33 / 34.01 tok/s`** 48K code (**2.21× / 2.17× vs `base`**), **`507.3 ms`** short Pi TTFT (**−11.1%** vs Stage 2.5), GPU SM clock up to **`1,560–1,598 MHz`** (double win confirmed!), **0 extra RAM/VRAM**, and **lossless** (`162/162` tests + `kl-stage3-c2.txt` `mean KLD 0.0447`, `PPL ratio 0.9919`).

3. **C3 — Async CPU/GPU intra-layer overlap + zero-syscall pinned sync (`ggml_backend_sched`):**
   - [`phase1-cuda-graphs-summary.txt`](../bench/qwen4-speed/raw/phase1-cuda-graphs-summary.txt) shows 78 strictly sequential splits per token (`GPU → CPU → GPU` 38–40×).
   - Inside each layer, `ffn_{gate,up,down}_shexp` (130 MiB across 41 layers) and `ffn_gate_inp_shexp` are independent of the CPU routed experts until `routed_out + shared_out`. Dispatch the 8 KiB hidden state + 8 expert IDs to CPU via mapped pinned memory immediately after the router while CUDA executes the shared expert + HC branch prep concurrently; also overlap main `output.weight` (398 MiB) with MTP draft (`blk.40`), and replace 38× `cudaStreamSynchronize` + futex wakeups with a mapped-pinned (`cudaHostAllocMapped`) atomic spin flag.
   - **Expected impact:** −4 to −5 ms/token lossless.

4. **C4 — Prefill architecture redesign for PCIe Gen3 x8 (6.5 GB/s):**
   - **C4a (Double-buffered async H2D upload):** Dedicate 2 VRAM staging slots (`2 × 416 = 832 MiB`) + a separate CUDA copy stream so layer $L+1$ DMA overlaps with layer $L$ GPU compute. Combined with C1 clock unlock, drops 16K prefill from 27.6 s → ~12–13 s (~1,250–1,350 tok/s) and a 3.5K tool result from 7.0 s → ~3.2–3.8 s.
   - **C4b (Layer-first micro-chunked prefill for prompts ≥ 8K):** Process 4 × 4,096-token micro-chunks (= 16K macro-batch) in chronological order (`chunk 0 → 1 → 2 → 3`) through layer $L$ before advancing to layer $L+1$, holding `[16384, 8192]` 4-branch residuals in 256 MiB FP16 (or 512 MiB FP32 for exact parity) VRAM. Uploads each layer's 416 MiB of experts once per 16K tokens instead of 4×, cutting 32K PCIe upload volume 4× (21.5 s → 5.4 s) and targeting **1,500–2,000+ tok/s** cold prefill.
   - **C4c (Short Pi turns, 32–160 tokens — landed in Stage 2):** `GGML_OP_OFFLOAD_MIN_BATCH=192` is now the `qwen4` default in [`scripts/run-qwen.sh`](../scripts/run-qwen.sh) (2.39× faster `pp32`, 1.77× faster `pp64`, 1.20× faster `pp128`; see A5).

5. **C5 — Reclaim ~2.2 GiB VRAM on 8 GB card + SM75 precision cleanup (VRAM goal SOLVED with ZERO C++ on 2026-12-13!):**
   - The 64K Pi default (−1,124 MiB vs 128K, A4) landed in Stage 2. Verbose `-lv 4` profiling (Test #1 below) revealed MTP's `+1,446 MiB` overhead was `1,112 MiB` from inheriting `-ub 4096` + `160 MiB` from defaulting to `F16` draft KV — **both controlled by stock upstream CLI flags** (`--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`), reclaiming **`~1,020 MiB`** with **zero C++** (leaving only `167 MiB` MTP compute buffer — custom C++ shared compute buffer is no longer needed!).
   - With `blk.40` (MTP experts, `528 MiB`) moved onto GPU, 64K `-ub 4096` + MTP1 still uses **`−560 MiB` less peak VRAM** than Stage 2 (`5,723` vs `6,283 MiB` total; `5,243–5,257 MiB` server peak) while boosting code decode to **`33.34 tok/s`** (+6–13% ABBA) with zero prefill tax.
   - Only remaining C5 item: optionally probe load-time BF16 → FP16 conversion for the 67.5 MiB of `ple`/`indexer` weights (guarded by [`kl_check.sh`](../bench/qwen4-speed/kl_check.sh)).

6. **C6 — Pi-tailored speculative decoding (hybrid `ngram-mod` + MTP depth 1):**
   - Check zero-cost prompt-lookup n-gram matches first (high acceptance on copied identifiers/code spans from `read_file`, verifying 2–6 tokens cheaply with C2's multi-token AVX2 kernel), falling back to MTP depth 1.
   - If VRAM allows (via C5), place `blk.40` experts (528 MiB) on GPU to eliminate MTP's ~4–5% prefill tax and cut draft latency; if kept on CPU, testing `k = 4` **only on `blk.40`** is 100% lossless (verified against the full `k = 8` target). Validate under real Pi sampling (`temp=1.0`, thinking on, A1).

7. **C7 — Multi-turn Pi UX & 32 GB RAM stability:**
   - **Preventive readahead hygiene (`POSIX_FADV_RANDOM` / `MADV_RANDOM`) & NVMe shard placement:** Telemetry in `samples.jsonl` on `/dev/sda1` (WD Blue 1 TB SATA SSD `WDC WDS100T2B0A`; system disk `/dev/nvme0n1` is a 512 GB Toshiba NVMe `KBG30ZMS512G`) shows `--lazy-mode auto` reads the 11.52 GB `IQ4_NL` n-gram shard via page-cached file reads rather than mmap faults (`u-sustain-t6` cold: `455 MiB` read at `0.8 MiB/s`, `d_majflt = 2`, ~28× read amplification over ~16 MiB of actual rows; warm `u-sustain-t4`: `46 MiB`, `d_majflt = 0`; `u-mtp1-ub2048-nc40`: `420 MiB` across 4 workloads at `0.2–3.0 MiB/s`, `d_majflt = 0`, `max_psi = 0.0`). Not an active bottleneck once warmed, but calling `posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM)` (and `MADV_RANDOM` if mmapped) on lazy shards prevents hours-long Pi sessions from accumulating page-cache bloat and evicting the 20.5 GB shard-1 experts back to disk. Moving just the active daily driver's Shard 1 (`20.27 GB`) + shared Shard 2 (`11.52 GB`) onto the NVMe via symlinks (2026-12-17, keeping SATA backups intact) cut measured true cold boot **`2.88×`** (`72.21 s` SATA → `25.07 s` NVMe) with no steady-state decode change.
   - Verify 100% prefix-cache reuse and `--cache-ram` recurrent checkpoints (only 63.09 MiB per checkpoint for all 30 DeltaNet layers) across live Pi tool turns (A2), and probe `reasoning_effort=low` vs `high` on pibench (A3).
   - **Checked and skipped (2026-12-13):** `engram-BF16` (40.96 GB: identical `0.0352` mean KLD to `engram-Q8_0` in Unsloth's table, +19.2 GB wasted on a 93%-full drive), `engram-Q8_0` (21.76 GB: only `-0.0023` KLD over `IQ4_NL`'s `0.0375` on `UD-Q4_K_XL`, skipped on `UD-IQ4_XS` which already hits 17/18 on pibench), and looped middle layers (`Adaptive-Looped-Qwen4-35B-A3B`: 1.37×–1.8× slower, no GGUF, flat/worse on coding & tool benchmarks; see [up-next.md](up-next.md)).

#### Diagnostic probes to run before writing C++/CUDA code (15 min each)

Run these in order before committing to custom C++/CUDA patches. Every requirement below reflects this laptop's verified state (`perf_event_paranoid = 4`, `nsys` not installed on `$PATH`/`/usr/local/cuda`, `smbios-thermal-ctl` / `nvidia-smi` / `perf` installed, `scripts/llm` requires `MemAvailable ≥ model size + 3 GiB ≈ 23.5 GB`).

| Probe | Needs root? | VRAM needed | RAM needed | Close Chrome? |
|---|---|---:|---:|---|
| **P1a** (diagnose/unlock 885 MHz clock on tiny CUDA load) | Yes | <0.2 GB | <0.1 GB | **No** |
| **P1b** (verify clock unlock + CPU turbo cap on Qwen4 decode) | Yes | ~2.8 GB (`-c 512`, `NCMOE 40`) | ~20.5 GB | **Recommended** (RAM headroom) |
| **P2** (GPU per-op breakdown + CPU dTLB profile) | CPU `perf`: yes (`paranoid=4`); GPU eval-callback: no | ~2.8 GB (`-c 512`) or ~5.0–5.5 GB (64K + MTP1) | ~20.5–21 GB | **Yes** (VRAM + clean noise) |
| **P3** (live Pi multi-turn trace: 64K + MTP1 + `--mmproj` + thinking) | No | ~5.0–5.8 GB | ~21.5+ GB (`llm` guard ~23.5 GB) | **Yes** |

- **P1a — Diagnose and unlock the 885 MHz GPU clamp (no model load, Chrome can stay open):**
  1. Run the read-only baseline [`root_readonly.sh`](../bench/qwen4-speed/root_readonly.sh) (`dmidecode -t memory`, `smbios-thermal-ctl -i`, `smbios-thermal-ctl -g`) and record the original thermal mode.
  2. Run a tiny 5-second CUDA FP16 GEMM load (<200 MiB VRAM, e.g. `~/miniforge3/envs/local/bin/python -c 'import torch,time; a=torch.randn(4096,4096,device="cuda",dtype=torch.float16); t=time.time(); [a@a for _ in range(400)]; torch.cuda.synchronize(); print(time.time()-t)'`) while logging `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,pstate,clocks_event_reasons.active --format=csv -lms 250`.
  3. Test, one at a time, and revert cleanly afterwards:
     - Dell firmware mode: `smbios-thermal-ctl --set-thermal-mode=performance` (revert to original mode afterwards).
     - Locked GPU clocks: `nvidia-smi -lgc 885,1800` (revert with `nvidia-smi -rgc`).
  4. **Decision:** If SM clock climbs to ~1,400–1,800 MHz under the tiny GEMM load, proceed directly to P1b. If it stays pinned at **885 MHz** even in `performance` mode + `-lgc`, the clamp is either NVIDIA OpenRM/GSP (`580.196.07`, `EnableGpuFirmware: 18`) P2 boost clamping on Turing Mobile (test switching to the proprietary kernel module with `NVreg_EnableGpuFirmware=0`, which needs a reboot) or an under-wattage AC adapter triggering `HW Power Braking`.

- **P1b — Verify clock unlock + CPU shared-heatpipe balance on Qwen4 decode (close Chrome recommended):**
  1. Using `../llama.cpp-qwen4-laptop/build/bin/llama-bench` (`-m ... -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 3 -ncmoe 40 -t 6`, ~2.8 GB VRAM, ~20.5 GB RAM) or [`harness.py`](../bench/qwen4-speed/harness.py) `sustain` workload: compare decode tok/s and GPU/CPU temps at unlocked clocks vs 885 MHz.
  2. Test capping CPU turbo (`echo 75 | sudo tee /sys/devices/system/cpu/intel_pstate/max_perf_pct`, revert to `100` afterwards) during a 10-minute `sustain` run to verify whether dropping CPU package temp from 100 °C to ~80–85 °C preserves CPU decode speed while letting the RTX 2070 Max-Q hold higher clocks continuously (target: ≥ +6% decode, GPU ≤ 87 °C, no throttle).

- **P2 — Per-op GPU decode breakdown + CPU dTLB profile (close Chrome):**
  1. **GPU op breakdown (no root, no `nsys` needed):** Because `nsys` is not installed and `RmProfilingAdminOnly=1` blocks `ncu` without root, time per-op CUDA intervals on `up1213` (+ MTP1) using a small throwaway CUDA-event eval callback in `llama-cli`/`llama-bench` (or install `nsys` from NVIDIA). Record ms/token for `output.weight` (398 MiB LM head, main + draft), `shexp` shared expert, `hc_*` hyper-connections, Gated DeltaNet, and sparse attention/indexer.
  2. **CPU dTLB & IPC check (needs root because `perf_event_paranoid = 4`):** Run `sudo perf stat -e cycles,instructions,L1-dcache-load-misses,LLC-load-misses,dTLB-load-misses` around `llama-bench` (`-p 0 -n 128 -ncmoe 40 -t 6`) to measure the share of the 17.7 ms CPU expert phase spent on 4-level page-table walks vs AVX2 compute.
  3. **Decision:** Quantifies C3's async overlap ceiling (`shexp` ms), rules Item #5 (`d2t`) in or out (`output.weight` draft ms > 5% of token?), and confirms whether 2 MiB huge pages (`MADV_HUGEPAGE`) matter alongside C2's repacked `IQ4_XS` AVX2 kernel.

- **P3 — Live Pi multi-turn trace (no root, close Chrome):**
  1. Start `QWEN4_LLAMA=../llama.cpp-qwen4-laptop CTX=65536 UBATCH=2048 NCMOE=38 EXTRA_ARGS="--spec-type draft-mtp --spec-draft-n-max 1 -ot blk\.40\.ffn_.*_exps=CPU" scripts/llm qwen4` (with the default 0.9 GB CPU `--mmproj` loaded, checking peak VRAM and RAM RSS ≤ 21 GB, and testing `-ub 4096` + MTP1 VRAM fit at 64K).
  2. Run a real 5+ turn Pi coding session (reading files, editing code, running tests, plus one image turn) and inspect `llama-server` logs for:
     - `cache_n` vs `prompt_n` on turns 2+ (confirming near-100% prefix reuse across Qwen4's 30 recurrent DeltaNet layers with `preserve_thinking: true`);
     - real MTP draft acceptance and end-to-end wall time under thinking-mode sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`) vs greedy non-thinking;
     - clean multimodal execution with MTP enabled (no crash or OOM).
  3. Probe `reasoning_effort=low` vs `high` on [`pibench.md`](pibench.md) (pass rate, hidden tests, median wall time, output tokens) to check whether mapping Pi's default `medium` to `low` in [`config/pi-provider.json`](../config/pi-provider.json) gives an immediate wall-clock win without quality loss.

#### Diagnostic probe results (2026-12-13; Chrome closed: 28.5 GiB RAM / 7.1 GiB VRAM free)

Non-root probes ran on `../llama.cpp-qwen4-laptop` (`e91b23f4a`, upstream `b344b48b1` + loader probe); the follow-up root probes (`root_readonly.sh` and `probe_root_p1b_p2.sh`) ran on pure upstream `b344b48b1` (`root-readonly-20261213.txt` and `root-p1b-p2-20261213.txt` below).

- **P1a (non-root) — The RTX 2070 Max-Q CAN boost to 1,605–1,815 MHz right now (zero root, zero driver change):**
  - Tiny FP16 CUDA GEMM (`4096^3`, <200 MiB VRAM): boosted immediately to `1,260–1,800 MHz` at `77 W` (`P0`, `18.7 TFLOPS`). Bursty 0.5 ms GPU / 0.5 ms sleep (40% util) held `1,605 MHz` (`63.5 W`); steady GPU + 6-core 100% CPU burn still held `1,215–1,290 MHz` (`77–78 W`).
  - `llama-bench` (`NCMOE 40`, no MTP, `-t 6`): GPU boosted to **`1,575–1,800 MHz`** (`60–72 W`, `P0`, util `39–40%`), jumping decode to **`29.59 ± 0.34 tok/s`** (vs `24.62 tok/s` at `885 MHz` with `NCMOE 38` last night!). Over consecutive warm runs without cool-down, median SM clock drifted from `1,755 → 1,305–1,365 MHz` (GPU `75–80 °C`), confirming shared-heatpipe soak (resolved below by the P1b root probe, which also revealed the CPU-slowdown → GPU-split-gap downclock feedback loop).
- **A5 / C4c — `GGML_OP_OFFLOAD_MIN_BATCH` short-turn crossover measured (`llama-bench`, `NCMOE 40`, `-t 6`, r=2):**
  - `pp32`: **841.8 → 351.7 ms (2.39× faster)**; `pp64`: **1,078.0 → 607.9 ms (1.77× faster)**; `pp128`: **1,295.2 → 1,075.3 ms (1.20× faster)**; `pp256`: GPU wins (`1,583.3` vs `2,008.8 ms`). **Optimal threshold ≈ `192` tokens** (zero-code env var in [`scripts/run-qwen.sh`](../scripts/run-qwen.sh)).
- **A4 + P3 — Combined 64K + `-ub 4096` + MTP1 + `NCMOE 40` + `GGML_OP_OFFLOAD_MIN_BATCH=192` + `--mmproj` live 5-turn Pi simulation (`/v1/chat/completions`, `temp=1.0`, thinking ON `high` & `low` + image turn):**
  - **Speed:** Tool-call / code decode **`28.1–32.5 tok/s`** (`+70–85%` over `sync1204` baseline); 14.6K code prefill **`640–669 tok/s`** (`2.4×` faster); 5.3K tool result **`9.9–10.3 s`** (`515–536 tok/s`); 36–37-token short Pi turns **`0.71–0.75 s` TTFT** (`~4×` faster).
  - **DeltaNet prefix-cache reuse (A2): 100.0% across all 5 turns** (`cache_n`: `0 → 325 → 15,307 → 15,376 → 21,046`; zero re-prefills with `preserve_thinking` and tool calls).
  - **MTP depth 1 at `temp=1.0` + thinking ON (A1): holds strongly** — `93–100%` on tool calls, `82–91%` on code analysis, `73–74%` on prose, `76.7%` on vision (`28.8 tok/s`). Multimodal image turn (`docs/image-generation-samples.jpg`, 2,104 prompt tokens) ran cleanly with MTP1 enabled (no crash).
  - **VRAM & RAM guardrails:** Startup `5,625 MiB` server VRAM (`+1,338 MiB` for MTP1 at `-ub 4096` vs `u-ub4096-nc40-c64k`'s `4,287 MiB`, validating **C5**'s shared MTP compute buffer), peak **`5,825 MiB` server** (`6,309 MiB` total with 484 MiB desktop — fits daytime 8 GB without GPU-accelerated Chrome). Startup RSS `21,241 MiB`, peaking at **`24,950 MiB` (`24.4 GiB`)** during the 2,104-token CPU `--mmproj` image encode (watch RAM when sending large images!).
  - **VRAM note on Chrome (`nvidia-smi -q -d PIDS`):** With Chrome open on X11 NVIDIA (`Disp.A: On`), Chrome + Xorg window pixmaps consumed `~2.5–3.2 GiB` VRAM (`Xorg 1,728 MiB`, `chrome --type=gpu-process 1,252 MiB`, `gnome-shell 342 MiB`), dropping to `484–516 MiB` total when Chrome closed.
- **P2 (non-root) — Boosted-clock CPU/GPU split, upstream CUDA graphs, CPU `MUL_MAT_ID` batch scaling, and core pinning:**
  - **Boosted `NCMOE` sweep (`1,755 MHz` median, `tg128`, r=2, `-t 6`):** `NCMOE 32` = **`33.27 ± 0.01 tok/s`** (`30.06 ms/tok`), `NCMOE 36` = `29.66 ± 2.74`, `NCMOE 40` = **`29.59 ± 0.34 tok/s`** (`33.80 ms/tok`). Slope = **`0.467 ms/layer`** → **`40` CPU layers ≈ `18.7 ms` (55%)**, **GPU + sync ≈ `15.1 ms` (45%)** (down from `24.5 ms` at `885 MHz`: **CPU is now the bigger half at boosted clocks!**).
  - **Upstream `b344b48b1` CUDA graphs (`NCMOE 40`, `tg32`):** Still `5,529` nodes and `82` splits/token (`30` one-time DeltaNet warmup resets, `1,271` graph reuses).
  - **CPU `MUL_MAT_ID` batch scaling (`test-backend-ops`, `m=768, k=2048, n_mats=128, n_used=8`):** At `n=1`: `q4_K` `119.7 µs` (`210.3 GFLOPS`) vs `iq4_xs` `153.5 µs` (`163.9 GFLOPS`). At **`n=4` and `n=8`**, efficiency **collapses for both**: `q4_K` drops to `141.0` / `138.3 GFLOPS` (`714` / `1,456 µs`) and `iq4_xs` drops to `139.7` / `131.3 GFLOPS` (`721` / `1,534 µs`) — confirming **C2** (repacked multi-token AVX2 `MUL_MAT_ID` for both `iq4_xs` and `q4_K`) is now the highest-leverage decode & MTP-verify patch.
  - **Hard physical-core pinning (`taskset -c 0,1,2,3,4,5` at `NCMOE 40`):** Slower (`27.77 ± 0.45` vs `29.59 tok/s`, GPU also cooler/slower at `1,485 MHz` med + CUDA/OS thread contention on cores 0–5). Drop hard `taskset` pinning from C2.
- **P1a (root read-only, [`root-readonly-20261213.txt`](../bench/qwen4-speed/raw/root-readonly-20261213.txt)):**
  - **RAM (`dmidecode -t memory`):** 2 × 16 GB **dual-channel, dual-rank (`Rank: 2`) DDR4-2667 MT/s** (Samsung `M471A2K43CB1-CTD` + Micron `16ATF2G64HZ-2G6J1`). Theoretical peak = `42.67 GB/s`, so Phase 1's `37.5 GB/s` is **87.9%** of peak.
  - **Dell thermal mode (`smbios-thermal-ctl`):** Currently **`Balanced`** (supports `Balanced`, `Cool Bottom`, `Quiet`, `Performance`).
- **P1b + P2 (root probe, [`probe_root_p1b_p2.sh`](../bench/qwen4-speed/probe_root_p1b_p2.sh) → [`root-p1b-p2-20261213.txt`](../bench/qwen4-speed/raw/root-p1b-p2-20261213.txt)):**
  - **CPU `perf stat` (`NCMOE 40`, `tg128 r=2`, `-t 6`, 11.87 s):** `IPC = 1.11` (`234.9B` insns / `212.4B` cycles), L1d miss `6.49%`, LLC miss `46.08%`, **`dTLB-load-misses = 0.09%`** (`42.16M` misses ≈ ~0.6% of cycles). **Drops 2 MiB huge pages (`MADV_HUGEPAGE`) from C2** — dTLB walks are negligible, whereas the low `1.11 IPC` confirms AVX2 compute inefficiency (Port-5 `vpshufb` + 6-bit scale unpacking) + barrier spin-wait as the real CPU bottleneck.
  - **Thermal mode & CPU turbo cap (`NCMOE 40`, `tg256 r=2`, `-t 6`):**
    - `Balanced + max_perf_pct=100`: **`30.18 ± 0.16 tok/s`** (`GPU 1,680 MHz` med, `66.4 W`, `68 °C`, `end CPU 67 °C`).
    - `Performance + max_perf_pct=100`: **`30.15 ± 0.17 tok/s`** (`GPU 1,680 MHz` med, `67.1 W`, `70 °C`, `end CPU 70 °C`) — identical on ~17 s bursts (`Performance` fans only help on multi-minute sustained heat soak).
    - `Performance + max_perf_pct=75`: **`25.33 ± 0.57 tok/s` (−16.0%!)** (`GPU 1,298 MHz` med, `46.4 W`, `69 °C`, `end CPU 62 °C`). **Drops CPU turbo capping from C1** — slowing CPU experts both directly slows the CPU half *and* widens GPU idle gaps between splits, causing the GPU boost governor to drop from `1,680 → 1,298 MHz` (a compounding feedback loop that also explains the 885 MHz drop when CPU was heavily heat-throttled, and means **C2**'s faster CPU kernels will give a double win by keeping GPU clocks higher too!).
    - Reverted cleanly to `Balanced` and `max_perf_pct=100`.
- **Pre-Stage-3 validation suite (2026-12-13, 4 tests; raw outputs in [`pre-stage3-nonroot-20261213.txt`](../bench/qwen4-speed/raw/pre-stage3-nonroot-20261213.txt), [`zero-cpp-wins-20261213.txt`](../bench/qwen4-speed/raw/zero-cpp-wins-20261213.txt), [`root-perf-hotspots-20261213.txt`](../bench/qwen4-speed/raw/root-perf-hotspots-20261213.txt), [`gomp-spincount-20261213.txt`](../bench/qwen4-speed/raw/gomp-spincount-20261213.txt), and [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl) `20261213-150450-stage2p5-perf-sustain`):**
  - **Test #1 (`-lv 4` MTP VRAM breakdown) + zero-C++ C5 solution:** MTP1's `+1,446 MiB` at 64K `-ub 4096` (`5,623` vs `4,177 MiB` server) broke down to **`1,112.12 MiB` MTP compute buffer** (inherited `-ub 4096`), **`160.00 MiB` MTP KV in `F16`** (`128 + 32 MiB`), `128.03 MiB` `h_nextn`, `38.38 MiB` `blk.40` dense weights, and `3.36 MiB` RS replay. Passing stock upstream flags **`--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`** shrinks MTP compute to **`167.11 MiB` (−945 MiB)** and draft KV to **`85.00 MiB` (−75 MiB)** = **`~1,020 MiB` reclaimed with zero C++**, eliminating the need for a custom shared-compute-buffer C++ patch in C5.
  - **Test #2 (`blk.40` GPU vs CPU ABBA, 16K `-ub 4096`, `NCMOE 40`, MTP1):** Moving `blk.40` (`528 MiB`) to GPU also shrinks MTP's compute/staging buffer (`1,112 → 899 MiB`, net `+314 MiB`), lifting ABBA decode **+6.3% prose** (`27.91 → 29.67 tok/s`), **+12.6% 11K code** (`29.19 → 32.87 tok/s`), **+6.4% 7K tool** (`30.63 → 32.59 tok/s`), cutting prefill time **−2.0 to −2.9%**, with **identical greedy output**. Combined at full **64K `-ub 4096`** (`gpu-blk40-dub256-q8`), peak VRAM drops **−560 MiB** below Stage 2 (`5,723` vs `6,283 MiB`; `5,257 MiB` server peak) while hitting **`33.34 tok/s`** code decode (`676.84 tok/s` 11K prefill, `93.9%` acceptance).
  - **Test #3 (`perf record` CPU hotspots + `--poll` & `GOMP_SPINCOUNT` ABBA):**
    - On stock `GGML_OPENMP=ON` (`n=1`, `209.5B` cycles): **`36.96%`** of cycles are OpenMP barrier spinning (`gomp_barrier_wait_end` `35.13%` + `gomp_team_barrier_wait_end` `1.83%`); on `n=2` (`pp2 r=40`): `25.80%` OpenMP spin, **`31.85%` `ggml_vec_dot_iq4_xs_q8_K`**, **`15.74%` `ggml_vec_dot_q4_K_q8_K`**. Setting `GOMP_SPINCOUNT=0` cuts total cycles burned **−32.7%** (`209.5B → 140.9B`), revealing the true non-spin compute split: **`ggml_vec_dot_iq4_xs_q8_K` (`47.01%`, 2/3 of matmul)** + **`ggml_vec_dot_q4_K_q8_K` (`22.95%`, 1/3 of matmul)**, with `quantize_row_q8_K < 0.5%` — **96%+ of CPU matmul compute is just these two functions** (laser-focused C2 target).
    - **ABBA spin controls confirmed the CPU-gap → GPU-downclock law:** ABBA `--poll 0` hurt **−8.7%** (`26.59` vs `29.12 tok/s`, GPU `1,372` vs `1,568 MHz`); ABBA `GOMP_SPINCOUNT` in `Performance` mode gave `default` **`29.65 tok/s`** (`1,631 MHz`) vs `30k` `29.26` (`1,575 MHz`), `5k` `25.58` (`1,305 MHz`), and `0` **`22.48 tok/s` (−24.2%, `1,102 MHz`)**. Keep default OpenMP spin; benchmark `GGML_OPENMP=OFF` (native `ggml_threadpool`) in Stage 3.
  - **Test #4 (10-min `sustain` in Dell `Performance` mode + GPU `blk.40` + `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`, `20261213-150450-stage2p5-perf-sustain`):** Dell thermal mode switched to **`Performance`**; **33 back-to-back 512-token prose turns** (vs 26 in `u-sustain-t6`) held **`28.72 tok/s` median** (**+23.3%** vs `23.29`, range `25.14–32.00`, `71.1%` draft accept) with **zero 10-min fade** (first 5 turns `29.16` → last 5 turns `28.72 tok/s`). GPU held steady **`1,290 MHz`** (`1,290 MHz` last 60 s, `48.9 W`, **`73.0 °C` med / `75.0 °C` max** — 3 °C cooler than `u-sustain-t6`'s `78 °C`), CPU held **`3,109 MHz`** med (`3,052 MHz` last 60 s vs `2,825 → 2,606 MHz` in `Balanced`), and peak server VRAM dropped to **`5,243 MiB`** (`5,713 MiB` total).

#### Stage 2 / 2.5 implementation & acceptance results (2026-12-13)

Landed zero-C++ defaults across [`config/llama-builds.conf`](../config/llama-builds.conf), [`scripts/run-qwen.sh`](../scripts/run-qwen.sh), and [`bench/qwen4-speed/harness.py`](../bench/qwen4-speed/harness.py):
- **Build pin:** Stock upstream `b344b48b1fd6c54eaaf976d1743f7f0459e5d196` (`../llama.cpp-qwen4-laptop`, branch `qwen4-laptop`; `scripts/llm qwen4` `pin_check` green).
- **Stage 2.5 current defaults (64K Pi profile):** `CTX=65536`, `BATCH=4096`, `UBATCH=4096`, `NCMOE=40`, `MTP=1` (**`--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`**, **`blk.40` MTP experts on GPU**), `GGML_OP_OFFLOAD_MIN_BATCH=192`. Opt-in 128K (`CTX=131072 scripts/llm qwen4`) automatically steps default `BATCH`/`UBATCH` down to `2048` (`6,289 MiB` total VRAM / `1,498 MiB` free at startup, with `blk.40` still on GPU). Dell SMBIOS thermal mode set to **`Performance`**.
- **Acceptance (`harness.py`, 2 full runs each, server restarted each time, [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl) `stage2-default` `134245`/`134648` and `stage2p5-default` `152123`/`152458`, `llama_commit = b344b48b1`, `dirty = False`):**

| Metric | `base` (`sync1204`, 128K, 885 MHz) | `stage2-default` (`blk.40` CPU, `Balanced`) | **`stage2p5-default` (`blk.40` GPU, `-dub 256`, `q8_0` draft KV, `Performance`)** | Change vs `base` |
|---|---:|---:|---:|---:|
| Prose decode | 23.07 tok/s | 28.21 tok/s | **29.77 tok/s** | **+29.0%** |
| 16K decode / prefill | 20.33 / 276.45 tok/s | 29.98 / 694.09 tok/s | **32.12 / 699.10 tok/s** | **+58.0% / 2.53×** |
| Agentic 32K prefill / 3.5K tool result | 262.41 tok/s / 16.53 s | 680.40 tok/s / 6.01 s | **686.08 tok/s / 5.85 s** | **2.61× / −64.6%** |
| Agentic 48K code decode (512 tok, t1 / t2) | 16.02 / 15.68 tok/s | 30.96 / 30.17 tok/s | **33.29 / 32.13 tok/s** (91% accept) | **+107.8% / +104.9% (2.08×)** |
| Agentic 48K 3.5K tool result | 17.95 s | 6.00 s | **5.94 s** | **−66.9% (3.02× faster)** |
| Server VRAM peak (above 466–484 MiB desktop) | 5,803 MiB | 5,825–5,885 MiB | **5,265 MiB** (`5,731` total) | **−538 MiB (−620 vs Stage 2)** |
| GPU SM clock med / max °C | 885 MHz / 63 °C | 1,410–1,470 MHz / 77 °C | **1,530–1,545 MHz / 73–74 °C** | +650 MHz / −3–4 °C vs Stage 2 |

- **Notes & guardrails:** Greedy output is **100% bit-exact run-to-run AND identical to `stage2-default`** (`greedy_check.py stage2p5-default --ref stage2-default`: `all same`, 8/8 replies across both runs). On `agentic32k`, `-ub 4096`'s summation order caused the model to emit a valid 31/32-token `read_file` tool call (`src/llama-batch.h` / `src/llama-memory-recurrent.h`), so `agentic48k` (512 tokens both turns) is the clean 512-token code-decode comparison.

#### Stage 2.5 quality guardrails (`pibench` `high`/`low` + vision probe, 2026-12-13)

Ran the full quality suite on the Stage 2.5 defaults (`b344b48b1`, 64K, `-ub 4096`, `NCMOE 40`, MTP1 GPU `blk.40`, Dell `Performance`, sealed `pibench` Docker firewall) via [`run_stage2p5_guardrails.sh`](../bench/qwen4-speed/run_stage2p5_guardrails.sh) and [`vision_stage2p5.py`](../bench/qwen4-speed/vision_stage2p5.py):

| Guardrail | 2026-12-04 baseline | **Stage 2.5 (2026-12-13)** | Notes & raw file |
|---|---|---|---|
| `pibench` `reasoning_effort=high` (18 tasks) | 17/18 (99% hidden), 1.6 min med | **17/18** (**161/162 = 99%**), **1.2 min med** (−25%) | 0 timeouts, 0 API errors, 178 tool calls (9.9/job), 3.1K thinking chars/job, peak ctx `24,929` ([`pibench-stage2p5-high.txt`](../bench/qwen4-speed/raw/pibench-stage2p5-high.txt)) |
| `pibench` `reasoning_effort=low` (18 tasks, A3) | — | **18/18** (**162/162 = 100%**), **1.1 min med** | Total batch **32% faster** (`24.5` vs `36.0 min`), 0 timeouts, 0 API errors, 135 tool calls (7.5/job), 19 tool errors (vs 27), 1.5K thinking chars/job, peak ctx `13,886` ([`pibench-stage2p5-low.txt`](../bench/qwen4-speed/raw/pibench-stage2p5-low.txt)) |
| Vision probe (12 images, CPU `--mmproj`) | 97% any format (78% pixels), 37 s med | **100%** any format (73% pixels), **34 s med** | OCR 100%, Understanding 100%, CAD 100%, Boxes 100% any format (`IoU 0.957–0.968`), 414 tok med ([`vision-stage2p5.txt`](../bench/qwen4-speed/raw/vision-stage2p5.txt)) |

- **A3 takeaway (applied 2026-12-13):** `reasoning_effort=low` solved **all 18/18 tasks (100% of hidden tests)** while cutting total batch wall time by **32%**, thinking chars by **52%**, and peak context by **44%** (`13.9K` vs `24.9K`). Pi's default `medium` mapping in [`config/pi-provider.json`](../config/pi-provider.json) is now set to `"low"` (`high` and `xhigh` remain selectable via `--thinking high` / `xhigh`).

<a id="stage3-c2"></a>

#### Stage 3 — C2 Coffee Lake AVX2 `MUL_MAT_ID` + `GGML_OPENMP=OFF` (2026-12-13)

Implemented and pinned in `../llama.cpp-qwen4-laptop` on local branch **`qwen4-c2-avx2`**, commit **`2a2acdc4c294cd1874991202223340e070567c20`** (3 files, `+358/-1` on top of upstream `b344b48b1`: `ggml/src/ggml-cpu/quants.h`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-cpu/ggml-cpu.c`), built with `-DGGML_OPENMP=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON` and pinned in [`config/llama-builds.conf`](../config/llama-builds.conf) (`scripts/llm qwen4` `pin_check` green, startup `5,601 MiB` total VRAM).

- **Step 1 — `GGML_OPENMP=OFF` (native `ggml_threadpool`) vs `ON` (`libgomp`) ABBA ([`probe_openmp_vs_threadpool.py`](../bench/qwen4-speed/probe_openmp_vs_threadpool.py) → [`openmp-vs-threadpool-20261213.txt`](../bench/qwen4-speed/raw/openmp-vs-threadpool-20261213.txt)):**
  - `omp-p50`: `28.33 tok/s` (noisy `27.47 / 29.18`, GPU `1,665 MHz`) → `noomp-p50`: **`28.80 tok/s`** (`±0.15` tight) → `noomp-p100`: **`29.08 tok/s`** (`28.93 / 29.24`). Switching to `GGML_OPENMP=OFF` removes `libgomp` team-entry/exit jitter and opens the path for `ggml_threadpool` spin-polling.
- **Step 2 — In-place AVX2 `MUL_MAT_ID` (`ggml_vec_dot_iq4_xs_q8_K_multi` & `ggml_vec_dot_q4_K_q8_K_multi`, `M=1..4`):**
  - Correctness: `test-backend-ops test -o MUL_MAT_ID -b CPU -p "type_a=(iq4_xs|q4_K)"` → **`162/162 tests passed`** ([`c2-v4-mmid-perf-20261213.txt`](../bench/qwen4-speed/raw/c2-v4-mmid-perf-20261213.txt)).
  - Microbench (`test-backend-ops perf`, `m=768, k=2048, n_mats=128, n_used=8`, [`c2-v4-mmid-perf-20261213.txt`](../bench/qwen4-speed/raw/c2-v4-mmid-perf-20261213.txt) vs committed baseline [`mmid-cpu-perf.txt`](../bench/qwen4-speed/raw/mmid-cpu-perf.txt)):
    - `IQ4_XS`: `n=1` `149.38 →` **`101.67 µs` (`247.52 GFLOPS`, +46.9%)**; `n=4` **`673.62 µs` (`149.44 GFLOPS`)**; `n=32` **`3,430.61 µs` (`234.74 GFLOPS`)**; `n=64` **`5,566.39 µs` (`289.35 GFLOPS`)**; `n=512` **`38,594.92 µs` (`333.85 GFLOPS`)**.
    - `Q4_K`: `n=1` `114.66 →` **`106.62 µs` (`236.04 GFLOPS`, +7.5%)**; `n=4` **`703.40 µs` (`143.11 GFLOPS`)**; `n=32` **`3,540.29 µs` (`227.47 GFLOPS`)**; `n=64` **`5,609.94 µs` (`287.10 GFLOPS`)**; `n=512` **`39,142.07 µs` (`329.18 GFLOPS`)**.
- **Step 3 — Thermal-controlled ABBA `llama-bench` (`NCMOE 40`, `-t 6`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, [`probe_c2_abba.py`](../bench/qwen4-speed/probe_c2_abba.py) → [`c2-abba-20261213.txt`](../bench/qwen4-speed/raw/c2-abba-20261213.txt)):**
  - `stock-omp`: `pp32 86.53` | `pp64 97.52` | `tg256 26.22 tok/s` (`GPU SM 1,358 MHz`).
  - `stock-noomp`: `pp32 86.35 (−0.2%)` | `pp64 99.26 (+1.8%)` | `tg256 29.15 (+11.2%)` (`GPU SM 1,590 MHz`).
  - **`c2-v4`**: **`pp32 95.45 (+10.3%)`** | **`pp64 104.14 (+6.8%)`** | **`tg256 29.64 (+13.0%)`** (`GPU SM 1,628 MHz` — confirms the CPU speedup → higher GPU boost clock double win!).
- **Step 4 — Lossless KL guardrail on 100% CPU expert path ([`kl-stage3-c2.txt`](../bench/qwen4-speed/raw/kl-stage3-c2.txt)):**
  - Ran `GGML_OP_OFFLOAD_MIN_BATCH=192 bash bench/qwen4-speed/kl_check.sh stage3-c2 ../llama.cpp-qwen4-laptop/build/bin -ncmoe 40 -b 64 -ub 64` so all **8 × 2,048 = 16,384 tokens** executed through the C2 AVX2 CPU `MUL_MAT_ID` kernel against the `base.kld` reference logits:
  - **`Mean PPL(Q)/PPL(base) = 0.9919 ± 0.0047`** (`3.0864` vs `3.1118`), **`Mean KLD = 0.0447 ± 0.0015`** (on the `0.0399–0.0410` FP noise floor of `base-ub512` and `up1213`, with `Maximum KLD = 2.77` lower than `base-ub512`'s `5.36`), **`99.0% KLD = 0.623`**, **`Same top p = 94.2%`** (`94.172 ± 0.259%`).
- **Step 5 — Full acceptance (`harness.py --tag stage3-c2`, 2 runs `173953`/`174345`, `llama_commit = 2a2acdc4c`, `dirty = False`, `greedy_check.py stage3-c2 --ref stage3-c2`: `all same`, [`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl)):**

| Metric | `base` (`sync1204`, 128K, 885 MHz) | `stage2p5-default` (stock `b344b48b1`) | **`stage3-c2` (`2a2acdc4c` AVX2 + `GGML_OPENMP=OFF`)** | vs Stage 2.5 | vs `base` |
|---|---:|---:|---:|---:|---:|
| Prose decode (peak prompt) | 23.07 tok/s (23.88) | 29.77 tok/s (32.28) | **32.94 tok/s (36.20)** | **+10.6%** | **+42.8%** |
| Prose short-turn TTFT (~40 tok) | 1,155.0 ms | 570.5 ms | **507.3 ms** | **−11.1%** | **2.28× faster** |
| 16K decode / prefill | 20.33 / 276.45 tok/s | 32.12 / 699.10 tok/s | **33.68 / 698.81 tok/s** | **+4.9% / 0.0%** | **+65.7% / 2.53×** |
| Agentic 32K prefill / tool result | 262.41 tok/s / 16.53 s | 686.08 tok/s / 5.85 s (`3,526` tok) | **687.98 tok/s / 6.03 s** (`3,596` tok; `t1/t2` dec **35.41 / 34.39**) | +0.3% / −1.0% rate | **2.62× / −63.5%** |
| Agentic 48K code decode (512 tok, t1 / t2) | 16.02 / 15.68 tok/s | 33.29 / 32.13 tok/s | **35.33 / 34.01 tok/s** (91% accept) | **+6.1% / +5.9%** | **+120.5% / +116.9% (2.21× / 2.17×)** |
| Agentic 48K tool result (per-token rate) | 17.95 s (194.8 tok/s) | 5.94 s (`3,497` tok, 588.7 tok/s) | **6.48 s** (`4,010` tok, **618.8 tok/s**) | **+5.1% rate** | **3.18× rate** |
| Server VRAM peak (`total` above 466 MiB) | 5,803 MiB (`6,178`) | 5,265 MiB (`5,731`) | **5,265 MiB (`5,731`)** | **0 MiB** | **−538 MiB** |
| GPU SM clock med / max °C | 885 MHz / 73 °C | 1,530–1,545 MHz / 73–74 °C | **1,560–1,598 MHz / 76–77 °C** | **+30–53 MHz** | **+675–713 MHz** |

<a id="stage3-ondemand-vit"></a>

#### Stage 3 — On-Demand GPU Vision Encoder (`MTMD_ONDEMAND=1`, `f754e88ba`, 2026-12-13)

- **Problem:** Qwen4's 27-layer ViT (`mmproj-F16.gguf`, 447M params, `845.9 MiB F16 + 11.7 MiB F32 = 857.6 MiB`, `head_dim = 72`, `2×2` merge) takes **~18–20 s** on CPU for a 1,024-token image (`22.4 s` total prompt+image eval in `bench/vision/results/server.log`, plus `+3.7 GiB` CPU scratch RAM on 2,104-token images). Pinning `MMPROJ_GPU=1` permanently runs ~20–35× faster on Turing Tensor Cores (`head_dim = 72` Flash Attention is natively supported in `fattn.cu`, using only `120 MiB` compute at 1K tok / `248 MiB` at 2.1K tok), **but** holds `990–1,131 MiB` of VRAM permanently — pushing `IMAGE_MAX_TOKENS=2116` to `7,151 MiB` (`636 MiB` free) and collapsing post-image decode from `33` → **`13.7 tok/s`**!
- **Solution (`f754e88ba` on branch `qwen4-c2-avx2`, 3 files in `tools/mtmd/`, `+159/-27`; enabled by default for `qwen4` in [`scripts/run-qwen.sh`](../scripts/run-qwen.sh) and pinned in [`config/llama-builds.conf`](../config/llama-builds.conf)):**
  - At startup, `MTMD_ONDEMAND=1` loads only the ~120 KB GGUF metadata descriptors (`skip_buf_alloc = true`), leaving **0 MiB idle VRAM** (`5,749 MiB` total / `2,037 MiB` free) and **0 MiB idle RAM** (`20,050 MiB` startup RSS, −1.2 GiB vs pinned CPU ViT).
  - When an image arrives, `mtmd_encode_impl()` checks live free GPU VRAM (`ggml_backend_dev_memory`), stages `mmproj-F16.gguf` from OS page cache to `CUDA0` (~`315 ms`), runs the ViT on Tensor Cores (~`0.4–1.4 s`), and **immediately frees 100% of GPU weights & compute buffers before LLM prefill and decode begin** — preserving full `~33–36 tok/s` decode! If free VRAM is below `weights + compute_est + MTMD_ONDEMAND_HEADROOM_MIB` (default `256 MiB`, e.g. with Chrome open), it automatically falls back to ephemeral CPU encoding (and frees CPU buffers right after) with zero OOM risk.
- **Verification ([`vision_stage3_ondemand.py`](../bench/qwen4-speed/vision_stage3_ondemand.py) → [`vision-stage3-ondemand.txt`](../bench/qwen4-speed/raw/vision-stage3-ondemand.txt)):**
  - **12-image vision probe:** Median time per image dropped **2.1×** from **`34 s → 16 s`** (prompt+image eval **`3.8–5.1 s`** vs `10.9–22.4 s` CPU; decode **`33.6–36.7 tok/s`** after every image; OCR **100%**, CAD **100%**, boxes in pixels **89%** vs 73–78%, overall **95%**).
  - **Zero VRAM/RAM leak:** Post-image VRAM held **`5,825–5,861 MiB`** (`1,925–1,961 MiB` free) across all 12 consecutive images; a 4-image check with `--cache-ram 0` confirmed flat RSS (`20,547 → 20,681 MiB`).
  - **2,089-token high-res test (`2400×3210` PNG):** `5.97 s` prompt+image eval, **`33.0 tok/s`** decode (vs `13.7 tok/s` with permanently pinned GPU ViT), VRAM peaked briefly at `7,049 MiB` and returned immediately to `5,859 MiB` (`1,927 MiB` free). Simulated tight VRAM (`MTMD_ONDEMAND_HEADROOM_MIB=3500`) cleanly triggered the automatic ephemeral CPU fallback.

<a id="track-a-gguf-sweep"></a>

#### Track A — Zero-C++ GGUF Repack & Runtime Sweep (`f754e88ba`, 2026-12-17)

Tested all four zero-C++ architectural levers identified in [`prompt-imprinting-vs-caching.md` §7](prompt-imprinting-vs-caching.md#7-deep-dive-into-qwen4s-architecture-unexplored-speed--zero-context-knowledge-levers) without mutating the stock `UD-IQ4_XS` GGUF (using the streaming, low-RAM repacker [`repack_qwen4_gguf.py`](../bench/qwen4-speed/repack_qwen4_gguf.py) with hard-linked Shard 2, then deleting the temporary 20 GB files afterwards). All Track A runs executed on the same reboot session at flat `885 MHz` GPU SM clock (`Balanced` thermal mode, `on_ac=True`), giving zero clock-drift variance across A/B comparisons:

- **A3 — `--override-kv qwen4exp.attention.indexer.top_k` (`1024` vs `2048` vs `4096`):**
  - **4K-context KL divergence** (`-c 4096 --chunks 4`, 16,384 tokens vs native `2048`; [`kl-trackA3-topk1024.txt`](../bench/qwen4-speed/raw/kl-trackA3-topk1024.txt), [`kl-trackA3-topk4096.txt`](../bench/qwen4-speed/raw/kl-trackA3-topk4096.txt)):
    - `top_k = 1024`: `PPL(Q)/PPL(base) = 1.0096 ± 0.0051` (+0.96% PPL), `Mean KLD = 0.0451 ± 0.0016`, `Same top p = 93.55%`.
    - `top_k = 4096`: `PPL(Q)/PPL(base) = 1.0079 ± 0.0045` (+0.79% PPL), `Mean KLD = 0.0406 ± 0.0016`, `Same top p = 94.04%`.
  - **Harness speed & peak server VRAM** (`64K -ub 4096 + MTP1`, `ledger.jsonl` `trackA3-topk*`):
    - `top_k = 1024`: **`+5.6%–7.2%` faster long-context prefill** (`16K 544.4 → 575.2`, `32K 545.9 → 576.3`, `3.6K tool 477.4 → 511.8 tok/s`), `32K` decode `28.08 → 28.49 tok/s`, same VRAM (`5,275` vs `5,270 MiB`).
    - `top_k = 4096`: **only `+127 MiB` extra VRAM** (`5,270 → 5,397 MiB` server peak — fits easily on 8 GB for large pinned vaults!), at `−2.2% to −4.2%` speed (`32K` prefill `534.1`, tool `459.5`, decode `26.91 tok/s`).
- **A1 — Offline-merged `ffn_gate_up_exps` (`--merge-gate-up`, zero re-quantization, zero C++):**
  - Interleaves all 41 `blk.L.ffn_{gate,up}_exps.weight` pairs into `blk.L.ffn_gate_up_exps.weight` (`911 → 870` tensors, patching `split.tensors.count: 912 → 871`) with raw quantized blocks copied bit-identically.
  - **100% CPU-path KL check** (`-b 64 -ub 64`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, [`kl-trackA1-gateup.txt`](../bench/qwen4-speed/raw/kl-trackA1-gateup.txt)): **`Mean KLD = 0.0454 ± 0.0015`** (identical to `kl-stage3-c2.txt`'s `0.0447` FP noise floor; `Max KLD = 2.36`).
  - **Thermal-controlled ABBA `llama-bench`** ([`probe_trackA_abba.py`](../bench/qwen4-speed/probe_trackA_abba.py) → [`trackA1-gateup-abba-20261217.txt`](../bench/qwen4-speed/raw/trackA1-gateup-abba-20261217.txt), `NCMOE 40`, `-t 6`, `885 MHz` flat): **`pp32 +14.5%`** (`85.26 → 97.64 tok/s`), **`pp64 +9.4%`** (`105.57 → 115.50 tok/s`), `pp512 +0.7%`, **`tg256 +1.5%`** (`23.93 → 24.29 tok/s`; both `gateup` runs beat both `stock` runs on `pp32`, `pp64`, and `tg256`).
- **A2a — Turing SM75 precision cleanup (`--bf16-to-f16 --router-f16 --merge-qkv`):**
  - Converts all 24 `BF16` tensors (`67.5 MiB`: `blk.1.ple_{key,value}` + `11 × indexer.{q,k}_proj`) and 41 `F32` MoE routers (`82.0 → 41.0 MiB`) to `F16` (`max RMS error 5.5e-10`), and merges `11 × attn_{q,k,v} → attn_qkv` (`911 → 889` tensors).
  - **KL check** ([`kl-trackA2a-f16-qkv.txt`](../bench/qwen4-speed/raw/kl-trackA2a-f16-qkv.txt)): **`PPL(Q)/PPL(base) = 1.0020 ± 0.0049`**, **`Mean KLD = 0.0442 ± 0.0015`**, **`Same top p = 94.31%`**.
  - **ABBA `llama-bench`** ([`trackA2a-f16-qkv-abba-20261217.txt`](../bench/qwen4-speed/raw/trackA2a-f16-qkv-abba-20261217.txt), `885 MHz` flat): **`−94 MiB` VRAM** (`3,248 → 3,154 MiB`), **`pp512 +2.9%`** (`233.9 → 240.7`), **`pp2048 +3.1%`** (`256.4 → 264.4`), **`tg256 +3.6%`** (`22.98 → 23.80`).
- **Combined Track A + A2b (`--blk40-exps-type q3_K` lossless MTP draft re-quantization):**
  - Merging `ffn_gate_up_exps` doubles the temporary GPU prefill staging slice (`136 → 272 MiB`), raising `-ub 4096` peak server VRAM by `+110 MiB` (`5,265 → 5,375 MiB` in `trackA-all`). Re-quantizing **only `blk.40` MTP routed experts** from `Q5_K` (`528 MiB`) to `Q3_K` (`330 MiB`) via `libggml-base.so` (`trackA-blk40q3k`) reclaims **`198 MiB` VRAM** (`5,177 MiB` server peak = **`−88 MiB` below stock!**) with **100% bit-exact greedy parity** across all 6 prompts (`greedy_check.py trackA-blk40q3k --ref trackA-all`: `all same`) and *higher* measured code MTP acceptance (`ctx16k` `91.0%`, `agentic32k` `87.2% / 88.9%`):

| Metric (`harness.py`, 64K `-ub 4096` + MTP1, `885 MHz` Balanced) | `trackA-stock-ctrl` | `trackA-all` (`gate_up` + `qkv` + `F16`) | **`trackA-blk40q3k`** (`+ blk.40 Q3_K`) | Change vs stock |
|---|---:|---:|---:|---:|
| 16K prefill / decode | 553.5 / 26.60 tok/s | **580.1** / 28.42 tok/s | 565.2 / **28.49 tok/s** (91.0% acc) | **+2.1–4.8% / +7.1%** |
| Agentic 32K prefill / decode (t1) | 547.0 / 27.30 tok/s | **571.4 / 27.89 tok/s** | 557.0 / 27.87 tok/s (87.2% acc) | **+1.8–4.5% / +2.1%** |
| Agentic 32K 3.5K tool / decode (t2) | 477.8 / 25.83 tok/s | **499.0** / 26.80 tok/s | 491.4 / **27.95 tok/s** (88.9% acc) | **+2.9–4.4% / +8.2%** |
| Server peak VRAM (above `387 MiB` desktop) | 5,265 MiB | 5,375 MiB (+110) | **5,177 MiB** | **−88 MiB (−198 vs A-all)** |
| KL vs `base.kld` (16,384 tok) | reference | `Mean KLD 0.0442`, `PPL 1.0020×` | **Bit-exact greedy** to `trackA-all` | **Lossless** |

- **Takeaway:** All four transforms are verified safe and reproducible on any user's local copy via [`repack_qwen4_gguf.py`](../bench/qwen4-speed/repack_qwen4_gguf.py) without touching upstream `llama.cpp` or breaking stock `qwen4` / `qwen4oblit`. Deployed as `UD-IQ4_XS-fast` for `qwen4oblit` (auto-selected in [`scripts/run-qwen.sh`](../scripts/run-qwen.sh), with automatic fallback to `UD-IQ4_XS`; see [qwen4-35b-a3b-obliterated.md](models/qwen4-35b-a3b-obliterated.md)): same-session full-boost `harness.py` (`20261217-171013-qwen4oblit-orig-ctrl` → `20261217-171347-qwen4oblit-fast`) measured **`−88 MiB` peak VRAM** (`5,746 → 5,658 MiB` total), **`+18.7%` short prefill** (`42.2 → 50.1 tok/s`), **`+1.9–2.9%` long prefill** (`ctx16k 700.7`, `agentic32k 691.8`, `3.5K tool 601.4 tok/s`), **`+8.2%` `ctx16k` decode** (`32.10 → 34.74 tok/s`), and **`+2.1%` `agentic32k_t1` decode** (`34.88 → 35.60 tok/s`), with direct KL vs. `qwen4oblit-orig` on the FP noise floor (`Mean KLD 0.0485`, `Mean Δp = -0.026%`, `PPL 1.0084×`; [`kl-fast-vs-orig.txt`](../bench/qwen4-oblit/raw/kl-fast-vs-orig.txt)).

<a id="track-b-cpp-sweep"></a>

#### Track B — C++ routing & MTP draft-head sweep (2026-12-17, isolated worktree)

Tested three C++ ideas from [prompt-imprinting-vs-caching.md §7.2](prompt-imprinting-vs-caching.md#72-unexplored-qwen4-specific-speed-levers) in a temporary worktree on top of `f754e88ba` (initial research diff archived at [`trackB-exp-f754e88ba.patch`](../bench/qwen4-speed/raw/trackB-exp-f754e88ba.patch) — none of the initial B1a/B1b/B2-`RENORM=1` experiments shipped; only the follow-up B2b zero-overhead `RENORM=0` `view_k` discovery below shipped opt-in as `0c2932dbc`):

- **B2 — Training-free Dynamic Top-P vs. Static Top-K MoE routing (REJECTED on quality):**
  - Because CPU (`ggml-cpu.c`, `repack.cpp`) and CUDA (`mmvq.cu`, `mmid.cu`, `ggml-cuda.cu`) `MUL_MAT_ID` already skip `id == -1`, Dynamic Top-P (`k ∈ [3, 8]`, renormalized weights) required only a tiny `ggml_map_custom2` filter in `build_moe_ffn` plus an `id < 0` skip in `sched_copy_experts`.
  - Full 8-point KL sweep against `/tmp/qwen4-kl/base.kld` ([`trackB2-kl-pareto-20261217.txt`](../bench/qwen4-speed/raw/trackB2-kl-pareto-20261217.txt)) + bracketed `llama-bench` speed sweep ([`trackB2-speed-pareto-20261217.txt`](../bench/qwen4-speed/raw/trackB2-speed-pareto-20261217.txt), baseline `tg256 = 29.14 tok/s`, no MTP):

| Config | Real-text `mean_k` | `tg256` (tok/s) | Speedup | `PPL` ratio | `Mean KLD` | `Same top p` |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`k = 8`) | `8.00` | `29.14` | `—` | `1.000` | `0.000` | `100.0%` |
| Dynamic `top_p=0.90` (`min_k=3`) | `7.11` | `30.10` | `+3.3%` | `1.048` | `0.129` | `90.2%` |
| Static `k = 7` | `7.00` | `30.44` | `+4.5%` | `1.043` | `0.132` | `89.8%` |
| Dynamic `top_p=0.85` (`min_k=3`) | `6.72` | `32.61` | `+11.9%` | `1.094` | `0.182` | `88.2%` |
| Dynamic `top_p=0.80` (`min_k=3`) | `6.06` | `33.04` | `+13.4%` | `1.142` | `0.290` | `85.2%` |
| Static `k = 6` | `6.00` | `34.10` | `+17.0%` | `1.112` | `0.271` | `85.7%` |
| Static `k = 5` | `5.00` | `37.18` | `+27.6%` | `1.234` | `0.468` | `81.0%` |

  - **Verdict (initial `RENORM=1` sweep):** Renormalizing surviving weights back to `1.0` caused a steep quality cliff (`+4.3%` PPL at `k=7`, `+11.2%` at `k=6`), and `ggml_map_custom2` imposed a `~1.5–2.0 ms/tok` fixed scheduler tax (`k=8→7` gained only `+4.5%` vs `+12.0%` for `k=7→6`).

- **B2b — Follow-up root-cause discovery (`RENORM=0` + zero-overhead `view_k` slice, 2026-12-17, MAJOR FINDING):**
  - Auditing B2 uncovered **two crucial hidden factors** (archived probe [`trackB2b-probe-f754e88ba.patch`](../bench/qwen4-speed/raw/trackB2b-probe-f754e88ba.patch), 40-layer router profile [`trackB2b-router-profile-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-router-profile-20261217.txt), 20-point ablation matrix [`trackB2b-ablations-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-ablations-20261217.txt), and zero-overhead speed sweep on `qwen4oblit-fast` [`trackB2b-viewk-speed-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-viewk-speed-20261217.txt)):
    1. **40-layer router profile:** Layers `0–24` are remarkably flat (`w0 ≈ 0.19–0.22`, `w7 ≈ 0.089–0.094`, `w7/w0 ≈ 0.45–0.51`), while layers `25–39` are much spikier (`w0 = 0.26–0.31`, `w7 = 0.068–0.076`, `w7/w0 = 0.28–0.35`; pre-norm `sum(top_8)` over 256 experts is `0.08–0.16` everywhere).
    2. **Do NOT renormalize kept weights (`RENORM=0`):** Renormalizing surviving experts (`w_j / sum_kept`) inflates routed output relative to Qwen4's unscaled shared expert (`ffn_shexp`) and 4-stream Hyper-Connection residual (`res_hc`), multiplying PPL degradation by **`2.4×`–`10×`** (`k=7`: `1.0534 → 1.0082`, **`6.5×`** lower; `k=6`: `1.1142 → 1.0479`, **`2.4×`** lower; `top_p=0.85`: `1.0937 → 1.0091`, **`10×`** lower; `min_p=0.30`: `1.2884 → 1.0286`, **`10×`** lower!). Note that stock `--override-kv qwen4exp.expert_used_count=int:7` normalizes over top-7 (`RENORM=1` = `+5.3%` PPL), whereas normalizing over top-8 and dropping the 8th expert without renormalizing drops PPL to **`+0.82%`** (`+0.41%` above the `1.0041` FP noise floor!).
    3. **Zero-overhead `view_k` slice (eliminates `ggml_map_custom2` tax):** Because CUDA `topk-moe.cu` already outputs top-8 experts in strictly descending order via iterative argmax, taking a 2-line `ggml_cont(ggml_view_*)` slice of `[0..k-1]` right after `topk_moe` matches `statk_ren0` KL to 6 decimal places with **zero custom CPU ops** — unlocking **`+11.5%` decode (`29.70 → 33.10 tok/s`) and `+16.7%` `pp64` (`114.9 → 134.1 tok/s`)** directly on top of `UD-IQ4_XS-fast` at `k = 7`!

| B2b Config (4×2048 KL vs `base.kld`, speed on `qwen4oblit-fast`, no MTP) | `glob_k` | `PPL` ratio | `Mean KLD` | `Same top p` | `tg256` (tok/s) | `pp64` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`k = 8`, FP noise floor `profile`) | `8.00` | `1.0041` | `0.0436` | `93.92%` | `29.70` (`—`) | `114.9` (`—`) |
| `statk7_ren1` (naive renorm / `--override-kv k=7`) | `7.00` | `1.0534` | `0.1457` | `88.69%` | *(custom op)* | — |
| **`view_k7_all`** (`k = 7`, **`RENORM=0`**, 0-overhead view) | **`7.00`** | **`1.0082`** | **`0.1111`** | **`90.37%`** | **`33.10 (+11.5%)`** | **`134.1 (+16.7%)`** |
| **`view_k7_L2_38`** (`k = 7` on `blk.2..38`, **`RENORM=0`**) | **`7.08`** | **`1.0062`** | `0.1139` | **`90.40%`** | **`32.64 (+9.9%)`** | **`130.0 (+13.1%)`** |
| `topp85_mk5_ren0` (`top_p=0.85, min_k=5`, **`RENORM=0`**) | `6.71` | `1.0091` | `0.1448` | `89.00%` | `32.58 (+9.7%)` | `126.9 (+10.4%)` |
| `statk6_ren1` (naive renorm) | `6.00` | `1.1142` | `0.3063` | `84.31%` | *(custom op)* | — |
| **`view_k6_all`** (`k = 6`, **`RENORM=0`**, 0-overhead view) | **`6.00`** | **`1.0479`** | `0.2099` | `87.73%` | **`35.12 (+18.3%)`** | **`146.3 (+27.3%)`** |

  - **Verdict & deployment (`0c2932dbc`):** While `k = 7` (`RENORM=0`) still has `Mean KLD 0.111` (not strictly lossless like Track A's `0.044`), its **`+0.82%` PPL (`+0.62%` on `blk.2..38`)** for **`+11.5%` decode / `+16.7%` `pp64` stacked on top of `UD-IQ4_XS-fast`** is a strong opt-in speed lever (`6.5×` cleaner than stock `--override-kv expert_used_count=7`). Landed env-gated as `QWEN4_MOE_VIEW_K` in `../llama.cpp-qwen4-laptop` (`0c2932dbc`, [`patches/llama.cpp-qwen4-moe-view-k.patch`](../patches/llama.cpp-qwen4-moe-view-k.patch)); greedy `harness.py` with `MTP=1` (`20261217-182905-qwen4oblit-fast-vk7`) hit **`33.9–37.2 tok/s`** prose, **`36.79 tok/s`** 16K decode (**`+14.6%`**), **`37.45 / 36.54 tok/s`** 32K agentic decode, **`5,590 MiB`** peak VRAM (**`−156 MiB`**), and **`1,710 MHz`** median SM clock. **Kept opt-in (`MOE_VIEW_K=0` default on both `qwen4` and `qwen4oblit`)** after live C debugging replay & `pibench` (`4/6` vs `6/6` at `k=8` + stock sampling + `reasoning_budget_tokens=1024`) showed stacking `view_k=7` (`0.111` KLD) on abliteration (`0.191` KLD) hurt multi-step debugging reliability; switching `qwen4oblit` from `top_k=0 / min_p=0.08` to stock `top_k=20 / min_p=0` alone recovered `+10–12%` decode speed (`28.9 → 31.6–33.0 tok/s`) losslessly (see [qwen4-35b-a3b-obliterated.md](models/qwen4-35b-a3b-obliterated.md)).

- **B1a — `blk.40` MTP `k = 4` only (`QWEN4_MTP_TOP_K=4`, lossless but negligible on GPU):**
  - 100% bit-exact greedy parity and identical MTP acceptance (`94.6%` code, `70.5%` prose), but since `blk.40` already lives in GPU VRAM (`16.5 → 8.25 MiB`), measured decode gain was only **`+0.9%`** (`30.49 → 30.79` / `27.26 → 27.49 tok/s`). Not worth maintaining a fork patch (would only matter if `blk.40` were forced onto CPU).

- **B1b — Zero-copy BPE-prefix `blk.40` vocab trim (`QWEN4_MTP_VOCAB_TRIM=96000`, NOT shipped):**
  - Profiling Qwen4's `248,320`-token vocabulary revealed a hard layout cliff at token **`~95,744`**: `[0..95,744)` is `95.8%–97.1%` ASCII/English+code, `[95,744..147,456)` is `0.0%` ASCII pure CJK, and `[147,456..248,320)` holds multilingual + 276 special control tokens (`<|im_end|>`, `<tool_call>` at `248,058`, etc.).
  - Slicing `model.output` via zero-copy GPU `ggml_view_2d` (`0..95,999`, `0` extra VRAM, cutting `244.1 MiB` / `61.3%` of `blk.40`'s `397.9 MiB` LM-head read) gave `+5.6%` on short prompts under an `885 MHz` GPU clamp (`30.66 → 32.37` code, `27.46 → 29.02` prose).
  - **However**, full `harness.py` at normal **`1,500–1,620 MHz` boost** (`20261217-165955-trackB1-v96k` vs. same-clock control `20261217-170258-trackB1-ctrl-base`, which passed `6/6` `greedy_check.py`) showed only `+0.7%–2.4%` prose (`33.68 → 34.40`), no net `ctx16k` gain (`31.92` vs `33.81 tok/s` at identical `113/141` acceptance — saving `< 1 ms` out of `~52 ms` per 2-token cycle at full GDDR6 bandwidth), while masking out trailing special tokens (`<tool_call>` at `248,058`) missed tool-call drafts and flipped greedy parity on `agentic32k`. **Verdict:** not worth the C++ divergence or multilingual/special-token caveat; dropped (not shipped).

### How long each item takes (estimate, 2026-12-13)

Two kinds of numbers here. **[measured]** comes from this investigation's own record: the `time` field of
[`ledger.jsonl`](../bench/qwen4-speed/ledger.jsonl) (start to start of consecutive runs, so it includes the short
look at each result) and the commit times. **[judgment]** is my guess: nothing in the record times that step.

What the record shows, and it applies to every item:

- A harness run with all four workloads (`prose,ctx16k,agentic32k,agentic48k`): median 9.4 min, 8.8–11.2 min
  over 5 runs (`base`, `up1213`). **[measured]**
- A run with two workloads: median 4.0 min, 2.5–4.5 min over 9 runs. **[measured]**
- A 10-minute `sustain` run: 10.4 and 11.3 min. **[measured]**
- The loader probe (two small commits in `src/llama-model-loader.cpp`, one failed load, one rebuild): 26 min
  from the end of the previous run to the working run. **[measured]**
- The whole investigation, from the plan commit to phase 5: 4.4 h; phase 4 alone (21 runs): 2.6 h. **[measured]**
- These are times when the work ran without waiting for anyone. Root steps wait for the user: the
  peekexec request for `root_readonly.sh` timed out twice overnight. **[measured]**
- Not in the record: the KL check, the pibench 18-task run, the vision OCR check, the 120K fill run, the
  upstream build (its time is mixed into a 32.6 min gap with other work) and download speeds. Every estimate
  that uses them is **[judgment]**.

| # | Machine time | Basis | Work around it | Basis | Total |
|---:|---|---|---|---|---|
| 1 | 2 full harness runs ≈ 20 min | [measured] | the build exists; only the `QWEN4_LLAMA` default, the model page and `reproduce.md` change; guardrails (KL, pibench, OCR, 120K fill) 1–1.5 h | [judgment] | 1.5–2 h |
| 2 | 2 full harness runs ≈ 20 min, a 120K fill run | runs [measured], fill [judgment] | the launcher's MTP switch is one `if` (`scripts/run-qwen.sh` lines 620–628) to open to `qwen4` plus the `-ot` flag; guardrails again | code size [measured], time [judgment] | 1–2 h; doing #1 and #2 together saves one guardrail pass |
| 3 | 2 short runs ≈ 8 min, a 64K fill run | runs [measured] | one launcher profile, plus checking whether NCMOE 38 fits | [judgment] | ≤ 1 h |
| 4 | 2 or more `sustain` runs ≈ 22 min | [measured] | two root steps, each waiting for the user's password | [judgment]: it depends entirely on when the user is there | 1 h with the user present; otherwise open-ended |
| 5 | 2 full harness runs ≈ 20 min | [measured] | porting d2t (upstream #29143) to `qwen4exp` and building the d2t tensor: new llama.cpp code nobody here has read in detail. The loader probe (26 min) is the nearest measured change, and it was much smaller | [judgment], could be off by 2× or more | 0.5–2 days |
| 6 | a ~21 GB download, the audit, 2 full harness runs ≈ 20 min, a KL check | runs [measured], the rest [judgment] | finding the file and pinning its revision and sha256 | [judgment] | ~half a day, plus the download |

So items 1–3, which carry almost all of the measured gain, take about half a day. That total is
**[judgment]**, built on the measured run times above.

## Disk budget (guidance)

Estimated 2026-12-12. Free then: 95 GB of 916 GB on the data disk (`backup`, repo and `models/`, 90% used),
93 GB on the system disk (`/`, where the scratchpad lives).

| Item | GB | Kept? |
|---|---:|---|
| UD-IQ3_XXS shard 1 | 17.2 | yes |
| CodeMTP head: BF16 download + our Q8_0 | 5.8 | delete the BF16 after converting → 2.0 |
| Unsloth MTP Q8_0 + DFlash Q8_0 (optional) | 2.4 | yes |
| 1–2 extra llama.cpp worktrees for patches | ~5 | while working |
| `nsys` / `perf` traces | ~10 | scratch |
| Reference logits for KL divergence (20 × 2048 tokens, 248K vocabulary) | ~20 | scratch |
| Ledger, logs, raw output | ~1 | committed |
| **Peak** | **~62** | **~27 long-term** |

How to keep it there:

- **Don't download shard 2 of UD-IQ3_XXS.** It is the same file as UD-IQ4_XS's shard 2 (the n-gram table,
  same sha256 `419b9385…`, 11.5 GB): hard-link it.
- **Don't download `beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`'s 44.7 GB model.** The CodeMTP head is a separate
  3.8 GB BF16 file in the same repo.
- **Put traces and KL logits on the system disk** (scratchpad), so the data disk stays near 92%. Summarize
  them with a script and delete them; commit only the summaries.
- **The KL logits scale with the token count:** 8K tokens is ~4 GB. The ~20 GB figure is our estimate of
  `llama-perplexity`'s file (2 bytes × vocabulary per token); check it on the first run.
- **Stop at ~30 GB free on the data disk.** If space runs short, retired models in `models/` (see the
  [graveyard](graveyard.md)) go first, after the user agrees.

## Questions for the user

- Is a separate "fast, 32K context" profile acceptable next to the 128K default, if KV or buffers are the
  limit?
- Are lossy changes (k=4, smaller quant) in scope, or only lossless ones?
- Do runs happen at night (more VRAM free) or must everything fit the daytime budget?

[ideas-not-code]: up-next.md#ideas-to-borrow
