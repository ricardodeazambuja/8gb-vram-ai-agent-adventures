# 🧭 Qwen4-35B-A3B on this laptop: investigation plan

Started 2026-12-12. **Status: phases 0–4 done, phase 5 (the plan) written 2026-12-13; nothing of it built yet.** Run state: [`bench/qwen4-speed/STATE.md`](../bench/qwen4-speed/STATE.md).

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
