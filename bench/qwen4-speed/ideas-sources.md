# Phase 3 sources: what the two repos did, and why (ideas only)

Read 2026-12-12 with `gh api` (nothing cloned or run). Their numbers are theirs, on their hardware: none of them
is a claim about this laptop.

- **enruben/qwen4-vulkan-880m**: `README.md`, `optim/README.md`, `optim/THEORY.md`, `optim/PLAN.md`. Radeon 880M
  iGPU, unified memory, 64 GB DDR5-5600 (~82 GB/s). The GPU computes every expert: there is no CPU-expert split.
- **Betelgeuse-AI/Betelgeuse**: `docs/benchmarks.md`, `docs/models.md`, `docs/betelgeuse.md`,
  `docs/betelgeuse-512k.md`, `docs/moe-cache.md`, `docs/hardware.md`, `docs/speculative.md`,
  `research/qwen4/q3.7`, `q3.8`, `q3.9`, `q3.15`, `q3.19`, `q3.21`. RTX 3060 12 GB, PCIe 4, i5-12400,
  single-channel DDR4 (19.3 GB/s).

## Betelgeuse's expert cache: why it pays there and not here

It is the same `--moe-cache-mib` / `--moe-cache-cpu-share` feature our builds have. Whole experts (gate, up, down)
sit in a VRAM slot bank, evicted by a decayed-use-count LRU (half-life 128 tokens, 8 classes); hits run on the GPU,
misses are uploaded over PCIe and also run on the GPU (a share F of misses goes to the CPU once the cache is full).
Sized at 2800–4096 MiB, with 25 of 40 MoE layers in pinned host RAM. Their own measurements (`q3.19`, `q3.21`): the
CPU wins only for an expert used by exactly 1 token (52 µs CPU vs ~77 µs upload + GPU at 22 GB/s); cpu-share 0.25
is noise (+0.8% / −2.9%; +1% prose, −6% code); a learned prefetch oracle gave 0 to −16%. The cache works for them
because a 3–4 GB cache holds 30–40% of the host expert bytes and their CPU path is slow (single-channel RAM). Here
the cache gets ~1.1 GB (6%), the link is PCIe 3 and the CPU path has twice their RAM bandwidth: our 0% fits.

## Ideas, with their evidence

| # | Idea | Source | Their gain (their hardware) | Lossless |
|---|---|---|---|---|
| 1 | Phase-aware prefill: drop the expert cache during prefill, use the VRAM for a bigger ubatch | Betelgeuse `q3.8`, `q3.21` | 16K prefill: ub512 958, ub1024 1352, ub2048 1854, ub4096 2325 tok/s | yes |
| 2 | 2048-token prefill batches | 880M item 9 | no isolated number; ub512 ~17% slower | yes |
| 3 | Verify batch grouped by expert: each expert read once | 880M patch 0020 | consecutive tokens share 3.49 of 8 experts (80,652 pairs); +3% (2 tokens), +4.6% short decode, +3–7% code | yes (same summation order) |
| 4 | Trimmed draft vocabulary (d2t, 64K) | 880M item 3 | draft step 6.2 → 2.0 ms, +2–7% decode; 32K lost acceptance | yes |
| 5 | CodeMTP head + adaptive depth (1 token, more while p ≥ 0.35) | 880M items 2, 17 | prose +1.6%, predictable/long context +20%; fixed depth 4–5 lost 7–22% | yes |
| 6 | DFlash2 block drafter (up to 7 tokens, batched verify) | Betelgeuse | 104.7 vs 62.9 tok/s, acceptance 4.5; batched verify not bit-identical; 880M measured it worse than stock MTP (2.04 vs 2.15 tokens a step) | no (batched) |
| 7 | Fuse small ops and router weights into the expert matmul | 880M items 4, 11, 14–16 | +2–5% decode, +3–4% prefill (Vulkan) | yes (one patch not) |
| 8 | Sparse-attention prefill from the indexer's picks | 880M items 7, 8, 12, 16 | +0.3–7% per patch at 32–48K | check |
| 9 | Lazy mmap of the n-gram table | 880M item 6 | −10.7 GiB RAM, −0.5% speed | yes (we already have it: `--lazy-mode auto`) |
| 10 | Few-row MMQ instead of MMVQ for IQ3 experts on the GPU | Betelgeuse `q3.21` | +4–8% decode on IQ3_XXS | yes |

Not measured in the sources: 880M's MTP ceiling and its "~14.4 GB quant" profile (`THEORY.md`, analytical), and
its 41K prefill row (older build). Both warn that heat or swap spoils measurements (DDR5 at 80 °C lost ~40%).

Why idea 3 matters most here: decode verifying 2 tokens read about twice the experts on our CPU path (MTP
depth 1, [model page](../../docs/models/qwen4-35b-a3b.md#our-numbers)). If the CPU's MUL_MAT_ID doesn't already
read a shared expert once, the 2-token verify would read ~12.5 unique experts per layer instead of 16.
