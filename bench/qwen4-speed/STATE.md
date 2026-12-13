# Qwen4 laptop speed investigation: state

Plan and results: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md). Read this file first on any restart.

## Now

- Phases 0, 1, 2, 3: written up and committed (phase 1.7, heat over 10 min, still to run: `--workloads sustain`).
- Phase 4 (probes), in this order. All on the upstream build unless said (`--env QWEN4_LLAMA=<abs path to
  ../llama.cpp-qwen4-laptop>`, tag prefix `u-`):
  1. Downloads running (`scripts/download-models.sh qwen4iq3 qwen4mtp qwen4codemtp`, log in the scratchpad).
     Don't load a model until it ends. Then audit each new GGUF (`utils/audit-gguf.py`), record in docs/security.md.
  2. KL check, upstream vs ours: `llama-perplexity` on both builds (both built), fixed text, base logits in the
     scratchpad (~4 GB for 8K tokens).
  3. Prefill: `-ub 2048` / `4096` with NCMOE 39/40 at 128K, and at 64K context; does it fit, what prefill.
  4. MTP depth 1 (`--spec-type draft-mtp --spec-draft-n-max 1`, `--spec-draft-p-min`), built-in head vs Unsloth's
     Q8_0 head (`--shard MTP/...`) vs CodeMTP (BF16, maybe quantize to Q8_0 with `llama-quantize`, built).
  5. k=4 experts (`--override-kv qwen4exp.expert_used_count=int:4`), tool-less decode + a quality note (lossy).
  6. UD-IQ3_XXS (lossy): decode, prefill, KL vs IQ4_XS.
  7. Threads 4 vs 6 on the sustained run (heat).
- Then phase 5: implementation plan in the doc.

## Findings (details in the doc)

- Decode not RAM-bound: ~18 ms CPU experts + ~24 ms GPU work per token; GPU at 885 MHz.
- Prefill PCIe-bound (6.5 GB/s, ~18.8 GB of experts copied per ubatch).
- Upstream b344b48b1: +29-41% long-context decode, -13-19% tool-result time; greedy text differs.
- Unsloth replaced UD-IQ4_XS shard 1 after our pin (`513d029c...` -> `9ac1d6d2...` at rev 3260a77): not
  investigated; our pinned file is what everything was measured on.

## Waiting on the user (root, via peekexec)

- `root_readonly.sh` (dmidecode memory + Dell thermal mode, read-only): timed out twice (user asleep).
- Locked GPU clocks (`nvidia-smi -lgc`) or a firmware thermal mode change: would need an OK, not asked yet.
- `perf` (paranoid 4): not needed so far.
