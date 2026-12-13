# Qwen4 laptop speed investigation: state

Plan and results: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md). Read this file first on any restart.

## Now

- Phases 0, 1, 2, 3: written up and committed (phase 1.7, heat over 10 min, still to run: `--workloads sustain`).
- Phase 4 done so far (committed, numbers in check_numbers.py): KL noise floor + upstream (same as floor);
  -ub 2048/4096 (+NCMOE 40, 64K); MTP depth 1/2 (+p-min); candidate profile u-mtp1-ub2048-nc40; k=4/k=6 (out:
  KLD 18x / 6.6x the floor); heat 10 min t6 vs t4 (no loss, no gain).
- Phase 4 left: downloads running (`download-models.sh qwen4mtp qwen4codemtp qwen4iq3`, log
  scratchpad/download2.log; no model loads until it ends) -> audit each GGUF, record in docs/security.md ->
  probe Unsloth MTP head / CodeMTP head vs built-in head (acceptance, decode), UD-IQ3_XXS (speed + KL),
  DFlash if time. GPU clock: needs root (nvidia-smi -lgc), batch for the user.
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
