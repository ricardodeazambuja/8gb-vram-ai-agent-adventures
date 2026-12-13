# Qwen4 laptop speed investigation: state

Plan and results: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md). Read this file first on any restart.

## Now

- Phases 0, 1, 2, 3: written up and committed (phase 1.7, heat over 10 min, still to run: `--workloads sustain`).
- Phase 4 done so far (committed, numbers in check_numbers.py): KL noise floor + upstream (same as floor);
  -ub 2048/4096 (+NCMOE 40, 64K); MTP depth 1/2 (+p-min); candidate profile u-mtp1-ub2048-nc40; k=4/k=6 (out:
  KLD 18x / 6.6x the floor); heat 10 min t6 vs t4 (no loss, no gain).
- Phase 4 also done: other MTP heads (Unsloth Q8_0, CodeMTP: no gain; loader probe on branch
  qwen4-laptop-mtp-shard, built into ../llama.cpp-qwen4-laptop/build; the probe acts only with an MTP --shard).
- Phase 4 left: UD-IQ3_XXS download running (download3.log in the scratchpad; no model loads until it ends) ->
  audit + security.md row -> speed (prose, agentic32k) + KL (kl_check.sh u-iq3 with MODEL=...). DFlash
  (`--spec-type draft-dflash -md MTP/dflash-...gguf --spec-draft-n-max 4|8`) on prose + agentic32k.
- Phase 5: drafted in the doc (5 items); fill in IQ3_XXS and DFlash, then the Status line -> phases 0-4 done.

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
