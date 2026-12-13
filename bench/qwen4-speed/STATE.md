# Qwen4 laptop speed investigation: state

Plan, results and the phase 5 implementation plan: [docs/qwen4-laptop-speed.md](../../docs/qwen4-laptop-speed.md).
Read this file first on any restart.

## Now (2026-12-13)

- Phases 0-4 done and committed; phase 5 (the plan, 6 items) written. Nothing of phase 5 is built (the user decides).
- Numbers: `python3 bench/check_numbers.py` (qwen4-speed sections) recomputes every figure in the doc from
  ledger.jsonl and raw/.
- Builds: ../llama.cpp-qwen4-laptop is on branch `qwen4-laptop-mtp-shard` (upstream b344b48b1 + two loader probe
  commits that act only when an MTP block is passed with --shard), tests enabled for test-backend-ops.
  ../llama.cpp-sync1204 untouched (the A/B baseline).
- Downloads done, all audited (docs/security.md): UD-IQ3_XXS (shard 2 hard-linked), Unsloth MTP Q8_0 + DFlash,
  CodeMTP BF16. None of them is used by the plan; they could be deleted (~23 GB) if the user agrees.

## Waiting on the user

- Phase 5 choice: which items to build.
- Root, via peekexec (timed out twice at night): `bench/qwen4-speed/root_readonly.sh` (dmidecode memory, Dell
  thermal mode, read-only), then the GPU clock probe (item 4: thermal mode or `nvidia-smi -lgc`), which changes state.
- Item 6 (Q4_K gate/up experts) needs a ~21 GB download: ask first (disk 74 GB free).
