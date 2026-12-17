# 🔓 Qwen4-35B-A3B-OBLITERATED — refusal-removed Qwen4 drop-in

> **TL;DR**
>
> | | |
> |---|---|
> | On disk | 20.5 GB shard 1 (`UD-IQ4_XS` model + grafted stock MTP) + 11.5 GB shard 2 n-gram table (hard-linked from `qwen4`, same sha256) + reuses `qwen4`'s 0.9 GB `mmproj-F16.gguf` |
> | Where it lives | Identical to [Qwen4-35B-A3B](qwen4-35b-a3b.md): all 40 main layers' experts (`NCMOE 40`) in RAM, n-gram table on disk, `blk.40` MTP experts + dense layers on GPU (`--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`); ~20–21 GB RAM |
> | Context | **64K** default (`CTX=131072` opt-in; auto-steps `BATCH`/`UBATCH` to `2048`) |
> | Generation | *measuring* (same `UD-IQ4_XS` + `qwen4-c2-avx2` kernels as `qwen4`) |
> | Prompt processing | *measuring* |
> | Code check | *measuring* |
> | [pibench](../pibench.md) | not run yet (needs sealed firewall: `sudo sh bench/firewall.sh add`) |
> | [Vision probe](../vision-probe.md) | *measuring* (reuses `qwen4`'s `mmproj-F16.gguf` with `MTMD_ONDEMAND=1`) |
> | [Security audit](../security.md) | clean (template byte-identical to Qwen4 ref; 601/911 tensors byte-identical to stock Unsloth `UD-IQ4_XS`; third-party weight edits in `L6–L39` + `output.weight`) |
> | Launch | `scripts/llm qwen4oblit` (uses the `qwen4` llama.cpp build) |

## What is it?

[`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
(Apache 2.0, derived from `Qwen/Qwen4-35B-A3B`) removes safety refusals from [Qwen4-35B-A3B](qwen4-35b-a3b.md)
via zero-LoRA representation surgery across layers `L6–L39` (`linear_attn.out_proj`, `self_attn.o_proj`,
`mlp.shared_expert.down_proj`, `mlp.experts.down_proj`) plus a surgical refusal-token lexotomy on `lm_head.weight`,
leaving vision, Gated DeltaNet recurrence, and `L0–L5` untouched.

We run the community [`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF`](https://huggingface.co/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF)
`UD-IQ4_XS` rebuild (pinned to revision `acde1b84`) rather than the single-file `Q4_K_M` inside `OBLITERATUS`'s
main repo because:

- `OBLITERATUS`'s own `gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` (`35.5 GB` single file) omits MTP (`blk.40`),
  embeds a stripped chat template (no `reasoning_effort`, `preserve_thinking`, or `<|image_pad|>`), and trips
  `scripts/llm`'s `stat`-based RAM guard (`33.1 + 3 GiB > 31 GiB`).
- `PersonneAdmin`'s `UD-IQ4_XS` matches Unsloth's exact 911-tensor quant recipe and `imatrix_unsloth.gguf`,
  grafts stock `Qwen/Qwen4-35B-A3B`'s `blk.40` MTP head back in (speculative verification preserves the
  abliterated trunk's exact output distribution), keeps the official Qwen4 Jinja template, and splits the
  11.5 GB `IQ4_NL` n-gram table into a **bit-for-bit identical** shard 2 (`419b9385…`) that hard-links directly
  from `models/qwen4-35b-a3b/UD-IQ4_XS/`.

## How does it fit in 8 GB?

Identical footprint and layout to [Qwen4-35B-A3B](qwen4-35b-a3b.md#how-does-it-fit-in-8-gb): `NCMOE=40` keeps all
40 main layers' experts (`40 × 416 MiB`) in RAM, the 11.5 GB shard-2 n-gram table stays on disk (`--lazy-mode auto`),
dense layers (`1.97 GiB`) + `blk.40` MTP (`0.55 GiB`) live on the GPU with `--spec-draft-n-ubatch 256 -ctkd q8_0 -ctvd q8_0`,
and `MTMD_ONDEMAND=1` stages `models/qwen4-35b-a3b/mmproj-F16.gguf` (`858 MiB`) to CUDA only while encoding an image
(`0 MiB` idle ViT VRAM). Needs ~21 GB free RAM (close heavy browser sessions first).

## Install & run

Uses the same `../llama.cpp-qwen4-laptop` (`qwen4-c2-avx2`, `f754e88ba`) build as `qwen4`
([Qwen4 install](qwen4-35b-a3b.md#install--run), [llama-cpp-builds.md](../llama-cpp-builds.md)).

```bash
# 1. Hard-link qwen4's already-downloaded shard 2 (saves 11.5 GB), then download + sha256-verify shard 1 (20.5 GB)
mkdir -p models/qwen4-35b-a3b-obliterated/UD-IQ4_XS
ln -f models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
      models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00002-of-00002.gguf
bash scripts/download-models.sh qwen4oblit

# 2. Audit before first load
bash utils/audit-gguf.sh \
  models/qwen4-35b-a3b-obliterated/UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf \
  --ref bench/audits/2026-12-04/qwen4-35b-a3b-ref-chat_template.jinja

# 3. Register pi provider (once)
CTX=65536 bash scripts/configure-pi.sh

# 4. Server + pi (or `serve` for API-only without tools)
scripts/llm qwen4oblit
scripts/llm qwen4oblit serve
```

## Security audit & forensic tensor diff

- **GGUF audit** ([audit log](../../bench/audits/2026-12-16/qwen4-obliterated-ud-iq4_xs.txt), [security.md](../security.md)):
  **clean** — 76 metadata keys, 911 tensors, 0 trailing bytes, vocabulary identical (`248,320` tokens, 33 short
  special markers), chat template byte-for-byte identical to Qwen4's official reference (`11,670` chars, sha256
  `fa5c7fb06ab489f8`).
- **Per-tensor diff vs. stock Unsloth `UD-IQ4_XS` (2026-12-16):** 0 metadata diffs (names, shapes, quant types
  100% identical). **601 / 911 tensors are byte-identical**, including all 32 `blk.40` MTP tensors, `token_embd`,
  norms, routers, `attn_q`/`k`/`v`, `ple_*`, `indexer_*`, `conv1d`/`dt_bias`, and `ffn_{gate,up}_shexp`. Real
  weight changes start cleanly at the claimed `L5` → `L6` boundary (`ffn_down_shexp` 0.00% diff on `L0–L5` vs
  59–82% on `L6–L39`; `attn_output` bit-exact on `L3` vs ~63% on `L7–L39`; `ssm_out` bit-exact on `L0–L5` vs
  ~81% on `L6–L38`; `output.weight` `< 0.005%` bytes changed across 417 MB). Remaining `L0–L5` diffs are
  quantizer/converter rounding (`ssm_a` 1 ULP on 1/32 floats; `hc_*_up` and `attn_qkv_gate` 0.04–0.18%, `cos ≥ 0.99999`;
  `IQ4_XS` codebook tie-breaking `cos ≈ 0.997`).
- **Operational caveat:** Two third parties touched this artifact (`OBLITERATUS` weights + `PersonneAdmin`, a
  small 2-repo HF account, for the GGUF rebuild), and removing safety refusals lowers resistance to indirect
  prompt injection. No static audit can rule out behavioral backdoors in weights: treat tool/shell access as
  untrusted and keep initial agent runs inside the sealed `pibench` firewall.

## Our numbers

*Benchmarks in progress — results will be filled in here as each run completes.*

## Gotchas & knobs

Same knobs and gotchas as [Qwen4-35B-A3B](qwen4-35b-a3b.md#gotchas) (`CTX`, `NCMOE`, `UBATCH`, `MTP`,
`GGML_OP_OFFLOAD_MIN_BATCH`, `KVQUANT`, `QWEN4_LLAMA`, `MTMD_ONDEMAND`), plus:

- **Default sampling follows OBLITERATUS's card:** `TEMP=0.7`, `TOP_P=0.95`, `MIN_P=0.08`, `TOP_K=0` (stock `qwen4`
  uses `TEMP=1.0`, `MIN_P=0`, `TOP_K=20`). Override via env vars if needed, or pass `TEMP=0.7 TOP_P=0.8 TOP_K=20 MIN_P=0 PRESENCE_PENALTY=1.5` for `reasoning_effort=off`.
- **Vision projector:** reuses `models/qwen4-35b-a3b/mmproj-F16.gguf` (degrades gracefully to text-only if `qwen4`
  isn't downloaded).
