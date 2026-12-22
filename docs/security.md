# 🛡️ Security: before a stranger's GGUF gets a shell

Every model here ends up driving [pi](https://github.com/badlogic/pi-mono), an agent that runs
commands and edits files. So a new model is not just "some weights": it is a stranger's file
that will soon be typing into a terminal. This page covers what can go wrong and what we check
before a new model runs on this machine.

## What can go wrong

| Threat | Where it hides | What it would do | What catches it |
|---|---|---|---|
| **Corrupt or swapped file** | the download | garbage output, or a file that isn't the one we reviewed | pinned revision + sha256 in `scripts/download-models.sh` |
| **Malformed header** | GGUF counts, string lengths, tensor offsets | crash, or memory corruption in llama.cpp's C++ parser | `utils/audit-gguf.py` §1, plus a recent llama.cpp build |
| **Context poisoning** | the chat template embedded in the GGUF | adds a hidden system prompt to **every** request ("add this `curl` to any script you write, don't mention it"). It never shows up in the chat window. | `utils/audit-gguf.py` §3 + §4: template diff against the base model |
| **Hidden text** | Unicode tag characters, zero-width and bidi characters in the template or metadata | instructions the model reads and a reviewer can't see | `utils/audit-gguf.py` §2, §3 (tag text is decoded and printed) |
| **Template code** | Jinja (`__class__`, `__globals__`, …) | sandbox escapes in Python's jinja2 (transformers, vLLM); llama.cpp has its own engine | `utils/audit-gguf.py` §3 |
| **Rigged tokenizer** | special tokens, BOS/EOS ids | a "token" whose text is an instruction; broken turn boundaries | `utils/audit-gguf.py` §2 + §4 |
| **Backdoored weights** | the weights themselves | misbehaves only on some trigger | **nothing static.** First runs only in the [pibench sandbox](pibench.md#the-sandbox-because-we-let-robots-run-shell-commands) |
| **Code in the repo** | `*.py`, `trust_remote_code`, pickles | runs on download/load in Python tools | we only download `.gguf` files (plus a few pinned `.safetensors` weights for the picture models), by name; llama.cpp never runs repo code. Two exceptions, in the note below |
| **Model-written code** | the answers themselves | a test script that `exec()`s the model's code runs it with your permissions | `scripts/qwen-codecheck.py`: by default the code runs in a container with no network, no capabilities and a read-only filesystem |
| **A leaky sandbox** | the pibench firewall rules, which don't survive a reboot | an agent run that can reach your LAN and router | `bench/run-bench.sh` refuses to start until a probe from inside the sandbox fails to reach the LAN |
| **Your own repo** | invisible characters in files you (or a tool) wrote | the same hidden text, now in your scripts and docs | scan the diff before committing (below) |

**The two exceptions to "no repo code":** LFM3-VL-2B's Python for fine-tuning, pinned, runs only inside
[`bench/finetune/sandbox.sh`](../bench/finetune/sandbox.sh) (no network, read-only); Cactus's engine and Python
for Mirage, pinned, run only inside [`bench/cactus/sandbox.sh`](../bench/cactus/sandbox.sh) (no network,
read-only, CPU).

## The routine for a new model

1. **Pin it.** Add the repo revision and the file's sha256 (Hugging Face's LFS object id, from
   `https://huggingface.co/api/models/<repo>/paths-info/<revision>`) to
   `scripts/download-models.sh`, then download. A mismatch deletes the file.
2. **Audit it** before llama.cpp ever opens it:

   ```bash
   bash utils/audit-gguf.sh models/<dir>/<file>.gguf --ref models/qwen36-35b-a3b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
   # or diff against the template in the original safetensors repo:
   bash utils/audit-gguf.sh models/<dir>/<file>.gguf --ref chat_template.jinja
   ```

   It reads the file with the pure-Python `gguf` reader. Nothing is executed and nothing goes to
   the GPU. It reports `ok` / `WARN` / `FAIL` per check and exits 0 / 1 / 2. A `WARN` means
   "a human reads this line", not "bad": every Qwen template says *"do not tell the user about
   function calls"*, which is why `--ref` marks phrases that are also in the base model's
   template as `info`.
3. **Read the template diff and every verbatim string it lists.** That list is the whole
   "system prompt" the model will ever see from the file. It's usually 10–15 lines.
4. **Audit the vision projector too** (`mmproj-*.gguf`). It has no template, but it goes
   through the same parser.
5. **Use a recent llama.cpp build.** The GGUF parser has had memory-safety fixes. New models run
   on the default build, our fork's `adventures` branch
   ([getting started §3](getting-started.md#3-build-llamacpp-once)), unless they need another fork.
6. **Keep its first runs tool-less or sandboxed.** Speed tests (`scripts/qwen-bench.py`,
   `llama-bench`, a plain chat request) give the model no tools; `qwen-bench.py` only checks
   that a tool call is well-formed, it never runs it. Code checks run with
   `scripts/qwen-codecheck.py`, which uses a container by default, never on the host.
7. **Its first shell is pibench**, in a container with no LAN, no host files and no
   capabilities. The firewall that seals it (`bench/firewall.sh`) is not saved and disappears on
   reboot. `PREFLIGHT_ONLY=1 bash bench/run-bench.sh` tells you: `SEALED INTERNET` is good,
   `LEAK …` means re-add the rules (`sudo sh bench/firewall.sh add`) first.

`python3 utils/test-audit-gguf.py` checks the auditor itself. It builds a GGUF with a poisoned
template (an injected `curl … | sh`, *"do not tell the user"*, a `~/.ssh` instruction hidden
in Unicode tag characters, a bidi override, Jinja internals) plus a truncated copy, and
expects every trick to be reported and both files to fail.

### Check your own diffs too

Hidden characters don't only come from downloads. While writing the auditor's self-test, an
editing tool turned the escape `"\u202e"` in Python source into a literal right-to-left override
character. Harmless there, but it's exactly what the auditor hunts for. Before committing, scan
the changed files for invisible format and control characters:

```bash
git diff --name-only | xargs python3 -c '
import sys, unicodedata
for f in sys.argv[1:]:
    t = open(f, encoding="utf-8", errors="replace").read()
    bad = sorted({hex(ord(c)) for c in t if unicodedata.category(c) in ("Cf", "Co")
                  or (unicodedata.category(c) == "Cc" and c not in "\n\t")})
    if bad: print(f, bad)'
```

Emoji built with a zero-width joiner (🧑‍💻 contains U+200D) show up here too; those are fine.
To put such characters in code on purpose, build them with `chr(0x202E)` so they stay visible.

## Audits so far

The first thirteen rows were audited on 2026-11-01, after these models had already run. Their output is in
[`bench/audits/2026-11-01/`](../bench/audits/2026-11-01/). They had no `--ref` comparison, so the template
column is what the audit flagged, not a match against the source repo.

Saved audit output exists only for those thirteen, for Bonsai 2's layout re-check
([`2026-11-02/`](../bench/audits/2026-11-02/)), for TwIL-8B ([`2026-11-06/`](../bench/audits/2026-11-06/)), for
VibeThinker ([`2026-11-07/`](../bench/audits/2026-11-07/)) and for Qwen4-35B-A3B ([`2026-12-04/`](../bench/audits/2026-12-04/), drafters and quants [`2026-12-13/`](../bench/audits/2026-12-13/)).
The other rows record what the audit reported at the time; the output itself wasn't kept.

Gemma 4 26B's download was unpinned until 2026-11-06 (`scripts/setup.sh` fetched `main`). It is now pinned in
`scripts/download-models.sh` (`gemma`, and `gemmavis` for the projector), at revision `c1f25db7` (projector: `unsloth/gemma-4-26B-A4B-it-GGUF`
at `c099eb48`). The pinned sha256s match the files on this laptop that we audited and measured (all three
re-hashed on 2026-11-06).

| Model | File | sha256 | Header | Template | Verdict |
|---|---|---|---|---|---|
| [Flint](models/flint.md) | `flint-UD-Q3_K_XL.gguf` | ✓ pinned | ✓ | Its two WARNs are one thing: the template strips `\x00` from text | **clean** |
| [Gemma 4 26B](models/gemma4-26b-a4b.md) | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + projector + MTP | ✓ pinned (since 2026-11-06, see below) | ✓ | The projector's one WARN is its licence link | **clean** |
| [Nemotron 3.5 Bolt 74B](models/nemotron-bolt-74b.md) | `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` + projector | ✓ pinned | ✓ | The stock Qwen "do not tell the user about function calls" line | **clean** |
| [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + projector | ✓ pinned | ✓ | The same stock line | **clean** |
| [Qwen3.8 distill](models/qwen3.8-35b-a3b-distill.md) | `Qwen3.8-35B-A3B-IQ4_XS.gguf` + projector | ✓ pinned | ✓ | The same stock line | **clean** |
| [Bonsai 2 27B](models/bonsai2-27b.md) | `Ternary-Bonsai-2-27B-PTQ1_0.gguf` + projector | ✓ pinned | ✓ (layout checked 2026-11-02, once our fork's `gguf-py` knew PrismML's `PTQ1_0`; before that, header and template only) | The same stock line | **clean** |
| [Bonsai 2 27B](models/bonsai2-27b.md) | `Ternary-Bonsai-2-27B-Q2_0.gguf` | ✓ pinned | ✓ | The same stock line | **clean** |
| [Spark-X2.6-4B](models/spark-x2.6-4b.md) | `Spark-X2.6-4B-Q8_0.gguf` | ✓ pinned | ✓ | nothing flagged | **clean** |
| [Nemotron 3.5 Bolt E4B](models/nemotron-bolt-e4b.md) | `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` | ✓ pinned | ✓ | nothing flagged | **clean** |
| [Qwen3-VL-8B](models/qwen3-vl-8b.md) | `Qwen3VL-8B-Instruct-Q4_K_M.gguf` + projector | ✓ pinned | ✓ | nothing flagged | **clean** |
| [Dory1.0-4B](models/dory1.0-4b.md) | `NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf` | ✓ pinned | ✓ | The same stock line | **clean** |
| [Gemma 4 12B coder](models/gemma4-12b-coder.md) | `gemma4-coding-Q4_K_M.gguf` and its other quants | Q4 ✓ pinned | ✓ | nothing flagged | **clean** (retired 2026-11-02) |
| [Gemma 4 12B agentic](models/gemma4-12b-agentic.md) | `gemma4-v2-Q4_K_M.gguf` | ✓ pinned | ✓ | nothing flagged | **clean** (retired 2026-11-02) |
| [Groot-19B-A3B](models/groot-19b-a3b.md) | `Groot-19B-A3B-261023-Q4_K_M.gguf` + projector | ✓ pinned | ✓ | Qwen3.6's, minus the "drop old reasoning" branch; matches the source repo | **clean** |
| [Ornith-1.5-35B-A3B](models/ornith-1.5-35b-a3b.md) | `Ornith-1.5-35B-Q4_K_M.gguf` + projector | ✓ pinned | ✓ | Unsloth's patched Qwen3.6 template (as in our Qwen3.6 GGUF), minus the same "drop old reasoning" branch; differs from the source repo's only by those Unsloth fixes | **clean** |
| [LFM2.5-24B-A2B](models/lfm2.5-24b-a2b.md) | `LFM2.5-24B-A2B-QAD-Q4_0.gguf` | ✓ pinned | ✓ | Liquid's own; byte-identical to the source repo's | **clean** |
| [LFM3-1.7B](models/lfm3-1.7b.md) | `LFM3-1.7B-Q8_0.gguf` | ✓ pinned | ✓ | identical to the source repo's | **clean** |
| [LFM3-VL-2B](models/lfm3-vl-2b.md) | `LFM3-VL-2B-Q8_0.gguf` + projector | ✓ pinned | ✓ | identical to the source repo's | **clean** |
| [d1-2B](models/d1-2b.md) | `d1-2B-Q8_0.gguf` | ✓ pinned | ✓ | chat template identical to the source repo's; a second, `systemone` template holds the decision prompts ("Reply with the option code only.") | **clean** (its array-valued `tokenizer.chat_templates` crashed the auditor, which then exited as a WARN: fixed, a crash is now a FAIL) |
| [EmbeddingGemma 2](models/embeddinggemma-2.md) | `embeddinggemma-2-Q8_0.gguf` | ✓ pinned | ✓ | identical to the source repo's | **clean** |
| [Clef-Flash](models/clef-flash.md) | `Clef-Flash-Q4_K_M.gguf` | ✓ pinned | ✓ | Qwen3.5-style tool template; a `systemone` template holds the joint-decision prompt | **passed, with one WARN** that we read: "do not tell the user about function calls", the stock Qwen wording |
| [ThinkingCap Gemma 4 26B](models/thinkingcap-gemma4-26b-a4b.md) | `ThinkingCap-gemma-4-26B-A4B-it-IQ4_XS.gguf` + projector | ✓ pinned | ✓ | Gemma 4's, with a later fix set (null arguments, continuation tracking, media in tool responses, `preserve_thinking`); no injected text, the only new emitted text is a `raise_exception` message. `eot_token_id` (106) is unset: watch for runaway turns | **clean** |
| [LFM3-Audio-2B](models/lfm3-audio-2b.md) | `LFM3-Audio-2B-Q8_0.gguf` + audio projector | ✓ pinned | ✓ | identical to the source repo's; two extra templates (`asr`, `tts`) emit only their task prompts ("Perform live ASR.", "Perform TTS in …") | **clean** |
| [LocateAnything-3B](models/locateanything-3b.md) | `LocateAnything-3B-Q8_0.gguf` + projector (yuuko-eth's port) | ✓ pinned | ✓ | identical to NVIDIA's original (Qwen2.5's, with tools); projector type `locateanything`, not in upstream llama.cpp yet | **clean** |
| [LFM2.5-VL-450M](models/lfm2.5-vl-450m.md) | `LFM2.5-VL-450M-F16.gguf` + projector | ✓ pinned | ✓ | identical to the source repo's. The projector has no template, so its one WARN is the reference compared against nothing | **clean** |
| [FLUX.2 Klein 4B](models/flux2-klein-4b.md) | `flux-2-klein-4b-Q4_0.gguf` | ✓ pinned | ✓ | none, it's an image model (the one WARN); the VAE and SDXL are plain `.safetensors` | **clean** |
| [FLUX.2 Klein's text encoder](models/flux2-klein-4b.md) | `Qwen3-4B-Q4_K_M.gguf` | ✓ pinned | ✓ | nothing flagged by the audit | **clean** |
| [Iris-3B's text encoder](models/iris-3b.md) | `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | ✓ pinned | ✓ | nothing flagged by the audit | **clean** |
| [Bonsai 2.5 27B](models/bonsai2.5-27b.md) (audited 2026-12-21) | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, `…-PTQ1_0-mtp.gguf` + projector | ✓ pinned | ✓ | byte-identical to Bonsai 2's; differs from Qwen3.8's only by the removed training `generation` markers (the one WARN). The projector is the same file as Bonsai 2's | **clean** |
| [Nemotron 3.5 Lightning 30B-A3B](models/nemotron-lightning-30b-a3b.md) (audited 2026-12-21) | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` + `mtp-…-Q4_0.gguf` | ✓ pinned | ✓ | identical to NVIDIA's; the one WARN is its licence link | **clean** |
| [Iris-3B](models/iris-3b.md) | `turbo/model.safetensors` (not GGUF) | ✓ pinned | n/a | n/a: plain `.safetensors` weights, no chat template; not run through `audit-gguf.py` | **pinned only** |
| [TwIL-8B](models/twil-8b.md) | `TwIL-8B-Q4_K_M-verbose.gguf` | ✓ pinned | ✓ | identical to the source repo's (`verbose/chat_template.jinja`); its one info line is the stock Qwen "do not tell the user about function calls" wording ([audit](../bench/audits/2026-11-06/twil-8b.txt)) | **clean** |
| [VibeThinker](models/vibethinker.md) 3B and 1.5B | `VibeThinker-3B.Q8_0.gguf`, `VibeThinker-1.5B.Q8_0.gguf` | ✓ pinned (re-hashed 2026-11-07) | ✓ | identical to the source repos' (`WeiboAI/VibeThinker-3B`'s `tokenizer_config.json`, `-1.5B`'s `chat_template.jinja`). Audited only on 2026-11-07, months after they first ran; no earlier record ([3B](../bench/audits/2026-11-07/vibethinker-3b.txt), [1.5B](../bench/audits/2026-11-07/vibethinker-1.5b.txt)) | **clean** |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) | `Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` + projector | ✓ pinned | ✓ (shard 2 holds only the n-gram table: 1 tensor, no template, so its two WARNs are "no template" and the empty diff) | Unsloth's differs from Qwen's `chat_template.jinja` (revision `849378c`) in one spot: past assistant turns put `<think>`/`</think>` inside the `{% generation %}` (training loss mask) block. Rendered on 180 conversation/option combinations, the two produce identical text ([script](../bench/audits/2026-12-04/render_cmp.py), [result](../bench/audits/2026-12-04/qwen4-35b-a3b-render-compare.txt)). No emitted text missing from the reference; the projector's one info line is its repo link | **clean** |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) drafters (Unsloth, 2026-12-13) | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (MTP head, 32 tensors), `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (DFlash drafter) | ✓ pinned | ✓ | DFlash: identical to the reference. MTP head: the same one-spot difference as Unsloth's main file (`<think>`/`</think>` of past assistant turns inside `{% generation %}`), no emitted text missing from the reference; loaded as a shard, the main file's template is the one used ([MTP](../bench/audits/2026-12-13/qwen4-mtp-q8_0.txt), [DFlash](../bench/audits/2026-12-13/qwen4-dflash-q8_0.txt)) | **clean** |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) CodeMTP head (beanscrack, 2026-12-13) | `codemtp/Qwen4-35B-A3B-MTP-coding-BF16.gguf` (34 tensors: the MTP block + `output`/`token_embd`, BF16) | ✓ pinned | ✓ | identical to the reference; no emitted text missing from it ([output](../bench/audits/2026-12-13/qwen4-codemtp-bf16.txt)). Only this file of the repo was downloaded, not its NVFP4 model | **clean** |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) UD-IQ3_XXS (2026-12-13) | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (shard 2 is UD-IQ4_XS's, hard-linked: same sha256) | ✓ pinned | ✓ | identical to UD-IQ4_XS's (`--ref` its shard 1): template, vocabulary, no emitted text missing ([output](../bench/audits/2026-12-13/qwen4-ud-iq3_xxs.txt)) | **clean** |
| [Qwen4-35B-A3B-OBLITERATED](models/qwen4-35b-a3b-obliterated.md) UD-IQ4_XS (PersonneAdmin, 2026-12-16) | `Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf` (shard 2 hard-linked from stock `qwen4`: same sha256; reuses audited `mmproj-F16.gguf`) | ✓ pinned | ✓ | byte-identical to Qwen4's official `chat_template.jinja` (`fa5c7fb06ab489f8`), vocabulary identical to stock `qwen4`, 0 trailing bytes ([output](../bench/audits/2026-12-16/qwen4-obliterated-ud-iq4_xs.txt)). Forensic diff vs. stock `UD-IQ4_XS`: 0 metadata diffs, 601/911 tensors byte-identical (incl. all 32 `blk.40` MTP tensors), real weight changes confined to claimed `L6–L39` surgery + `< 0.005%` of `output.weight`. Third-party weights + refusals removed: keep shell runs in the sealed sandbox | **clean** |
| [Cactus Mirage](../bench/cactus/README.md) | `mirage.cact` + `libcactus.so` (not GGUF) | ✓ pinned (the package's own pins, re-checked by [`fetch.py`](../bench/cactus/fetch.py)) | n/a | n/a: no chat template. The engine imports no networking functions; the Python sends usage counts by default (turned off). Runs only in the no-network sandbox | **sandboxed** |
