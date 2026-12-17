# 🧠 Should you bake system prompts into model weights? (LoRA & context distillation vs. KV caching)

A recurring question when running local agents like [pi](https://github.com/badlogic/pi-mono) on modest
hardware is: **can you use LoRA or another weight-editing method to imprint your system prompt into a
model's weights so it stops occupying the context window?**

**Short answer:** For a local `llama.cpp` setup on an 8 GB laptop, **almost never just to save context
tokens.** Prefix caching and disk-backed slot caches already make static system prompts nearly free after
turn 1, with 100% fidelity and instant editability. Weight editing (norm-only, IA3, LoRA, representation
surgery) and activation steering earn their keep only when a model **fails to follow** instructions even
*with* the prompt in context — or when you want to change a deep behavioral habit across millions of
stateless calls.

## At a glance

| Approach | Context saved | Editability | Effort on an 8 GB laptop | Fidelity & risk | Best use |
|---|---:|---|---|---|---|
| **In-context + KV / DeltaNet prefix cache** (`llama-server` default) | 0 tokens (reused after turn 1) | Instant (edit text) | Zero | **100% exact** | Default for all big models (`qwen4`, `qwen4oblit`, `gemma`, `flint`) |
| **Disk-saved slot cache** (`--slot-save-path` + `/slots/0?action=save\|restore`) | 0 tokens (skips cold prefill) | Manual (re-save snapshot) | Tiny (`curl` save/restore) | **100% exact** (requires identical model/flags) | Huge (10K–30K) static prefixes across frequent restarts |
| **Control / steering vector** (`--control-vector-scaled`) | 100% of steered trait | Dial strength at runtime | ~1 min CPU, ~190 KB | Narrow safe range; shifts habits, not skills | Lightweight tone/conciseness nudges |
| **Norm-only / IA3 adapter** ([fine-tuning.md](fine-tuning.md)) | 100% of trained habit | Must retrain & re-bake | 13–44 min on 0.5B–2B models | Preserves base model well (~200K params) | Small models (`0.5B–4B`) failing to obey rules in-context |
| **LoRA / Context distillation** ("prompt baking") | 100% of baked prompt | Must regenerate data & retrain | Cloud GPU for 26B–35B MoEs | Drift, "intruder dimensions", context-return bugs | High-volume stateless serving of a frozen prompt; adding new skills |
| **OS page-table adapters** (`PTE-TUNING`, experimental) | 100% of baked format | Must retrain; **ms** hot-swap | Cloud GPU to train; **0 FLOPs** CPU | `0 B` weight diff; BF16 4-KiB alignment only | Research prototype for CPU-mmapped BF16 multi-persona serving |
| **Gated side networks / residual buses** (LST / sidecars, experimental) | Depends on task/gate | Retrain sidecar / socket | No backbone backprop (LST); PyTorch only | Near-`0` collateral KL when gate shuts; narrow tasks so far | Research direction for zero-forgetting, modular skill attach |

---

## 1. Why baking a system prompt rarely pays off here

### Prefix caching already eliminates almost all repeat cost

The main motivation for baking a static prompt into weights is avoiding paying prefill cost and latency on
every turn. Modern inference engines solve that directly by caching the KV (and recurrent) state of shared
prefixes — formalized in systems like vLLM's PagedAttention [[1]](#references) and SGLang's
RadixAttention [[2]](#references), and built into `llama-server` [[3]](#references).

On this laptop with [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) and
[Qwen4-35B-A3B-OBLITERATED](models/qwen4-35b-a3b-obliterated.md):

- **One-time prefill, 100% reuse thereafter:** A 2,000–3,000-token system prompt prefills once (~4–5 s at
  556–699 tok/s) and hits **100% prefix-cache reuse** across subsequent multi-turn agent calls (verified
  across a 5-turn Pi trace in [qwen4-laptop-speed.md](qwen4-laptop-speed.md) and on `qwen4oblit` in
  [`bench/qwen4-oblit/raw/api-contract.txt`](../bench/qwen4-oblit/raw/api-contract.txt)).
- **Negligible context and decode tax in hybrid architectures:** Qwen4 runs 30 Gated DeltaNet
  [[4]](#references) linear-attention layers whose recurrent state is constant-size (**63.09 MiB** total
  regardless of sequence length) plus 10 sparse-attention layers with a 2,048-token indexer budget
  ([qwen4-laptop-speed.md](qwen4-laptop-speed.md)). A 2–3K system prompt uses only 3–5% of the default 64K
  context window and imposes essentially zero per-token decode slowdown once cached.

### Context distillation is much heavier than fine-tuning on prompt text

Internalizing a system prompt into weights is a well-studied technique called **context distillation** (or
*prompt injection / parameterization* and *prompt baking*). Early work by Askell et al. [[5]](#references),
Choi et al. [[6]](#references), and Snell et al. [[7]](#references) — and newer methods including **Prompt
Baking** (Bhargava et al., 2024 [[8]](#references)), **Generative Prompt Internalization** (Shin et al.,
2024 [[9]](#references)), and **On-Policy Context Distillation (OPCD)** (Ye et al., 2026 [[10]](#references))
— all share the same core requirement:

- You cannot simply fine-tune the model on the raw text of your system prompt (that only teaches the model
  to *recite* the prompt).
- Instead, you must run the base model *with* the system prompt as a **teacher** over hundreds or thousands
  of diverse user prompts (or on-policy trajectories in OPCD [[10]](#references)) and minimize the KL
  divergence between the prompted teacher $P_\theta(\cdot \mid u, x)$ and the unprompted student
  $P_{\theta_u}(\cdot \mid x)$ [[8]](#references).

That makes sense if you serve a frozen prompt across millions of stateless API calls. For a personal coding
agent where you routinely tweak instructions, add extensions, or switch repos, the pipeline overhead dwarfs
the few seconds of Turn-1 prefill.

### Hidden failure modes: drift, intruder dimensions, and "context returns"

Even when context distillation works on target benchmarks, baking prompts into weights introduces real
side effects:

1. **Stale prompts and dynamic tool schemas:** In `pi`, a large share of the prefix is dynamic (active tool
   definitions, project rules, directory state). Baking static instructions still leaves dynamic context in
   the prompt, while every edit to the baked part requires regenerating distillation data and retraining.
2. **Context-induced degradation:** Wang et al. (2026) [[11]](#references) showed that if a distilled model
   later sees the original privileged context again (for example, if a client or agent harness re-injects
   part of the system prompt), accuracy can actually *drop* below the unprompted student unless trained with
   explicit no-context anchoring.
3. **LoRA's structural trade-offs:** Standard LoRA [[12]](#references) acts as a strong regularizer
   compared to full fine-tuning — Biderman et al. (2024) [[13]](#references) show *"LoRA learns less and
   forgets less"* — but Shuttleworth et al. (2024) [[14]](#references) found via SVD analysis that low-rank
   updates inject high-ranking **"intruder dimensions"** absent in full fine-tuning, which degrade
   continual / multi-task adaptation when multiple behaviors are stacked.
4. **Distribution shift & speculative-decoding tax:** Modifying weights moves the output distribution away
   from the base model (and away from any stock draft/MTP head). For scale, our
   [Qwen4-35B-A3B-OBLITERATED](models/qwen4-35b-a3b-obliterated.md) representation-surgery check — which
   edited only `L6–L39` output projections and left 601/911 tensors byte-identical — still shifted
   technical-doc perplexity by `+4.0%` (`Mean KLD 0.190`, `88.1%` same top-1 token). Heavier fine-tunes
   can push further and reduce MTP acceptance.

### The 8 GB VRAM hardware wall for large MoEs

Even with 4-bit **QLoRA** (Dettmers et al., 2023 [[15]](#references)), fine-tuning a 26B–35B MoE model
requires far more than 8 GB of VRAM for quantized base weights, activations, optimizer states, and
gradients — and in `llama.cpp`, keeping a clean zero-overhead GGUF means merging the adapter back into
unquantized weights and re-quantizing. On this laptop (RTX 2070 Max-Q, 8 GB VRAM), practical local
fine-tuning tops out around **0.5B–2B** models (as measured in [fine-tuning.md](fine-tuning.md)).

---

## 2. When weight editing *is* worth it

Weight editing pays off when the bottleneck is **behavior or capability**, not context length — i.e., when
putting the instructions in the system prompt still doesn't make the model follow them reliably:

1. **Small models (`0.5B–4B`) that struggle to obey complex prompt rules:**
   In [fine-tuning.md](fine-tuning.md), `LFM3-VL-2B` with thinking off scored `109/150` on one-picture tool
   decisions from prompting alone. Training only **~201K norm parameters** (LayerNorm/RMSNorm gains
   [[16]](#references)) or **IA3** scaling vectors [[17]](#references) — ~75× smaller than LoRA — took it
   to **150/150** in `llama-server` at 0.3 s/decision, and on grid mazes norm-only (`5/8`) and IA3 (`7/8`
   with a harness rule) beat LoRA (`1/8` / `5/8`) while training in ~41–44 minutes inside 4.7 GiB of VRAM.
2. **Deep habits the model fights against in-context:**
   - Shortening stubbornly long chain-of-thought traces:
     [ThinkingCap Gemma 4 26B](models/thinkingcap-gemma4-26b-a4b.md) cut thinking characters by **47%** on
     `pibench` (`17/18`) where plain prompting couldn't cleanly compress reasoning.
   - Removing baked-in refusal behavior: [Qwen4-35B-A3B-OBLITERATED](models/qwen4-35b-a3b-obliterated.md).
   - Preventing "prompt forgetting" over very long single-turn generations where models drift away from
     system instructions [[8]](#references).
3. **Runtime activation steering (0 context tokens, no gradient training):**
   Built from Representation Engineering (Zou et al., 2023 [[18]](#references)), Activation Addition (Turner
   et al., 2023 [[19]](#references)), and Contrastive Activation Addition (Rimsky et al., 2023
   [[20]](#references)), `llama.cpp`'s `llama-cvector-generator` + `--control-vector-scaled FILE:STRENGTH`
   produces a ~190 KB vector in under a minute on CPU with **zero** speed penalty. As we measured in
   [fine-tuning.md — Steering vs training](fine-tuning.md#steering-vs-training-2026-11-01), it can nudge
   simple habits like conciseness (`217 → 151` tokens on `LFM3-1.7B` at `+0.05`), **but** the usable
   strength window is narrow (`+0.1` already degraded outputs on LFM3) and a vector cannot teach a skill the
   model lacks (it did not cure `LFM3-VL`'s doom loops on `pibench`).

---

## 3. What to use instead on this laptop: prompt & slot caches in `llama-server`

`llama-server` already caches prompt prefixes automatically in RAM across turns — and if you have a huge
static system prompt (say, 10K–30K tokens of coding guidelines or reference docs) and restart the server
often, it also lets you snapshot the exact KV + DeltaNet state to disk [[3]](#references) with zero training
and zero drift:

### Option A — Automatic in-RAM prompt cache (already on by default)

`llama-server` enables `--cache-prompt` and `--cache-idle-slots` by default, keeping recent prefixes in host
RAM (`--cache-ram`, default `8192` MiB) so every turn — and even a brand-new `pi` session — skips prefilling
the shared prefix as long as the server stays running [[3]](#references). On a 32 GB laptop running 20 GB
CPU-offloaded MoEs, capping `--cache-ram` prevents the RAM prompt cache from competing with CPU experts:

```bash
EXTRA_ARGS="--cache-ram 1024" scripts/llm qwen4 serve
```

### Option B — Explicit disk save/restore across restarts (`--slot-save-path`)

Start the server with a slot directory, send one warmup request containing your static system prompt, and
snapshot slot `0` to disk [[3]](#references):

```bash
mkdir -p /tmp/llama-slots
EXTRA_ARGS="--slot-save-path /tmp/llama-slots" scripts/llm qwen4 serve

# After sending a request whose prefix is your static system prompt:
curl -sS -X POST "http://127.0.0.1:8080/slots/0?action=save" \
  -H "Content-Type: application/json" \
  -d '{"filename": "sysprompt-v1.bin"}'

# After a future server restart (same model, quant, template, and KV flags):
curl -sS -X POST "http://127.0.0.1:8080/slots/0?action=restore" \
  -H "Content-Type: application/json" \
  -d '{"filename": "sysprompt-v1.bin"}'
```

### Is saving the KV cache to disk actually worth the bother?

- **For normal `pi` usage (~1K–3K system prompt): usually no.** `pi`'s base prompt + 4 tool schemas is only
  ~1K tokens (with `<cwd>` placed cleanly at the very end so the static prefix stays cacheable), or ~2–3K
  with project instructions. On `qwen4` / `qwen4oblit` (`556–699 tok/s` prefill), that takes **~2–5 seconds
  once** on a cold server start — shorter than loading the 20 GB model itself — and Option A already reuses
  it automatically for every turn and new chat until you stop the server. Managing versioned `.bin` snapshots
  manually isn't worth saving 3 seconds.
- **For huge static prefixes (10K–30K tokens) with frequent restarts: yes.** Prefilling 16K–32K tokens
  costs **23–55 s** on `qwen4` — and **72–96 s** on slower-prefill models like `qwen36` (`221 tok/s`) or
  `distill` (`167 tok/s`) — whereas restoring a Qwen4 16K snapshot (~270 MiB on NVMe: 63 MiB fixed DeltaNet
  state + ~13 KiB/tok `q8_0` sparse KV) takes **under a second**.

**Two practical rules for caching:**
- Put everything **static** (system prompt, permanent rules, fixed tool schemas) at the very front of the
  prompt and anything **dynamic** (timestamps, git status, current directory, open files) *after* it — a
  single changed token invalidates the cache from that point forward.
- Saved slot files are tied to the exact model file, chat template, and KV quantization (`-ctk`/`-ctv`);
  changing any of them requires regenerating the snapshot.

### 3.1 Pinning a book or knowledge vault in Qwen4's KV cache at startup

If you want `qwen4` / `qwen4oblit` to act as an instant domain expert over a specific book or Obsidian-style
knowledge vault, Qwen4's hybrid architecture is unusually well-suited to holding a large prefix in KV: its
30 Gated DeltaNet layers occupy a **fixed 63 MiB** regardless of sequence length, and its 10 sparse-attention
layers take only **~13 KiB/token** (`q8_0` KV) with a fixed 2,048-token attention budget — so pinning
30K–80K tokens imposes almost **zero decode slowdown** and produces compact disk snapshots.

#### Capacity & restore-time budget on 8 GB VRAM

Measured slot binary footprint (`q8_0` KV + MTP `rs_replay` enabled, `-ctxcp 0`): **`66.45 MiB` fixed**
(`60.00 MiB` DeltaNet `S` + `5.03 MiB` `R` + `0.34 MiB` `blk.1` PLE conv `P` + `1.42 MiB` `rs_replay`) plus
**`~14.7 KiB/token`** (`10.65 KiB/tok` `mem_attn` K/V + `4.06 KiB/tok` `mem_idx` + draft). Each automatic
recurrent checkpoint saved in the slot appendix (`--ctx-checkpoints`, default `8`, `--checkpoint-min-step 8192`)
adds `~66.5 MiB` on disk and enables instant multi-turn rollback to the vault boundary.

| Prefix size | Fits comfortably in | Qwen4 slot `.bin` (`-ctxcp 0` / w/ ckpt) | Cold prefill (`530–699 tok/s`) | NVMe `action=restore` |
|---:|---|---:|---:|---:|
| ~3K tokens (normal `pi` prompt) | `CTX=65536` (default) | ~110 MiB / ~110 MiB | ~4–5 s | ~0.1 s |
| **24,675 tokens (measured, 2026-12-17)** | **`CTX=65536` (default)** | **`420.88 MiB` / `553.85 MiB`** | **`44.11 s` (`559.4 tok/s`)** | **`235.5 ms` (`187.3×` faster)** |
| ~32K tokens (compact book / vault) | `CTX=65536` (leaves ~32K for chat) | ~525 MiB / ~725 MiB | ~55–60 s | ~0.3–0.4 s |
| ~64K–80K tokens (full technical book) | `CTX=131072` (opt-in; auto `-ub 2048`) | ~1.0–1.2 GiB / ~1.4 GiB | ~110–145 s | ~0.6–0.9 s |

> **Measured receipt (2026-12-17, [`probe_trackC_kv_vault.py`](../bench/qwen4-speed/probe_trackC_kv_vault.py),
> raw log [`trackC-kv-vault-20261217.txt`](../bench/qwen4-speed/raw/trackC-kv-vault-20261217.txt)):** On stock
> `qwen4` (`UD-IQ4_XS`, pinned `f754e88ba`, `CTX=65536`, `MTP=1`, `-ctk q8_0 -ctv q8_0`), prefilling a real
> **24,675-token** (`78.8 KB`) technical doc vault containing 3 synthetic needles (start, middle, end) took
> **`44.11 s`** (`559.4 tok/s`, peak VRAM `5,652 MiB`, RSS `22.0 GiB`). Saving slot 0 took **`335.4 ms`**
> (`553.85 MiB` with `-ctxcp 8 -cms 8192`; `283.0 ms` / `420.88 MiB` with `-ctxcp 0`). After a full cold
> server restart, `/slots/0?action=restore` restored all 24,675 tokens in **`235.5 ms` (`236.4 ms` wall,
> `187.3×` faster than cold prefill)** with **`0 MiB` extra VRAM** (`5,522 → 5,522 MiB`, RSS `20.2 GiB`).
> Every query achieved **`cache_n = 24,675 / 24,675` (`100%` prefix reuse)**, evaluated only the `43–55`
> question tokens (`TTFT = 553–885 ms`, decode `27.9–29.2 tok/s`), rolled back cleanly across independent
> questions without manual restore (`cache_n = 24,675` on Turn 2, `678.5 ms`), and scored **`100%` exact
> needle recall** across start (`742.85 Hz` / `Mirella Vance` / `Sector 9B`), middle (`Titanium-Scandium-47` /
> `318.4 K` / `KESTREL-19`), and end (`ORBITAL-9941-ZETA` / `44812`) plus `97.0%–99.8%` first-token
> continuation confidence.

#### End-to-end workflow (build once, restore in < 1 s at startup)

```bash
# 1. Build one clean static Markdown prefix (clear headings + section IDs; NO dates or dynamic text)
VAULT_MD="$HOME/.cache/qwen4-vault/vault-prefix.md"
SLOT_DIR="$HOME/.cache/qwen4-vault/slots"
mkdir -p "$SLOT_DIR"

# 2. Start Qwen4 with --slot-save-path (cap --cache-ram so it doesn't fight 20 GB CPU experts;
#    add CTX=131072 if your vault prefix exceeds ~35K-40K tokens)
EXTRA_ARGS="--slot-save-path $SLOT_DIR --cache-ram 1024" scripts/llm qwen4 serve

# 3. ONE-TIME warmup (or whenever vault-prefix.md changes):
#    Send the EXACT system prompt (and same tool schemas if using tools) with max_tokens=1.
#    This prefills the book once and places a DeltaNet recurrent checkpoint right at the end of it.
python3 - "$VAULT_MD" <<'PY'
import json, sys, urllib.request
sys_prompt = open(sys.argv[1]).read()
body = {
    "model": "qwen4-35b-a3b",
    "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Ready."},
    ],
    "max_tokens": 1,
    "chat_template_kwargs": {"reasoning_effort": "low"},
}
req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as r:
    res = json.loads(r.read())
print("warmed prompt_tokens:", res.get("usage", {}).get("prompt_tokens"))
PY

# 4. Snapshot slot 0 to disk:
curl -sS -X POST "http://127.0.0.1:8080/slots/0?action=save" \
  -H "Content-Type: application/json" \
  -d '{"filename": "my-vault-qwen4.bin"}'

# 5. On EVERY FUTURE STARTUP (exact same model, CTX, KVQUANT, and template):
EXTRA_ARGS="--slot-save-path $SLOT_DIR --cache-ram 1024" scripts/llm qwen4 serve
curl -sS -X POST "http://127.0.0.1:8080/slots/0?action=restore" \
  -H "Content-Type: application/json" \
  -d '{"filename": "my-vault-qwen4.bin"}'
```

To verify it is working on Turn 1, check the `timings.cache_n` field in `/v1/chat/completions` (or `/tmp/llm-qwen4.log`): `cache_n` should match your vault's full token count, with only your new user question counted in `prompt_n`.

#### Four traps that silently break KV-pinned vaults on Qwen4

1. **Your client MUST still send the exact vault text in the system prompt on every request.**
   `action=restore` pre-loads the KV + DeltaNet tensors into slot `0`, **not** an invisible hidden prompt. On
   every request, `llama-server` compares the incoming token IDs against slot `0`'s cached tokens; when the
   first $N$ tokens match identically, it skips 100% of neural prefill on them (sending ~150 KB of text over
   `127.0.0.1` takes < 1 ms). If your client omits the vault text, token `0` mismatches and `llama-server`
   **wipes the restored slot**.
2. **Zero dynamic tokens before the vault.**
   Any changing text (date/time, git status, directory path, reordered tool schemas) placed *before* the vault
   invalidates the cache immediately. `pi` places `<cwd>` at the very end of its system prompt, so either
   prepend the static vault before `<cwd>` or always launch from the same working directory with the same tool
   set.
3. **Never rely on `--context-shift` on Qwen4.**
   Because 30 of Qwen4's 40 layers are Gated DeltaNet (non-reversible recurrent state), you cannot shift
   middle tokens out when context fills up. When a long conversation approaches `CTX`, start a **fresh chat
   session** with the same system prompt: `llama-server` rewinds to its recurrent checkpoint (`--ctx-checkpoints`,
   default `32`; `--checkpoint-min-step`, default `8192`) at the end of the vault prefix — or you can re-run
   `action=restore` in < 1 s.
4. **Snapshots are coupled to the exact server config.**
   Changing the GGUF file, `llama.cpp` build, chat template, `-c` context size, or `-ctk`/`-ctv` KV quant
   invalidates existing `.bin` slot snapshots; delete and regenerate them after any config change.

#### Recommended architecture for big or evolving vaults (> 30K–40K tokens): "Map in KV + Search for Pages"

Even though `CTX=131072` can fit an entire ~80K-token raw book, dumping raw unindexed prose into the prefix
has two real drawbacks: (1) Qwen4's 10 sparse attention layers cap active attention at **2,048 tokens/layer**
while DeltaNet compresses the rest into a fixed-size state, compounding standard **Lost-in-the-Middle** recall
decay on long unstructured text (Liu et al., TACL 2024 [[38]](#references)); and (2) editing a single note in
your vault invalidates the entire 1 GiB snapshot.

For the highest accuracy and lowest maintenance on an 8 GB laptop, combine **two tiers**:

1. **Tier 1 — Pinned in KV forever (~8K–20K tokens):** A dense, structured **"Expert Handbook + Vault Map"**
   distilled from your book/vault (core mental models, terminology, rules, key formulas, and a table of
   contents with exact file paths / section headers). Restores in ~0.3–0.5 s, leaves 45K+ tokens free at the
   fast `64K` (`-ub 4096`) default, and gives Qwen4 immediate global mastery of the subject on every turn.
2. **Tier 2 — On-demand verbatim retrieval:** Keep the full raw book/vault Markdown files on disk and search
   them with `rg` or hybrid BM25 + `EmbeddingGemma 2` ([`examples/search.py`](../examples/search.py)). Because
   the map is always hot in KV, Qwen4 already knows *which* chapter or note holds an exact formula, quote, or
   edge case and pulls only the verbatim lines it needs — zero stale snapshots, zero capacity ceiling, and
   sharper recall than stuffing 100K raw tokens into KV.

---

## 4. Emerging & experimental directions (and why they don't change the verdict yet)

Two recent open-source prototypes — plus the peer-reviewed literature behind them — attack real weaknesses
of classic LoRA (extra compute, base-weight mutation, global distribution drift, and backpropagation memory).
Both are worth understanding on an 8 GB VRAM laptop, and both come with sharp practical limits today.

### 4.1 Virtual-memory page-table adapters (`PTE-TUNING`)

Instead of adding low-rank matrices $A B$ or editing weight bytes, **subnetwork / permutation methods** ask
whether a frozen pretrained model already contains the numbers you need if you simply rearrange them — a
distant cousin of Edge-Popup / supermasks inside fixed weights (Ramanujan et al., CVPR 2020 [[21]](#references)).

Alexey Fateev's experimental [`02-pte-tuning`](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning)
in [`alesha-pro/weird-silicon`](https://github.com/alesha-pro/weird-silicon) [[25]](#references) pushes that
idea down to the **Linux x86-64 MMU**:

- **How it works:** In `Qwen3-8B` BF16, each MLP `gate_proj` row is `4,096 × 2 B = 8,192 B` — exactly **two
  Linux 4-KiB virtual memory pages**. Keeping the weight file read-only (`0444`, identical SHA-256), training
  partitions pages into disjoint groups of 32 (stratified by L2 norm) and optimizes discrete page-routing
  logits via Gumbel-Softmax Straight-Through Estimation (STE) with a general-text KL anchor and a
  differentiable edit-count penalty. Pruning to the top ~2,300–2,900 swap pairs across 8 upper-mid layers
  yields an **`18.0–22.8 KiB`** binary `.pte` adapter (**90×–114× smaller** than rank-8 LoRA's `2,048 KiB`).
- **How inference runs:** On Linux CPU, `mmap(..., PROT_READ, MAP_FIXED | MAP_SHARED, fd, src_offset)`
  rewires page-table entries over a single shared physical backing file. That gives:
  - **0 weight bytes modified** (base restore is bit-exact, `max_abs_diff = 0.0`);
  - **0 extra FLOPs** (runs the unmodified AVX2+FMA GEMV within `-0.22%` to `+0.40%` of base latency);
  - **0 duplicated weight RAM across processes** (`Shared_Clean 98.5 MB`, `Private_Dirty 24 KB`);
  - **Millisecond hot-switching** (`1.90 ms` single-layer, `38.24 ms` across 8 layers).
- **What it achieved:** On two output-formatting tasks on `Qwen3-8B` BF16 (strict SQL-in-JSON and structured
  step-by-step math — essentially baking a formatting system prompt without keeping it in context),
  PTE-tuning recovered **99.3%–99.7%** of rank-8 LoRA's NLL reduction (`100%` valid JSON, `83.3%` vs. `91.7%`
  SQL exact, `95.8%` vs. `100%` Math exact, with `+0.60%–0.72%` general PPL delta).

**Why it doesn't solve local prompt imprinting on this laptop yet:**

1. **4-KiB CPU pages vs. 2 MiB GPU VMM vs. packed GGUF quants:** The repo's own `cuda_vmm_probe.cu` confirms
   NVIDIA's `cuMemGetAllocationGranularity` is **2.0 MiB** (`512×` coarser than Linux's 4-KiB CPU pages = 256
   BF16 rows per granule), so fine-grained PTE swapping only works on **CPU-mmapped RAM**. Ironically, on an
   8 GB laptop all 40 layers of Qwen4's MoE experts *do* live mmapped in host RAM — **but** they are stored
   in quantized GGUF blocks (`IQ4_XS` = `136 B` / 256 weights, `Q4_K` = `144 B` / 256 weights) whose row
   strides do not align cleanly to 4-KiB page boundaries (`pte_module.py` requires `row_bytes == 8192` or
   `4096 % row_bytes == 0`).
2. **Same training bottleneck:** Training still optimizes Gumbel-STE logits by backpropagating through the
   frozen BF16 model on a 24 GB+ GPU (their run used an RTX 3090 + 48-core EPYC) over supervised/distilled
   prompt-target pairs. It shrinks the *deployment artifact*, not the training wall.
3. **Expressivity & OS limits:** Pure page permutation cannot synthesize weight magnitudes outside the base
   distribution (trailing LoRA slightly on exact match), increases `/proc/self/maps` VMA count
   (`vm.max_map_count`), and has only been verified on narrow formatting tasks.

### 4.2 Gated frozen-backbone sidecars & residual buses (Side-Tuning, LST, and "Neural PCIe")

A second direction avoids modifying base weights altogether by running a **small parallel side network**
alongside a 100% frozen LLM. This builds on three established peer-reviewed ideas:

- **Side-Tuning** (Zhang et al., ECCV 2020 [[22]](#references)): freeze the pretrained backbone completely
  and additively fuse a smaller trained side network's features, eliminating catastrophic forgetting of the
  base weights.
- **Ladder Side-Tuning (LST)** (Sung et al., NeurIPS 2022 [[23]](#references)): tap intermediate activations
  from the frozen backbone into a lightweight side network *without ever backpropagating through the
  backbone*. On an 8 GB laptop, this is the single biggest theoretical win over LoRA/QLoRA: skipping
  backbone backprop cuts training memory by up to ~69% vs. full fine-tuning (~2.7× vs. standard PETL).
- **Zero-initialized gating** (as in ControlNet's zero-convolutions, Zhang et al., ICCV 2023 [[24]](#references)):
  initialize the side network's output projection to `0` so step 0 is bit-identical to the frozen base model
  and perturbations only turn on where needed.

A recent unreviewed open-source workbench, James Jackson's
[`cortex-artificial-cognition`](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) (`v43–v52`,
"Universal Neural PCIe" / `CortexGraftO2Organ` / `CortexOrganBus` [[26]](#references)), combines these ideas
in a concrete PyTorch implementation with three notable engineering details (verified directly in
`cortex_graft_o2.py`, `organ_bus.py`, `live_bus.py`, `fp32_sidebranch.py`, and `v47_cross_arch_organ_transfer.json`):

1. **Confidence-gated, prefill-only residual injection (`~0` collateral KL):** A zero-initialized residual
   delta $\Delta h = g_{\text{conf}} \cdot h_{\text{scale}} \cdot W_{\text{out}} f(\cdot)$ is injected at
   the last prefill token right before final `RMSNorm + lm_head`, with $\Delta h = 0$ on subsequent
   autoregressive decode steps (`live_bus.py`). Because $g_{\text{conf}}$ is explicitly trained via a chat
   retention loss to close on unrelated prompts (`chat_gate ≈ 0.005` vs. `dev_gate ≈ 0.969` in `v47`),
   collateral KL on 32 general-chat prompts stays at **`0.0` to `5e-6` bits** (vs. `1.634` bits for an
   ungated matched-parameter MLP adapter) — directly addressing LoRA's global distribution drift and
   "intruder dimension" problem [[14]](#references).
2. **`RMSNorm`-invariant multi-module composition (`organ_bus.py`):** When stacking multiple residual
   interventions, an upstream edit can shift `||h_last||` (e.g., `2.36×`), distorting downstream logit
   margins after final `RMSNorm`. Scaling each injected delta by `||h_last|| / ref_rms` keeps margins
   calibrated when composing multiple sidecars.
3. **Unmerged FP32 side-branches avoid the quantization rounding floor (`fp32_sidebranch.py`):** Even for
   standard low-rank edits (`y = W_base(x) + B_fp32(A_fp32(x))`), merging a tiny surgical update back into
   `BF16`, `FP8`, or 4-bit quantized weights loses precision to rounding noise and leaks into orthogonal
   subspaces. Keeping the adapter as an unmerged FP32 side-branch (projected orthogonal to calibration
   subspaces) preserves exact reloadability (`0.0` diff) — the same reason `llama.cpp` supports unmerged
   high-precision runtime `--lora` adapters alongside quantized GGUFs.

**Important reality checks (separating the architecture from broad claims):**

1. **The trainable per-model "socket" is 6×–11× larger than the frozen 43K core:** In `cortex_graft_o2.py`
   and `v47_cross_arch_organ_transfer.json`, freezing and transplanting the `43,031`-parameter (`~172 KB`)
   core from `Qwen2.5-7B` onto `SmolLM2-1.7B` and `OLMo-2-1B` still trains **`274,528` model-specific socket
   parameters** (`proj_sem`, `proj_op`, `proj_stop`, `inject_out`: $134\,d_{\text{llm}} + 96$, saved as a
   `2.23 MiB` checkpoint — **86.5% newly trained socket**, 13.5% frozen core; `480,352` socket params =
   91.8% on `Qwen2.5-7B`) for 700 steps using detached `(h_0, h_mid, h_last)` activations. It is a reusable
   algebraic core with a newly trained per-model adapter interface, not a zero-training plug-in.
2. **Task-specific algebraic state machines, not general reasoning or prompt compliance:** The `43K` core
   hardcodes an 8-element dihedral group $D_4 \subset O(2)$ matrix register (`d4_basis` in `cortex_graft_o2.py`;
   sibling modules implement cyclic $\mathbb{Z}_8$ or 1D affine $\text{Aff}(1,\mathbb{R})$) tracking entity
   hops across punctuation-split clauses. The 100% zero-shot `L=4,6,8` results are on synthetic multi-hop
   group/variable-tracking chains (where base models sit at ~50% chance). On open benchmarks, the repo's
   own receipts honestly log `HOLD`s on direct GSM8K (`v38`/`v40`), outcome-only socket training stalling at
   `41.7%–51.0%` without step-grounded supervision (`v49B`), and mixing two domains (`D_4 + Z_8`) inside one
   prompt dropping `Z_8` to `12.5%` (`v51C`).
3. **No native `llama.cpp` hook bus yet:** `llama-server` cannot tap intermediate activations and inject
   gated residual deltas mid-pass during interactive generation. The repo's own `qwen4_organ_bridge.py`
   works around this by running `llama-server --embeddings --pooling last`, dequantizing `token_embd.weight`
   and `output.weight` externally in Python/PyTorch, synthesizing heuristic pseudo-mid-layer features from
   static token embeddings, and scoring a closed set of class tokens — not interactive multi-turn `pi` chat.

### 4.3 Closed-form orthogonal & subspace rotations ("Platonic Self-Refinement")

A third gradient-free direction generalizes 1D activation steering ($h \mapsto h + v$ [[18]](#references)[[19]](#references)[[20]](#references))
into a **closed-form rigid rotation** of the residual stream. In
[`ludocomito/platonic-self-refinement`](https://github.com/ludocomito/platonic-self-refinement) (Comito,
2026 [[57]](#references)), paired last-prompt-token states are collected at one mid-late layer ($L_{18}$ on
28-layer 7B models) from cold 0-shot prompts ($Z_0$) vs. 3-shot ICL prompts ($Z_{\text{ICL}}$), an orthogonal
Procrustes map $R = UV^\top$ (or a rank-$k$ rotation $Q_k \in SO(k)$ inside the top-$k$ joint PCA subspace,
`SubspaceRotation`) is fit with a single SVD and zero gradient steps, and patched **only on the final prefill
token** (`only_first_pass=True`):

$$\hat{h} = \mu_{\text{ICL}} + s\,(h - \mu_0)\,R^\top$$

Auditing the repository's own implementation (`platonic_refinement/rotation.py`, `hook.py`) and raw JSON logs
(`runs/*.json`) gives a clear verdict:

- **Genuine geometric upgrade over 1D steering on base models:** Under 4-fold relation- and subject-disjoint
  CV on CounterFact (2,000 test prompts), full orthogonal rotation roughly doubles what 1D mean-shift recovers
  on base models (`Qwen2.5-7B`: `16.2%` 0-shot → `25.2%` mean shift → **`36.8%`** Procrustes vs. `47.4%`
  3-shot ceiling; `OLMo-2-7B`: `19.9% → 27.5% → 39.3%`; `Falcon3-7B-Base`: `15.5% → 21.2% → 28.3%`). Circuit
  ablation (`runs/report_mcircuit.json`) shows freezing downstream MLPs (`L19–L27`) destroys **`94.3%`** of
  the gain while freezing attention costs only `5.0%` — the rotation aligns the residual with downstream MLP
  factual readout.
- **Why it is not directly useful on our local `llama.cpp` + instruct setup today:**
  1. **Format/hedging cleanup, not new knowledge:** In `runs/report_mexamples.json` (`Qwen2.5-7B` base),
     **`479 / 505` (`94.9%`)** of rescued misses were filler/hedge flips (e.g., `"the western suburbs of
     Mumbai"` → `"Mumbai"`, `"which country?"` → `"Vietnam"`), vs. only `26 / 505` (`5.1%`) wrong-entity
     flips. It cannot inject unseen facts or documents.
  2. **Instruct + chat templates already do most of the work:** On `Qwen2.5-7B-Instruct` with its chat
     template (`runs/publication_log_metrics.json`), 0-shot starts at `39.5%`, 1D shift gets `43.1%`, and
     full Procrustes adds only **`+0.4 pts`** (`43.5%`, `7.3%` collateral; rank-64 subspace peaks at `45.2%`,
     `4.9%` collateral).
  3. **Prompt-distribution-specific (negative zero-shot transfer on Instruct QA):** Applying the
     CounterFact-fitted rotation zero-shot to PopQA and TriviaQA (`runs/report_mcross.json`,
     `report_molmo_popqa.json`) hurts `Qwen2.5-7B-Instruct` on both (`17.3% → 17.1%` PopQA, `53.9% → 52.1%`
     TriviaQA) and hurts `Qwen2.5-7B` base on TriviaQA (`47.1% → 46.3%`) and `OLMo-2-7B` base on PopQA
     (`25.7% → 23.0%`).
  4. **No `llama.cpp` runtime hook:** Like [§4.2](#42-gated-frozen-backbone-sidecars--residual-buses-side-tuning-lst-and-neural-pcie),
     `llama.cpp` only has additive 1D `build_cvec` (`h + v` on every token), not a prefill-only orthogonal
     subspace hook — and `--cache-prompt` already caches a fixed 3-shot prefix with `0%` collateral damage.
- **Idea worth tracking:** The rank-$k$ `SubspaceRotation` ($k \approx 32\text{–}64$, leaving $d - k$
  dimensions untouched, ~1 MiB of floats) is a clean, zero-gradient successor to 1D control vectors if
  `llama.cpp` ever gains prefill-token residual hooks for narrow stateless tasks or small (`0.5B–4B`) models.

### 4.4 What would actually change the verdict on an 8 GB laptop?

For imprinting system prompts or agent habits into local models to beat prefix caching here, three pieces
would have to converge in `llama.cpp`:

1. **Detached-backbone sidecar training (LST-style [[23]](#references)):** Training a tiny side network from
   cached forward-pass activations of a frozen 35B MoE — no backpropagation through 40 layers — so adaptation
   fits inside 8 GB VRAM locally without renting a cloud GPU.
2. **Native gated / high-precision runtime hooks in `llama-server`:** Applying an unmerged FP32 side-branch
   or confidence-gated residual delta on the fly with zero base-GGUF mutation and near-zero collateral KL on
   general chat (and without breaking MTP speculative acceptance on unrelated tokens).
3. **Zero-copy, quant-compatible hot-switching:** Bringing `PTE-TUNING`-like instant switching or
   lightweight runtime LoRA/sidecar toggling to quantized GGUFs so distinct agent personas can swap in
   milliseconds without regenerating or re-loading a 20 GB model.

Until those land in production inference engines — and even after they do, for any prompt you still edit
frequently — **prefix caching + disk-backed slot caches remain strictly better** for static system prompts.

---

## 5. Beyond system prompts: lighter-than-LoRA ways to put knowledge *in* or carve it *out*

If the goal is no longer saving system-prompt tokens, but actually **adding new knowledge/habits** or
**carving unwanted knowledge/behaviors out** without running a full LoRA or fine-tuning job, the first rule
is an asymmetry: **carving a behavior *out* is dramatically lighter than putting new knowledge *in*.** And
on the "put in" side, **discrete facts**, **habits/formatting**, and **new skills** need completely
different tools.

### 5.1 Carving behaviors or knowledge *out*

| Technique | Footprint & compute | Gradient training? | Best for | Honest limitation |
|---|---|---|---|---|
| **Control / steering vectors** (`llama-cvector-generator` [[3]](#references)) | ~190 KB `.gguf`, ~1 min CPU, reversible at runtime | **No** (contrastive forward passes [[18]](#references)[[19]](#references)[[20]](#references)) | Dialing down a habit (verbosity, sycophancy, refusal) natively in `llama.cpp` | Narrow safe strength range; nudges style/habits, not deep factual memory |
| **Directional ablation ("abliteration")** (Arditi et al., 2024 [[27]](#references)) | Rank-1 weight projection $W' = W - rr^\top W$ on output/down projections | **No** (~100 contrastive forward passes) | Permanently removing a linear behavioral mode (e.g., refusals in [Qwen4-35B-A3B-OBLITERATED](models/qwen4-35b-a3b-obliterated.md)) | Needs unquantized weights to edit cleanly; poor at erasing distributed factual knowledge |
| **Task-vector negation** (Ilharco et al., 2023 [[28]](#references)) | Weight subtraction $\theta_{\text{base}} - \lambda(\theta_{\text{bad}} - \theta_{\text{base}})$ | Only if you train the "bad" delta first | Removing a narrow undesired style or learned domain | Over-scaling $\lambda$ degrades neighboring capabilities |
| **RMU** (*Representation Misdirection for Unlearning*, Li et al., 2024 [[29]](#references)) | Edits ~3 middle layers (~100–300 steps) | Tiny (few layers only) | Suppressing a specific topic/corpus while anchoring a retain set | Suppresses *expression* more than true weight erasure (see below) |

**The unlearning caveat:** True, irreversible knowledge erasure in LLMs remains an open problem. Rigorous
unlearning audits — including Lynch et al. (2024 [[30]](#references)) and Łucki et al. (2024 [[31]](#references))
— show that lightweight unlearning methods (including RMU) behave closer to *obfuscation* than deletion:
alternative phrasings, translation, latent-activation probes, or just a few steps of unrelated fine-tuning
routinely recover "unlearned" knowledge. Treat these tools as **behavioral filters**, not cryptographic
redaction.

### 5.2 Putting new knowledge or habits *in* (lighter than LoRA)

| Technique | Weight / VRAM cost vs. LoRA | Gradient training? | Best for | Honest limitation |
|---|---|---|---|---|
| **Closed-form fact editing: ROME / MEMIT / AlphaEdit** (Meng et al., 2022/2023 [[32]](#references)[[33]](#references); Fang et al., 2025 [[34]](#references)) | Seconds per batch; analytic rank-1 / low-rank update to a handful of MLP `down_proj` layers | **No** (closed-form least squares; **AlphaEdit** adds nullspace projection) | Injecting or updating **discrete `(subject, relation, object)` facts** (1 to a few thousand triples) | Weak on **multi-hop ripple effects** [[35]](#references); needs unquantized weights (or unmerged FP32 `--lora`) |
| **Norm-only / IA3 / VeRA** (Zhao et al., 2024 [[16]](#references); Liu et al., 2022 [[17]](#references); Kopiczko et al., 2024 [[36]](#references)) | **10×–100× fewer params** (~200K params for Norm-only / IA3); Norm-only & IA3 fold in at **0 inference cost** | Yes, very light (fits in 4.7 GiB VRAM on 0.5B–2B models here: [fine-tuning.md](fine-tuning.md)) | **Habits, formatting, tool routing, surfacing latent skills** on small models (`0.5B–4B`) | **Too few degrees of freedom** to memorize large collections of new dense facts |
| **Soft prompts / Prompt tuning** (Lester et al., 2021 [[37]](#references)) | Tens of KB of learned virtual token embeddings (LLM analogue of our 8 KB textual-inversion words in [image-generation.md](image-generation.md)) | Yes (still requires backbone backprop) | Steering a frozen model into a fixed task format with 0 weight edits | Typically trails IA3/LoRA below ~10B params and still occupies virtual prefix tokens |
| **Ladder Side-Tuning (LST)** (Sung et al., 2022 [[23]](#references)) | Similar param count to small adapters, **~2.7× less training VRAM** than LoRA | Yes, **no backprop through the frozen backbone** | Potentially adapting big frozen models inside 8 GB VRAM | Needs side-network runtime support (not in `llama.cpp` yet; see [§4.2](#42-gated-frozen-backbone-sidecars--residual-buses-side-tuning-lst-and-neural-pcie)) |

Three technical details matter before reaching for any of these:

1. **Why closed-form fact editing (ROME / MEMIT / AlphaEdit) is exciting — and where it breaks:**
   ROME [[32]](#references) showed via causal tracing that single-hop factual associations concentrate in
   mid-layer MLP `down_proj` matrices acting as key-value associative memories ($W K \approx V$), allowing
   a closed-form rank-1 edit with zero gradient steps. MEMIT [[33]](#references) scaled that across multiple
   layers to thousands of edits, and **AlphaEdit** [[34]](#references) fixed the sequential-collapse problem
   by projecting each update onto the nullspace of preserved knowledge. **However**, Cohen et al. (TACL 2024,
   *RippleEdits* [[35]](#references)) demonstrated that direct weight edits frequently fail on **multi-hop
   implications**: editing *"A's CEO is B"* makes the model answer *"B"* directly, yet still fail *"Who is
   the spouse of A's CEO?"* — because the edit patches one key-value lookup rather than rebuilding the web
   of associations.
2. **Why ultra-light PEFT (Norm-only, IA3, VeRA) works for *control*, not *encyclopedias*:**
   Scaling vectors (IA3 [[17]](#references), RMSNorm gains [[16]](#references)) and shared frozen random
   projections with learned scalars (VeRA [[36]](#references)) have astonishingly high leverage per parameter
   for **re-weighting circuits the model already has** — which is why 201K norm parameters took `LFM3-VL-2B`
   from `109/150` to `150/150` in [fine-tuning.md](fine-tuning.md). They do *not* have enough capacity to
   store megabytes of new domain documentation.
3. **Why retrieval still crushes weight editing for new facts on a local laptop:**
   Putting new knowledge into a local **BM25 + embedding index** (like [`examples/search.py`](../examples/search.py)
   with `EmbeddingGemma 2`) and feeding retrieved chunks into the prompt gives **100% exact recall**,
   instant add/update/delete, source citations, full multi-hop reasoning over the retrieved text, and zero
   risk of weight corruption or ripple-effect hallucinations.

### 5.3 Practical cheat sheet: what to reach for on this laptop

| What you want to do | Best first tool here | Lighter-than-LoRA weight option (when prompting/RAG isn't enough) | When you actually need LoRA / full FT |
|---|---|---|---|
| **Add or update facts, docs, or code knowledge** | **Retrieval (`examples/search.py` / BM25) + prefix cache** | **AlphaEdit / MEMIT** (only if you strictly need zero-context recall of discrete triples and have BF16 weights) | Large new domain corpus or proprietary language/API the base model has never seen |
| **Carve out a refusal, tone, or behavioral mode** | **Prompting** or **Control vector** (`llama-cvector-generator`, reversible) | **Directional ablation** (permanent mode removal) or **RMU** (narrow topic suppression) | Deeply entangled multi-layer habits that survive single-direction ablation |
| **Imprint a formatting rule or tool habit** | **System prompt + `--cache-prompt` / `--slot-save-path`** | **Norm-only / IA3** (50×–100× lighter than LoRA; runs locally on 0.5B–4B models) | Complex multi-step agent skills the model cannot execute even with examples in context |
| **Teach a genuinely new complex skill** | Few-shot examples / tool offloading (e.g., Python sandbox) | **LST / gated sidecar** (experimental; avoids backbone backprop) | **LoRA / QLoRA** (cloud GPU for 26B–35B MoEs) or continual pretraining |

---

## 6. Scaling VRAM & Qwen4-specific "surgeries" for turning a model into a book/vault expert

Suppose you move from an 8 GB laptop to a system with **16 GB, 24 GB, or 32+ GB of VRAM** — or want to
"do surgery" directly on Qwen4 so it becomes a deep expert over a book or multi-book vault without losing
encode/decode speed. Here is how Qwen4's exact architecture behaves with more VRAM, and what each possible
surgery actually buys you.

### 6.1 What more VRAM buys on Qwen4 (and what it does *not* fix)

Qwen4-35B-A3B (`UD-IQ4_XS`) breaks down into five distinct memory pools:

- **Dense layers + `blk.40` MTP head:** `~2.5 GiB` (always on GPU)
- **Compute buffer (`-ub 4096`):** `~1.5–2.0 GiB`
- **All 40 MoE expert layers (`40 × 0.41 GiB`):** `~16.4 GiB` *(lives in DDR4 RAM on 8 GB VRAM)*
- **KV + sparse-indexer cache (`q8_0`):** `~13.3 KiB/token` → **`~0.85 GiB` at 64K, `~1.7 GiB` at 128K,
  `~3.4 GiB` at 256K, `~6.8 GiB` at 512K** (+ `63 MiB` fixed Gated DeltaNet state)
- **Shard 2 n-gram table (`per_layer_token_embd`):** `11.5 GiB` *(stays on NVMe/RAM via `--lazy-mode auto`)*

Because 30 of Qwen4's 40 layers are **$O(1)$ Gated DeltaNet** [[4]](#references) and its 10 full-attention
layers run **sparse attention** (selecting only the top `2,048` tokens via a compact indexer, akin to native
sparse attention [[42]](#references)), decode speed stays remarkably flat as context grows — on our 8 GB
laptop we measured **33.7 tok/s at 16K, 35.4 tok/s at 32K, and 35.3 tok/s at 48K**
([qwen4-35b-a3b.md](models/qwen4-35b-a3b.md)). Only the small $O(L)$ indexer scan, cold prefill time, and
slot `.bin` snapshot size grow with context length.

| GPU VRAM | What fits on GPU (`qwen4` `UD-IQ4_XS`) | Practical effect |
|---|---|---|
| **8 GB** *(this laptop)* | Dense + MTP + 64K–128K KV; all 40 expert layers in DDR4 RAM | ~33–35 tok/s decode; comfortably pins **35K–80K** tokens |
| **16 GB** | Dense + MTP + either **~15–20 expert layers on GPU** *or* **256K–512K KV** | ~1.5×–2× faster decode (fewer RAM reads), or several full books pinned in KV |
| **24 GB** *(e.g., RTX 3090 / 4090)* | **All 40 expert layers (`16.4 GiB`)** + dense + MTP + **64K–128K KV** — 100% on GPU | Exits DDR4 bandwidth wall (~37 GB/s → ~900+ GB/s VRAM): **4×–7× faster decode & prefill** |
| **32 GB+** *(e.g., RTX 5090 / unified RAM)* | **100% of model + 256K–512K+ KV on GPU** | Full GPU speed **plus** half a million tokens of pinned KV cache |

**The critical catch:** More VRAM fixes **capacity and speed**, *not* **attention dilution**. Even on a
48 GB GPU decoding 500K pinned tokens at 150+ tok/s, each of Qwen4's 10 sparse-attention layers still
attends to at most **2,048 tokens** at a time, and its 30 DeltaNet layers still compress history into the
same fixed 63 MiB state. If the internal indexer misses a subtle passage buried across four raw books, extra
VRAM alone does not rescue recall.

### 6.2 Four "surgeries" on Qwen4 — from a zero-training flag to full weight training

LoRA is **not** the only option — and plain LoRA over raw book chapters doesn't even work well on its own.
Four concrete paths exist on Qwen4:

#### 1. Zero-training runtime surgery — widen Qwen4's sparse-attention funnel (`--override-kv`)

In our `llama.cpp` build (`src/models/qwen4exp.cpp`) and Qwen4 GGUF header, Qwen4's sparse-attention cap is
a runtime-overridable metadata key: `qwen4exp.attention.indexer.top_k = 2048` (`4` indexer heads × `128`
dim, block compress ratio `qwen4exp.attention.compress_ratios = 4` on the 10 attention layers). Any multiple
of `4` can be passed at launch with **zero training and zero weight edits**:

```bash
# Double or quadruple the per-layer sparse attention budget (requires extra compute-buffer VRAM):
EXTRA_ARGS="--override-kv qwen4exp.attention.indexer.top_k=int:4096" scripts/llm qwen4
EXTRA_ARGS="--override-kv qwen4exp.attention.indexer.top_k=int:8192" scripts/llm qwen4
```

- **What it helps:** Widens how many past tokens each of the 10 sparse-attention layers can pull in at once,
  directly reducing indexer misses when multiple passages compete for attention in a large pinned vault.
- **Measured on this laptop ([qwen4-laptop-speed.md](qwen4-laptop-speed.md#track-a-gguf-sweep), 64K `-ub 4096` + MTP1):**
  - `top_k = 4096` adds **only `+127 MiB` VRAM** (`5,270 → 5,397 MiB` server peak — fits comfortably on 8 GB!)
    at `−2.2% to −4.2%` speed and `Mean KLD = 0.0406` (`+0.79%` PPL on standard 4K docs — confirming it is a
    vault-recall tool, not a short-context quality boost).
  - `top_k = 1024` boosts 16K–32K prefill **`+5.6%–7.2%`** (`+1.5%` decode, same VRAM) with `Mean KLD = 0.0451`
    (`+0.96%` PPL on 4K docs).
- **Limits:** Qwen4 was trained at `top_k = 2048`, so pushing too high (e.g., `32768+`) can flatten softmax
  attention sharpness and grow compute-buffer VRAM — always benchmark `4096` / `8192` on held-out QA/needle
  probes rather than assuming bigger is monotonically better. It also leaves the 30 DeltaNet layers' fixed
  63 MiB recurrent state unchanged and does not store knowledge permanently in weights.

#### 2. Why Qwen4's Shard-2 n-gram table (`--ple`) is *not* a shortcut for injecting books

Qwen4 carries an unusual **20.5B-parameter n-gram lookup table** at layer 2 (`qwen4exp.ple.layers = [1]`,
`ngram_size = 3`, `heads_per_ngram = 8` → `16` prime-sized hash tables × ~10M rows × 128 dims, stored in the
11.5 GiB Shard-2 file and swappable at runtime via `--ple custom.gguf`). It is tempting to treat Shard 2 as
a disk-backed knowledge base you can inject a book into without touching VRAM.

- **Why that doesn't work cleanly:** Shard 2 is a **hashed token n-gram embedding table** injected at layer 2
  — not a semantic fact database. Updating specific rows meaningfully still requires backpropagating gradients
  from layer 40 all the way down to layer 2 through unquantized weights (just as heavy as LoRA), and n-gram
  table entries encode local lexical/entity priors rather than multi-hop conceptual reasoning. (For how a
  *trained* sparse row-delta overlay on Shard 2 can still add domain jargon/APIs at zero inference VRAM cost,
  see [§7.3 #4](#4-sparse-domain-overlay-on-qwen4s-205b-engrample-table-shard-2--ple_keyple_value-lora).)

#### 3. Weight-editing surgeries (when you truly require offline, zero-context recall)

If the model must answer from memory with an empty prompt and no search tool:

- **Closed-form fact editing (AlphaEdit / MEMIT [[33]](#references)[[34]](#references)) on Qwen4's MoE:**
  For discrete `(entity, relation, value)` facts (tens to a few thousand exact triples), nullspace-constrained
  closed-form editing skips the gradient training loop altogether. Because Qwen4 is a 256-expert MoE rather
  than a dense MLP, edits have to target the always-active **shared expert** (`ffn_down_shexp` across mid
  layers) on unquantized BF16 weights (then re-quantize, or serve as an unmerged FP32 `--lora` adapter). It
  remains limited on multi-hop *RippleEdits* implications [[35]](#references).
- **Synthetic-QA rewriting + high-rank LoRA / DoRA (the only proven weight path for whole-book mastery):**
  Allen-Zhu & Li (ICML 2024 [[39]](#references)) proved a foundational trap in *Physics of Language Models
  (Part 3.1)*: training an LLM on raw document text makes it memorize verbatim strings while scoring **~0% on
  factual QA extraction** unless the text is heavily augmented with diverse paraphrases, entity rewrites, and
  synthetic Q&A/exercises. Actually baking a book into Qwen4's weights therefore requires:
  1. Expanding the book into thousands of diverse synthetic Q&A pairs, explanations, worked examples, and
     contrastive multi-hop prompts;
  2. Training a high-rank **LoRA** [[12]](#references) or **DoRA** (weight-decomposed LoRA, Liu et al.,
     ICML 2024 [[40]](#references)) — or continual pretraining — on a **24–80 GB GPU**;
  3. Accepting some base-model KL shift (and potential dip in stock `blk.40` MTP speculative acceptance).
- **Future low-VRAM weight path:** **Ladder Side-Tuning (LST)** [[23]](#references) with confidence-gated
  residual injection ([§4.2](#42-gated-frozen-backbone-sidecars--residual-buses-side-tuning-lst-and-neural-pcie))
  avoids backpropagating through the 40-layer backbone and isolates collateral KL, but lacks native
  `llama.cpp` runtime support today.

#### 4. The "surgery" that beats weight editing for books & vaults today: externalize the indexer

Look at what Qwen4's internal sparse-attention indexer actually is: **a tiny, fixed-budget (2,048-token)
neural retriever built inside the transformer.** Rather than mutating 35B weights to fight that 2,048-token
funnel (or burning GPU hours on synthetic-QA LoRA that goes stale whenever you edit a note):

1. **Pin a dense distilled Handbook + Vault Map (~15K–40K tokens) in KV cache** via
   [§3.1](#31-pinning-a-book-or-knowledge-vault-in-qwen4s-kv-cache-at-startup) (optionally testing
   `qwen4exp.attention.indexer.top_k=4096` if you have spare VRAM). At 15K–40K tokens, Qwen4's 10 sparse
   layers easily cover the entire conceptual map without dilution.
2. **Pair it with an external RAG retriever** (Lewis et al., NeurIPS 2020 [[41]](#references)) — local `rg` +
   BM25 + `EmbeddingGemma 2` ([`examples/search.py`](../examples/search.py)) — acting as an unlimited-capacity
   external indexer over the raw chapters/notes. It pulls only the exact 2K–6K verbatim source tokens right to
   the **end of the prompt** where attention is sharpest, bypassing *Lost in the Middle* [[38]](#references)
   and delivering 100% citation fidelity, instant updates, and zero training overhead.

---

## 7. Deep dive into Qwen4's architecture: unexplored speed & zero-context knowledge levers

Auditing Qwen4's exact compute graph in our pinned `llama.cpp` build (`f754e88ba`, based on upstream
`b344b48b1`: `src/models/qwen4exp.cpp`, `src/llama-graph.cpp`, `src/llama-model.cpp`, `src/llama-adapter.cpp`,
`src/llama-memory-hybrid-idx.cpp`, `src/llama-memory-recurrent.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`)
against the real `UD-IQ4_XS` GGUF tensor table (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 911 tensors)
exposes architectural levers that standard dense-Transformer playbooks miss — both for pushing speed beyond
[Stage 3 C2](qwen4-laptop-speed.md#stage3-c2) and for adding domain knowledge without sacrificing active
context or VRAM.

### 7.1 Exact per-token memory and bandwidth anatomy (`UD-IQ4_XS`)

Every number below is measured directly from the local Shard-1 GGUF header and tensor dimensions
(`n_embd = 2048`, `n_vocab = 248,320`, 40 trunk layers + 1 MTP layer `blk.40`, `hc = 4` Hyper-Connections
[[43]](#references), 30 Gated DeltaNet layers [[4]](#references), 10 QSA sparse-attention layers with
`n_head_kv = 2`, `head_dim = 256`, `compress_ratio = 4`, `indexer.top_k = 2048`, 256 routed experts with
`k = 8` active):

| Subsystem | Read per token | Stored dtype(s) | Device & architectural note |
|---|---:|---|---|
| **30 Gated DeltaNet layers** (`attn_qkv_gate`, `ssm_out`, etc.) | **757.8 MiB** | `Q5_K` / `Q8_0` | GPU (largest dense weight block) + **120.0 MiB/tok** FP32 `S` state R/W (`60.0 MiB` × 2) |
| **40 CPU MoE layers** (`8/256` active routed experts) | **520.0 MiB** | `IQ4_XS` / `Q4_K` | DDR4 RAM (`~15–16 ms` after Stage 3 C2; `gate` & `up` stored **unmerged**) |
| **`output.weight`** (248,320-row LM head) | **397.9 MiB** | `Q6_K` | GPU — read **once for trunk AND once for every MTP draft step** |
| **Hyper-Connection mixers** (`hc_*` × 40 + `output_hc_*`) | **310.7 MiB** | `Q8_0` / `Q6_K` | GPU (`hc = 4` parallel residual streams, `hc_low_rank = 256`) |
| **10 QSA attention layers** (dense projections) | **276.3 MiB** | `Q8_0` | GPU + only **21.25 MiB/tok** KV read (`2,048 × 1,088 B × 10` at `q8_0`) |
| **40 Shared Experts** (`ffn_*_shexp` + sigmoid gate) | **127.8 MiB** | `Q8_0` / `F32` | GPU — reads `cur` only; **zero data dependency on CPU routed experts** |
| **40 MoE Routers** (`ffn_gate_inp`) | **80.0 MiB** | **`F32`** | GPU (`40 × 2.00 MiB` uncompressed float32; `4.0%` of GPU trunk reads) |
| **PLE (`blk.1`) + 10 QSA Indexers** (`ple_{key,value}`, `indexer.{q,k}_proj`) | **65.2 MiB** | **`BF16`** | GPU (`67.5 MiB` incl. `blk.40` indexer) — **Turing SM75 has no BF16 Tensor Cores** |
| **Trunk GPU weight total** | **2,015.5 MiB** | mixed | Plus `~120 MiB` DeltaNet `S` R/W + `~21.3 MiB` QSA KV |
| **`blk.40` MTP draft step total** (`38.4` dense + `16.5` exps + `397.9` LM head) | **452.7 MiB** | `Q5_K` + `Q6_K` | **`397.9 MiB` (`87.9%`) is `output.weight` alone**; `blk.40` exps sit in `528 MiB` `Q5_K` VRAM |

Two structural facts immediately stand out:

1. **`87.9%` of every MTP draft step's weight traffic is `output.weight`**, because `qwen4exp.cpp`
   (`graph_mtp`, line 684) projects against all 248,320 vocabulary rows just to guess one draft token.
2. **All 10 QSA sparse-attention layers together read only `21.25 MiB` of `q8_0` KV per decode token**
   (`n_head_kv = 2 × head_dim = 256 × 2 [K,V] × 1.0625 B = 1,088 B/tok/layer`), while their pooled indexer
   keys are **16× smaller per token** than K+V (`128 dims × 1.0625 B / 4 tokens = 34 B/tok/layer` =
   **`340 B/tok`** across all 10 layers).

### 7.2 Unexplored Qwen4-specific speed levers

This complements the optimizations already shipped (`Stage 2.5` + `Stage 3 C2` AVX2 + `MTMD_ONDEMAND`,
taking 48K code decode from `16.0 → 35.3 tok/s`) and the existing roadmap in
[qwen4-laptop-speed.md](qwen4-laptop-speed.md) (**C3** async overlap, **C4a/b** double-buffered /
layer-first prefill, **C6** `ngram-mod` + MTP):

1. **Offline-merge `ffn_gate_exps` + `ffn_up_exps` into `ffn_gate_up_exps` (100% lossless, zero C++ needed):**
   - In the shipped `UD-IQ4_XS` GGUF, every trunk layer stores `blk.L.ffn_gate_exps.weight` (`136 MiB`,
     `IQ4_XS`) and `blk.L.ffn_up_exps.weight` (`136 MiB`, `IQ4_XS`) separately.
   - Yet `llama_model_base::create_tensor_gate_up_exps` (`src/llama-model.cpp`, line 4254) and
     `build_moe_ffn` (`src/llama-graph.cpp`, line 2624) **already natively support a merged
     `blk.L.ffn_gate_up_exps.weight` (`[2048, 1024, 256]`)**, executing a single `MUL_MAT_ID` followed by
     zero-copy `gate`/`up` views and `ggml_swiglu_split`.
   - Merging `gate` and `up` rows per expert offline copies raw `IQ4_XS` superblocks with **zero
     re-quantization** (bit-identical weights), eliminates **40 CPU `MUL_MAT_ID` dispatches and 40 threadpool
     sync barriers per token**, halves activation `q8_K` permutation overhead, and improves 6-thread chunk
     balance under Stage 3 C2's `chunk_size = 64` ([`patches/llama.cpp-qwen4-c2-avx2.patch`](../patches/llama.cpp-qwen4-c2-avx2.patch):
     `1024 / 64 = 16` chunks per expert vs. `512 / 64 = 8` chunks across 6 threads).
   - **Measured (2026-12-17, [qwen4-laptop-speed.md](qwen4-laptop-speed.md#track-a-gguf-sweep)):** Verified
     via streaming zero-C++ repacker [`repack_qwen4_gguf.py`](../bench/qwen4-speed/repack_qwen4_gguf.py).
     Isolated `gate+up` merge yielded **`+14.5%` `pp32`**, **`+9.4%` `pp64`**, **`+1.5%` `tg256`** (`Mean KLD 0.0454`);
     combined with `attn_qkv` merge, `BF16/router→F16`, and `blk.40 Q3_K` re-quantization, it achieved
     **`−88 MiB` peak VRAM below stock**, **`+7.1%–8.2%` long-context decode**, **`+1.8%–4.8%` long prefill**,
     and **100% lossless quality** (deployed for `qwen4oblit` as `UD-IQ4_XS-fast`).

2. **Eliminate `blk.40` MTP's `87.9%` LM-head tax & `528 MiB` `Q5_K` footprint (100% lossless on target):**
   Because the main trunk verifies every draft token, any compression or approximation isolated to `blk.40`
   leaves the final output distribution **mathematically unchanged**:
   - **Port `d2t` / BPE-prefix draft vocabulary trimming (FR-Spec, Zhao et al., 2025 [[44]](#references)) —
     empirically tested (2026-12-17, NOT shipped):** Profiling Qwen4's `248,320`-token vocab revealed a hard
     English/code-to-CJK cliff at token **`~95,744`** (`[0..95,744)` is ~96–97% ASCII; `[95,744..147,456)` is
     `0%` ASCII pure CJK). Slicing rows `0..95,999` via zero-copy GPU `ggml_view_2d` cut `244.1 MiB` (`61.3%`)
     of `blk.40`'s LM-head read (`+5.6%` at `885 MHz` clamp), **but** at normal `1,500–1,620 MHz` boost saved
     `< 1 ms` (`+0.7–2.4%` prose, no net `ctx16k` gain) while excluding trailing special tokens (`<tool_call>` at
     `248,058`) and non-English scripts. Only worth revisiting for MTP depth ≥ 2–3 or CPU-resident `blk.40`.
   - **Re-quantize only `blk.40` routed experts (`Q5_K → Q3_K`) — empirically verified WIN (2026-12-17):**
     Re-quantizing `blk.40` alone (`528 → 330 MiB`) reclaimed **`198 MiB` VRAM** (bringing the full Track A
     repack to **`−88 MiB` below stock**) with **100% bit-exact greedy parity** (`6/6` prompts) and full code
     MTP acceptance (`87–91%`).
   - **Lower `k` on `blk.40` only (`k = 4`) — empirically verified lossless, negligible on GPU (`+0.9%`):**
     Confirmed `100%` bit-exact parity and identical MTP acceptance (`94.6% / 70.5%`), but halving GPU-resident
     `blk.40` experts (`16.5 → 8.25 MiB`) saved only ~`0.03 ms`/step (`+0.9%`).

3. **Dynamic Top-P / no-renorm Top-K MoE pruning — empirically tested (2026-12-17) with a critical `RENORM=0` discovery:**
   - Initial renormalized (`w_j / sum_kept`) Dynamic Top-P (`k ∈ [3, 8]`, Huang et al., ACL 2024 [[45]](#references))
     and Static Top-K sweeps degraded quality steeply (`k = 7`: `PPL 1.053×`, `KLD 0.146`; `k = 6`: `PPL 1.114×`,
     `KLD 0.306`), and Static `k = 6` beat Dynamic `top_p = 0.80` on both speed and KL
     ([qwen4-laptop-speed.md](qwen4-laptop-speed.md#track-b-cpp-sweep)).
   - **Follow-up B2b discovery (`RENORM=0` + zero-overhead `view_k`):** Profiling all 40 layers
     ([`trackB2b-router-profile-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-router-profile-20261217.txt)) and
     ablating normalization ([`trackB2b-ablations-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-ablations-20261217.txt))
     proved that **renormalizing surviving weights was the primary villain** — inflating kept routed experts
     against Qwen4's unscaled `ffn_shexp` and 4-stream `res_hc` residual. Computing normal top-8 softmax weights
     and dropping the smallest expert(s) **without renormalizing (`RENORM=0`)** cut PPL loss **`2.4×`–`10×`**:
     - Zero-overhead **`view_k=7` (`RENORM=0`)** (2-line `ggml_view` slice of descending `topk-moe.cu` output,
       no custom ops): **`PPL = 1.0082×`** (`1.0062×` on `blk.2..38`, vs `1.0041×` FP noise floor and `1.0534×`
       for renormalized `k=7`), `Mean KLD = 0.111`, **`+11.5%` decode (`29.70 → 33.10 tok/s`)** and **`+16.7%`
       `pp64`** stacked directly on top of `UD-IQ4_XS-fast` ([`trackB2b-viewk-speed-20261217.txt`](../bench/qwen4-speed/raw/trackB2b-viewk-speed-20261217.txt)).
     - Zero-overhead **`view_k=6` (`RENORM=0`)**: **`PPL = 1.0479×`** (vs `1.1142×` renormalized), `KLD = 0.210`,
       **`+18.3%` decode (`35.12 tok/s`)** and **`+27.3%` `pp64`**.
     - Dynamic `top_p=0.85` (`min_k=5`, `RENORM=0`, `mean_k=6.71`): **`PPL = 1.0091×`** (10× better than
       `1.0937×` renormalized), `KLD = 0.145`, but slower (`32.58 tok/s`) than zero-overhead `view_k=7` (`33.10 tok/s`)
       due to `ggml_map_custom2` dispatch overhead.

4. **Static per-expert frequency pinning (`1.625 MiB`/expert) instead of whole layers or LRU caches:**
   - Moving one whole layer (`NCMOE 40 → 39`) costs `416 MiB` of VRAM for 256 experts, most of which rarely
     fire on a coding workload; dynamic LRU caching (`--moe-cache-mib 1100`) failed because PCIe miss traffic
     outweighed DDR4 reads.
   - Exploit MoE's domain-level Zipf skew — the same empirical skewness exploited by **MoE-Infinity**
     (Xue et al., 2024 [[46]](#references)) — by profiling expert hit frequencies on representative Pi traces
     and **statically pinning only the ~250–350 hottest individual experts across all 40 layers**
     (`~400–560 MiB` VRAM, zero runtime cache misses, zero PCIe transfers). Needs a small loader/scheduler
     patch to place selected expert slices on `CUDA0`.

5. **Turing SM75 precision cleanups and true intra-layer GPU/CPU overlap:**
   - **Convert the 24 `BF16` weights (`67.50 MiB`) and 41 `F32` MoE routers (`82.0 MiB`) to `F16` (+ merge
     `attn_qkv`) — empirically verified WIN (2026-12-17, [qwen4-laptop-speed.md](qwen4-laptop-speed.md#track-a-gguf-sweep)):**
     Verified directly in `ggml/src/ggml-cuda/ggml-cuda.cu` (lines 2148–2155): when
     `!fast_bf16_hardware_available(cc)` (true on Turing SM75, `cc = 750`), `ggml_cuda_mul_mat_cublas`
     demotes `BF16` weights to `GGML_TYPE_F32` (`cublasSgemm`) for any batch `> 8`. Offline conversion via
     [`repack_qwen4_gguf.py`](../bench/qwen4-speed/repack_qwen4_gguf.py) (`max RMS error 5.5e-10`) passed
     `kl_check.sh` on the FP noise floor (`Mean KLD 0.0442`, `PPL 1.0020×`, `Same top p 94.31%`) and delivered
     **`−94 MiB` VRAM**, **`+2.9–3.1%` prefill (`pp512`/`pp2048`)**, and **`+3.6%` `tg256`** in ABBA testing.
   - **Intra-layer GPU/CPU overlap (`ffn_shexp` ∥ `build_moe_ffn`):** In `qwen4exp.cpp` (lines 1359–1395), the
     GPU shared expert (`127.8 MiB`) and its sigmoid gate read only `cur` — completely independent of CPU
     `moe_out`. Running them concurrently hides GPU work and reduces the GPU idle gaps between splits (track
     C3 in [qwen4-laptop-speed.md](qwen4-laptop-speed.md)).
   - **Narrow `indexer.top_k` on short/medium sessions (`--override-kv qwen4exp.attention.indexer.top_k=int:1024`) —
     measured (2026-12-17):** Gave **`+5.6%–7.2%` long prefill** (`16K 544.4 → 575.2`, `32K 545.9 → 576.3`,
     `3.6K tool 477.4 → 511.8 tok/s`), `32K` decode `28.08 → 28.49 tok/s`, flat VRAM (`5,275` vs `5,270 MiB`),
     and 4K-context `Mean KLD = 0.0451` / `PPL 1.0096×` ([§6.2 #1](#1-zero-training-runtime-surgery--widen-qwen4s-sparse-attention-funnel---override-kv)).
   - **Cautious probe — DeltaNet `S` state `FP32 → FP16`:** Reading and writing `60.0 MiB` of FP32 `S` every
     token is `120.0 MiB/tok` of VRAM traffic. Halving it to FP16 saves `60 MiB/tok`, but recurrent delta-rule
     accumulation can be sensitive to reduced precision over long contexts — treat strictly as a needle + KL
     experiment, not an assumed win.

### 7.3 Six Qwen4-native ways to add knowledge without compromising context or VRAM

Almost no other open architecture exposes **five distinct memory and routing surfaces** in a single model:
(a) 10 QSA sparse-attention layers with a trained neural indexer, (b) 30 Gated DeltaNet matrix-memory layers,
(c) 256 routed experts + a per-token sigmoid-gated shared expert, (d) a 20.5B context-gated PLE/Engram n-gram
table, and (e) 4-stream Hyper-Connections. Each suggests a distinct way to inject domain knowledge:

#### 1. Native QSA Cold-KV Vault: GPU Indexer (`324 MiB` for 1M tokens) + CPU/NVMe KV Bank

In a dense Transformer, offloading a 500K–1M-token book vault's KV cache to host RAM or NVMe stalls decode
because every step must stream the entire cache over PCIe. Sparse KV-offloading systems like **ShadowKV**
(Sun et al., 2024 [[47]](#references)) and **Quest** (Tang et al., ICML 2024 [[48]](#references)) solve this
by keeping compact key summaries on GPU and fetching only top-k KV pages from host memory — and **Qwen4
already has a natively trained neural indexer built directly into its weights**:

- **Verified byte budget (`llama-memory-hybrid-idx.cpp`, lines 53–64):** Each QSA layer pools 4 tokens into
  one 128-dim indexer key (`136 B` at `q8_0`). While stock `llama_memory_hybrid_idx` stores `raw | pooled`
  (`2 × 128` elems = `2.66 KiB/tok` across 10 layers) so active sequences can regroup on edits, a **frozen
  read-only book vault** never regroups and needs only the 1-in-4 pooled keys:
  - `10 layers × 136 B / 4 tokens = 340 B/tok` → **`324.25 MiB` in VRAM for 1,000,000 tokens (~8–10 books)!**
  - The matching `K+V` values (`1,088 B/tok/layer × 10 = 10.625 KiB/tok` → `~2.0 GiB` for 200K tokens,
    `~10.1 GiB` for 1M tokens) live offloaded in host RAM or memory-mapped NVMe, taking **0 extra VRAM**.
- **Low PCIe transfer per decode token:** Each step, Qwen4's GPU Lightning Indexer (`lightning-indexer.cu`,
  lines 667–706) scores all pooled blocks and selects at most `top_k = 2,048` rows = **`21.25 MiB` total**
  across all 10 layers. Because consecutive decode tokens reuse most of the same top-k blocks, a small
  `128–256 MiB` VRAM hot-block cache keeps per-token PCIe KV fetches under ~1 ms.
- **RoPE constraint verified in `qwen4exp.cpp` (lines 940, 1185–1186):** Both `pooled_new` and `Kcur` store
  IMRoPE-rotated keys (`rope.freq_base = 10,000,000`, `context_length = 1,048,576`). A cold vault is therefore
  **not** position-free: the clean layout places the frozen vault at prefix positions `0 .. V−1` and begins
  the active conversation at position `V` (well inside Qwen4's 1M RoPE range — freeing **VRAM** without
  breaking relative positions), or stores unrotated keys and applies position offsets on mount.
- **Simpler stepping stone (no host-KV paging):** **Indexer-guided KV pruning** — akin to **SnapKV**
  (Li et al., 2024 [[49]](#references)) — prefill a 150K–200K book, score every 4-token pool with Qwen4's own
  indexer/attention scores, and retain only the top 15–20% highest-utility KV pools plus the 63 MiB DeltaNet
  state, compressing a book ~5× inside regular VRAM.

#### 2. Gated DeltaNet Initial-State Imprinting ("State Tuning" — `63 MiB` Zero-Context Cartridge)

Qwen4's 30 Gated DeltaNet layers (`src/llama-memory-recurrent.cpp`, lines 113–176) maintain a fixed
**`63.09 MiB`** recurrent state: `S` = **`60.00 MiB`** (`30 layers × 32 heads × 128 × 128` FP32 = **15,728,640
fast-weight parameters**), `R` conv state = `2.81 MiB`, and `P` `blk.1` PLE conv state = `0.28 MiB`. Because
Gated DeltaNet updates `S` via online delta-rule associative memory
($S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ [[4]](#references)), two
zero-context mechanisms arise:

- **Zero-training "Warm-State / Evicted-KV" probe — empirically tested (2026-12-17) and REJECTED for factual
  recall:** Using a byte-exact Qwen4 slot-file splicer
  ([`probe_trackC_kv_vault.py`](../bench/qwen4-speed/probe_trackC_kv_vault.py),
  [`trackC-kv-vault-20261217.txt`](../bench/qwen4-speed/raw/trackC-kv-vault-20261217.txt)), we extracted the
  exact warmed `60.00 MiB` FP32 `S` matrices (and full `66.45 MiB` `R + P + S + rs_replay` state) from both a
  **227-token mini-vault** (minimal decay) and the **24,675-token vault**, spliced them into a 3-token empty
  slot (`mem_attn = 3` cells, `mem_idx = 3` cells), and restored via `/slots/0?action=restore`. Although
  restoration succeeded cleanly (`cache_n = 3`) and measurably shifted deterministic next-token logprobs across
  all conditions, **all three warm-state-only conditions (`B: 227-tok S`, `C: 24.7K-tok S`, `D: 24.7K-tok
  R+P+S`) scored `0/8` exact needle recall, `0/3` global topic gist, and `0/3` continuation probes (`0%`)** —
  vs. `100%` (`8/8` + `3/3`) with full KV (`mem_attn` + `mem_idx`) on the exact same prompts. *Architectural
  takeaway:* in a 3:1 hybrid DeltaNet + QSA model, factual retrieval/copy circuits live in the 10 QSA
  full-attention layers; evicting `mem_attn` + `mem_idx` breaks retrieval even over 227 tokens. Do **not**
  use raw warm-state eviction on Qwen4 — use full [§3.1 KV-Vault startup pinning](#31-pinning-a-book-or-knowledge-vault-in-qwen4s-kv-cache-at-startup)
  (which already restores 24.7K tokens in `235.5 ms`).
- **Gradient-trained Initial State ("State Tuning"):** Following **RWKV-7 State Tuning** (Xiao et al., 2025
  [[50]](#references)) and neural-memory test-time memorization in **Titans** (Behrouz et al., 2025
  [[51]](#references)), freeze 100% of Qwen4's weights and optimize *only* the `15.7M`-parameter initial state
  `S_0` on synthetic domain Q&A. The output is a **`63 MiB` hot-swappable binary expertise cartridge** that
  loads in milliseconds, uses `0` context tokens, and adds `0 ms/tok` latency. *Honest limit:* over very long
  chats, DeltaNet's decay $\alpha_t$ gradually overwrites `S_0` unless a subset of heads is held decay-free or
  re-anchored periodically.

#### 3. Plug-in Domain MoE Experts (`256 → 256 + K`) or a Second Gated Shared Expert (`shexp_domain`)

In `qwen4exp.cpp` (lines 1359–1395), every trunk layer already contains two native conditional-computation
sockets — mirroring **LoRAMoE**'s strategy of isolating new skills in MoE plugin branches to prevent world
knowledge forgetting (Dou et al., ACL 2024 [[52]](#references)):

- **Path A — Append `K = 1–4` domain experts (`256 → 256 + K`):** One extra routed expert across all 40 trunk
  layers is `40 × 3 × 2048 × 512 = 125.8M` parameters — only **`~65 MiB` in `IQ4_XS`/`Q4_K`** (plus one extra
  row per layer in `ffn_gate_inp`). Freeze all 256 base experts and train only the `K` new experts + their `K`
  router rows with a retention penalty so they stay below top-8 on general text (`~0` collateral KL). Active
  experts per token stay `k = 8` (zero extra FLOPs), and `1–4` domain experts (`65–260 MiB`) fit entirely on
  GPU even on an 8 GB laptop!
- **Path B — Parallel sigmoid-gated shared expert (`shexp_domain`):** Qwen4's shared expert already has a
  per-token scalar gate `ffn_gate_inp_shexp` (`[2048]`, `8 KB/layer`, line 1385). Attaching a second domain
  shared expert (`~65–128 MiB` across 40 layers) whose gate is negative-biased toward `0` on general prompts
  creates modular, composable domain cartridges aligned directly with Qwen4's FFN topology.

#### 4. Sparse Domain Overlay on Qwen4's 20.5B Engram/PLE Table (`Shard 2` + `ple_key`/`ple_value` LoRA)

Reading `build_ple` (`qwen4exp.cpp`, lines 1464–1646) alongside **DeepSeek Engram** (*Conditional Memory via
Scalable Lookup*, Cheng et al., 2026 [[53]](#references)) and Meta's **Memory Layers at Scale** (Berges et
al., 2024 [[54]](#references)) refines the caveat in
[§6.2 #2](#2-why-qwen4s-shard-2-n-gram-table---ple-is-not-a-shortcut-for-injecting-books):

- Shard 2 hashes bigrams and trigrams into **16 prime-sized tables (~10M rows each)** gated by Layer-1 context
  (`ple_key` × `hidden` → `ple_gate`). A 100K-word domain book touches `<0.2%` of rows, and unique domain
  jargon, opcodes, or proprietary API bigrams/trigrams have near-zero collision across all 16 heads
  simultaneously.
- While training still requires backprop from Layer 40 down to Layer 1 (a 24–80 GB GPU job), the resulting
  artifact does **not** need to replace the 11.5 GiB Shard 2: it is a **~10–50 MiB sparse row-delta overlay**
  on disk plus an optional runtime `--lora` on `blk.1.ple_key` and `blk.1.ple_value` — **both of which already
  call `build_lora_mm` (`qwen4exp.cpp`, lines 1570–1571) and are natively LoRA-addressable in stock
  `llama.cpp` (`src/llama-adapter.cpp`, lines 274–342)**.
- **Inference cost:** `0` extra VRAM, `0` context tokens, `~0` decode overhead. **Best for:** static lexical,
  entity, and API-name memorization (offloading lookup work from attention/MoE, as Engram [[53]](#references)
  demonstrated); pair with #1, #2, or #3 for multi-hop reasoning.

#### 5. Hyper-Connection (`hc = 4`) Stream-Router Adaptation & Multi-Lane Steering

Qwen4 replaces the standard 1-stream residual with **4 parallel residual streams** (`res_hc`, shape
`[2048, 4, T]`) mixed before and after every attention and FFN block by compact low-rank bottlenecks
(`hc_*_down_inject` `[8192, 260]`, `hc_*_up` `[256, 8192]`, `output_hc_*` — **Hyper-Connections**, Zhu et al.,
2024 [[43]](#references)):

- **Natively LoRA-addressable today:** Every `hc_*` projection in `build_hc_mix` (`qwen4exp.cpp`, lines
  388–427) goes through `build_lora_mm`, and `llama_adapter_lora` (`src/llama-adapter.cpp`, lines 274–342)
  matches tensors purely by name with no fixed whitelist. Adapting *only* the `hc_*` stream routers (plus
  optionally `ffn_*_shexp`) re-wires how features flow across the 4 parallel residual highways without touching
  attention QKV, DeltaNet, or routed experts — and runs unmodified via stock `--lora` in `llama.cpp`. *(Note:
  `llama-adapter.cpp` line 290 skips `*_norm.weight` tensors inside LoRA GGUFs.)*
- **Important `build_cvec` source caveat:** `qwen4exp.cpp` line 565 calls `build_cvec(res_hc, il)`, **but**
  `llama_adapter_cvec` (`src/llama-adapter.cpp`, lines 24–31, 75, 112–136) allocates 1D `[n_embd]` (`[2048]`)
  tensors, so `ggml_add` broadcasts the same steering vector identically across all 4 streams in stock
  `llama.cpp`. Steering individual HC lanes independently (e.g., nudging one lane for style while keeping
  reasoning lanes untouched) is a clean future patch (`[n_embd, hc]` = `[2048, 4]`), not a stock feature yet.

#### 6. Self-Compiled Knowledge ("Feynman Pass") Before *Any* Weight or State Update

Regardless of whether you target State Tuning (#2), Plug-in MoE Experts (#3), PLE overlays (#4), or
`hc_*`/`shexp` LoRA (#5), recent knowledge-acquisition work — **SEAL** (*Self-Adapting Language Models*,
Zweiger et al., 2025 [[55]](#references)), **Self-Tuning** (Zhang et al., 2024 [[56]](#references)), and
Allen-Zhu & Li (ICML 2024 [[39]](#references)) — reinforces one rule: **raw document text produces verbatim
memorization without QA generalization.** Because Qwen4 already decodes at ~35 tok/s on this laptop, the
practical local workflow is to run Qwen4 *itself* overnight to compile a book or vault into diverse
paraphrases, multi-hop Q&A, worked derivations, and contrastive edge-cases ("self-edits"), then feed that
compiled dataset into a short cloud/24+ GB GPU training run targeting whichever Qwen4 hook fits best.

### 7.4 Practical feasibility matrix: 8 GB laptop today vs. offline PyTorch / 24+ GB GPU

| Mechanism | Goal | Works in stock `llama.cpp` today? | Needs BF16 / 24+ GB GPU training? | Verified payoff & caveats |
|---|---|---|---|---|
| **Offline-merge `ffn_gate_exps` + `ffn_up_exps`** | Speed | **Yes** (`create_tensor_gate_up_exps` + `build_moe_ffn`) | No (GGUF repack, 0 re-quant) | **Lossless**: −40 CPU barriers/tok + better 6-thread C2 chunk balance |
| **Re-quant `blk.40` (`Q5_K → IQ4_XS/Q3_K`) + `blk.40` `k=4`** | Speed + VRAM | Re-quant: **Yes**; `blk.40` `k=4`: tiny patch | No | **Lossless** on target; reclaims `112–230 MiB` VRAM |
| **Convert `67.5 MiB` `BF16` → `F16`/`Q8_0` (+ `F32` routers → `F16`)** | Speed | Tiny load-time or offline GGUF patch | No | Unlocks SM75 FP16 Tensor Cores on prefill (`ggml-cuda.cu:2148`) + −40 MiB/tok router BW |
| **`d2t` trimmed draft vocab on `blk.40` (FR-Spec [[44]](#references))** | Speed | Port `qwen35moe.cpp` `d2t` (~0.5–1 day) | No (corpus frequency table) | **Lossless**; slashes `blk.40`'s `87.9%` (`398 MiB`) LM-head tax 8×–15× |
| **Dynamic Top-P MoE routing (`k ∈ [3, 8]`, [[45]](#references))** | Speed | Small `build_moe_ffn` patch | No | ~25–35% fewer CPU expert reads, far lower KLD than fixed `k=6` |
| **Static per-expert GPU pinning (~300 hot experts, [[46]](#references))** | Speed | Loader/scheduler slice-offload patch | No (profile on Pi traces) | ~12–16 layers of speedup for ~1 layer (`~480 MiB`) of VRAM, 0 PCIe thrash |
| **Warm-State / Evicted-KV probe (keep `63 MiB` DeltaNet `S`)** | Knowledge (`0` ctx) | Small slot/memory patch (`seq_rm` blocks partial clear) | No | Instant local test of raw DeltaNet retention (lossy on early chapters) |
| **QSA Cold-KV Vault (`324 MiB` GPU index + RAM/NVMe KV, [[47]](#references)[[48]](#references))** | Knowledge (`1M` vault) | Custom `llama_memory_hybrid_idx` host paging | No | **Highest-fidelity vault path** on 8 GB VRAM (prefix positions `0..V−1` within 1M RoPE) |
| **`hc_*` / `shexp` / `ple_{key,value}` `--lora`** | Style / domain | **Yes** (`llama-adapter.cpp` binds all `build_lora_mm`) | **Yes** (PyTorch BF16) | Native stock `llama.cpp` inference; zero base GGUF mutation |
| **State Tuning (`S_0` `63 MiB`, [[50]](#references)), Plug-in Experts (`256+K`, [[52]](#references)), PLE overlay ([[53]](#references))** | Knowledge (`0` ctx) | Small `llama.cpp` loader/graph patch | **Yes** (PyTorch BF16 + SEAL/Self-Tuning data [[55]](#references)[[56]](#references)) | True zero-context, modular domain cartridges with `~0` collateral KL |

---

## References

1. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao
   Zhang, Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention*
   (vLLM). SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
2. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos
   Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *SGLang: Efficient Execution of
   Structured Language Model Programs* (RadixAttention). NeurIPS 2024.
   [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
3. `ggml-org/llama.cpp` server documentation (`--cache-prompt`, `--cache-ram`, `--cache-idle-slots`,
   `--slot-save-path`, `/slots/{id}?action=save|restore`, `--control-vector-scaled`):
   [`tools/server/README.md`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
4. Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*.
   ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
5. Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain, Deep Ganguli, Tom Henighan, Andy Jones, Nicholas
   Joseph, Ben Mann, Nova DasSarma, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, Jackson Kernion,
   Kamal Ndousse, Catherine Olsson, Dario Amodei, Tom Brown, Jack Clark, Sam McCandlish, Chris Olah, Jared
   Kaplan. *A General Language Assistant as a Laboratory for Alignment* (early context distillation
   experiments). 2021. [arXiv:2112.00861](https://arxiv.org/abs/2112.00861).
6. Eunbi Choi, Yongrae Jo, Joel Jang, Minjoon Seo. *Prompt Injection: Parameterization of Fixed Inputs*.
   2022. [arXiv:2206.11349](https://arxiv.org/abs/2206.11349).
7. Charlie Snell, Dan Klein, Ruiqi Zhong. *Learning by Distilling Context*. 2022.
   [arXiv:2209.15189](https://arxiv.org/abs/2209.15189).
8. Aman Bhargava, Cameron Witkowski, Alexander Detkov, Matt Thomson. *Prompt Baking*. 2024.
   [arXiv:2409.13697](https://arxiv.org/abs/2409.13697).
9. Haebin Shin, Lei Ji, Yeyun Gong, Sungdong Kim, Eunbi Choi, Minjoon Seo. *Generative Prompt
   Internalization* (GenPI). NAACL 2025. [arXiv:2411.15927](https://arxiv.org/abs/2411.15927).
10. Tianzhu Ye, Li Dong, Xun Wu, Shaohan Huang, Furu Wei. *On-Policy Context Distillation for Language
    Models* (OPCD). 2026. [arXiv:2602.12275](https://arxiv.org/abs/2602.12275).
11. Xun Wang, Ruishuo Chen, Zhuoran Li, Yu Chen, Longbo Huang. *When Context Returns: Toward Robust
    Internalization in On-Policy Distillation*. 2026. [arXiv:2606.11627](https://arxiv.org/abs/2606.11627).
12. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu
    Chen. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
    [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
13. Dan Biderman, Jacob Portes, Jose Javier Gonzalez Ortiz, Mansheej Paul, Philip Greengard, Connor
    Jennings, Daniel King, Sam Havens, Vitaliy Chiley, Jonathan Frankle, Cody Blakeney, John P. Cunningham.
    *LoRA Learns Less and Forgets Less*. TMLR 2024. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
14. Reece Shuttleworth, Jacob Andreas, Antonio Torralba, Pratyusha Sharma. *LoRA vs Full Fine-tuning: An
    Illusion of Equivalence*. 2024. [arXiv:2410.21228](https://arxiv.org/abs/2410.21228).
15. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of
    Quantized LLMs*. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).
16. Bingchen Zhao, Haoqin Tu, Chen Wei, Jieru Mei, Cihang Xie. *Tuning LayerNorm in Attention: Towards
    Efficient Multi-Modal LLM Finetuning*. ICLR 2024. [arXiv:2312.11420](https://arxiv.org/abs/2312.11420).
17. Haokun Liu, Derek Tam, Mohammed Muqeeth, Jay Mohta, Tenghao Huang, Mohit Bansal, Colin Raffel.
    *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (IA3 / T-Few).
    NeurIPS 2022. [arXiv:2205.05638](https://arxiv.org/abs/2205.05638).
18. Andy Zou, Long Phan, Sarah Chen, James Campbell, Phillip Guo, Richard Ren, Alexander Pan, Xuwang Yin,
    Mantas Mazeika, Ann-Kathrin Dombrowski, Shashwat Goel, Nathaniel Li, Michael J. Byun, Zifan Wang, Alex
    Mallen, Steven Basart, Sanmi Koyejo, Dawn Song, Matt Fredrikson, J. Zico Kolter, Dan Hendrycks.
    *Representation Engineering: A Top-Down Approach to AI Transparency*. 2023.
    [arXiv:2310.01405](https://arxiv.org/abs/2310.01405).
19. Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, Monte
    MacDiarmid. *Steering Language Models With Activation Engineering* (ActAdd). 2023.
    [arXiv:2308.10248](https://arxiv.org/abs/2308.10248).
20. Nina Rimsky (Panickssery), Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt
    Turner. *Steering Llama 2 via Contrastive Activation Addition* (CAA). ACL 2024.
    [arXiv:2312.06681](https://arxiv.org/abs/2312.06681).
21. Vivek Ramanujan, Mitchell Wortsman, Aniruddha Kembhavi, Ali Farhadi, Mohammad Rastegari. *What's Hidden
    in a Randomly Weighted Neural Network?* (Edge-Popup). CVPR 2020.
    [arXiv:1911.13299](https://arxiv.org/abs/1911.13299).
22. Jeffrey O. Zhang, Alexander Sax, Amir Zamir, Leonidas Guibas, Jitendra Malik. *Side-Tuning: A Baseline
    for Network Adaptation via Additive Side Networks*. ECCV 2020.
    [arXiv:1912.13503](https://arxiv.org/abs/1912.13503).
23. Yi-Lin Sung, Jaemin Cho, Mohit Bansal. *LST: Ladder Side-Tuning for Parameter and Memory Efficient
    Transfer Learning*. NeurIPS 2022. [arXiv:2206.06522](https://arxiv.org/abs/2206.06522).
24. Lvmin Zhang, Anyi Rao, Maneesh Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models*
    (ControlNet zero-convolutions). ICCV 2023. [arXiv:2302.05543](https://arxiv.org/abs/2302.05543).
25. Alexey Fateev (`alesha-pro`). *weird-silicon — `02-pte-tuning`: Linux 4-KiB MMU Page-Table Fine-Tuning
    for Frozen BF16 Weights* (experimental open-source prototype, not peer-reviewed). 2026.
    [github.com/alesha-pro/weird-silicon](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning).
26. James Jackson (`jacksonjp0311-gif` / `@unifiedenergy11`). *CORTEX Studio — Artificial Cognition*
    (`v43–v52`: `CortexGraftO2Organ`, `CortexOrganBus`, `CortexLiveGenerationBus`, `NativeFP32SideBranchLinear`,
    "Universal Neural PCIe"; experimental open-source prototype, not peer-reviewed). 2026.
    [github.com/jacksonjp0311-gif/cortex-artificial-cognition](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition).
27. Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda. *Refusal
    in Language Models Is Mediated by a Single Direction*. NeurIPS 2024.
    [arXiv:2406.11717](https://arxiv.org/abs/2406.11717).
28. Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh
    Hajishirzi, Ali Farhadi. *Editing Models with Task Arithmetic*. ICLR 2023.
    [arXiv:2212.04089](https://arxiv.org/abs/2212.04089).
29. Nathaniel Li, Alexander Pan, Anjali Gopal, et al. *The WMDP Benchmark: Measuring and Reducing Malicious
    Use With Unlearning* (RMU). ICML 2024. [arXiv:2403.03218](https://arxiv.org/abs/2403.03218).
30. Aengus Lynch, Phillip Guo, Aidan Ewart, Stephen Casper, Dylan Hadfield-Menell. *Eight Methods to Evaluate
    Robust Unlearning in LLMs*. 2024. [arXiv:2402.16835](https://arxiv.org/abs/2402.16835).
31. Jakub Łucki, Boyi Wei, Yangsibo Huang, Peter Henderson, Florian Tramèr, Javier Rando. *An Adversarial
    Perspective on Machine Unlearning for AI Safety*. 2024.
    [arXiv:2409.18025](https://arxiv.org/abs/2409.18025).
32. Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov. *Locating and Editing Factual Associations in
    GPT* (ROME). NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
33. Kevin Meng, Arnab Sen Sharma, Alex J. Andonian, Yonatan Belinkov, David Bau. *Mass-Editing Memory in a
    Transformer* (MEMIT). ICLR 2023. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).
34. Junfeng Fang, Houcheng Jiang, Kun Wang, Yunshan Ma, Jie Shi, Xiang Wang, Xiangnan He, Tat-Seng Chua.
    *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*. ICLR 2025.
    [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
35. Roi Cohen, Eden Biran, Ori Yoran, Amir Globerson, Mor Geva. *Evaluating the Ripple Effects of Knowledge
    Editing in Language Models* (RippleEdits). TACL 2024.
    [arXiv:2307.12976](https://arxiv.org/abs/2307.12976).
36. Dawid J. Kopiczko, Tijmen Blankevoort, Yuki M. Asano. *VeRA: Vector-based Random Matrix Adaptation*.
    ICLR 2024. [arXiv:2310.11454](https://arxiv.org/abs/2310.11454).
37. Brian Lester, Rami Al-Rfou, Noah Constant. *The Power of Scale for Parameter-Efficient Prompt Tuning*.
    EMNLP 2021. [arXiv:2104.08691](https://arxiv.org/abs/2104.08691).
38. Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang.
    *Lost in the Middle: How Language Models Use Long Contexts*. TACL 2024.
    [arXiv:2307.03172](https://arxiv.org/abs/2307.03172).
39. Zeyuan Allen-Zhu, Yuanzhi Li. *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction*.
    ICML 2024. [arXiv:2309.14316](https://arxiv.org/abs/2309.14316).
40. Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, Pavlo Molchanov, Yu-Chiang Frank Wang, Kwang-Ting Cheng,
    Min-Hung Chen. *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML 2024.
    [arXiv:2402.09353](https://arxiv.org/abs/2402.09353).
41. Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich
    Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela. *Retrieval-Augmented
    Generation for Knowledge-Intensive NLP Tasks* (RAG). NeurIPS 2020.
    [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
42. Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean
    Wang, Zhiping Xiao, et al. *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse
    Attention* (NSA). ACL 2025. [arXiv:2502.11089](https://arxiv.org/abs/2502.11089).
43. Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, et al. *Hyper-Connections*. 2024 (ICLR 2025).
    [arXiv:2409.19606](https://arxiv.org/abs/2409.19606).
44. Weilin Zhao, Tengyu Pan, Xu Han, Yudi Zhang, et al. *FR-Spec: Accelerating Large-Vocabulary Language Models
    via Frequency-Ranked Speculative Sampling*. 2025. [arXiv:2502.14856](https://arxiv.org/abs/2502.14856).
45. Quzhe Huang, Zhenwei An, Nan Zhuang, Mingxu Tao, et al. *Harder Tasks Need More Experts: Dynamic Routing
    in MoE Models*. ACL 2024. [arXiv:2403.07652](https://arxiv.org/abs/2403.07652).
46. Leyang Xue, Yao Fu, Zhan Lu, Luo Mai, et al. *MoE-Infinity: Efficient MoE Inference on Personal Machines
    with Sparsity-Aware Expert Cache*. 2024. [arXiv:2401.14361](https://arxiv.org/abs/2401.14361).
47. Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, et al. *ShadowKV: KV Cache in Shadows for High-Throughput
    Long-Context LLM Inference*. 2024. [arXiv:2410.21465](https://arxiv.org/abs/2410.21465).
48. Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, et al. *Quest: Query-Aware Sparsity for Efficient
    Long-Context LLM Inference*. ICML 2024. [arXiv:2406.10774](https://arxiv.org/abs/2406.10774).
49. Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, et al. *SnapKV: LLM Knows What You are Looking for
    Before Generation*. 2024. [arXiv:2404.14469](https://arxiv.org/abs/2404.14469).
50. Liu Xiao, Li Zhiyuan, Lin Yueyu. *State Tuning: State-based Test-Time Scaling on RWKV-7*. 2025.
    [arXiv:2504.05097](https://arxiv.org/abs/2504.05097).
51. Ali Behrouz, Peilin Zhong, Vahab Mirrokni. *Titans: Learning to Memorize at Test Time*. 2024.
    [arXiv:2501.00663](https://arxiv.org/abs/2501.00663).
52. Shihan Dou, Enyu Zhou, Yan Liu, Songyang Gao, et al. *LoRAMoE: Alleviate World Knowledge Forgetting in
    Large Language Models via MoE-Style Plugin*. ACL 2024. [arXiv:2312.09979](https://arxiv.org/abs/2312.09979).
53. Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, et al. *Conditional Memory via Scalable Lookup: A New Axis
    of Sparsity for Large Language Models* (Engram). 2026. [arXiv:2601.07372](https://arxiv.org/abs/2601.07372).
54. Vincent-Pierre Berges, Barlas Oğuz, Daniel Haziza, Wen-tau Yih, et al. *Memory Layers at Scale*. 2024.
    [arXiv:2412.09764](https://arxiv.org/abs/2412.09764).
55. Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, et al. *Self-Adapting Language Models* (SEAL). 2025.
    [arXiv:2506.10943](https://arxiv.org/abs/2506.10943).
56. Xiaoying Zhang, Baolin Peng, Ye Tian, Jingyan Zhou, et al. *Self-Tuning: Instructing LLMs to Effectively
    Acquire New Knowledge through Self-Teaching*. 2024. [arXiv:2406.06326](https://arxiv.org/abs/2406.06326).
57. Ludovico Comito (`ludocomito`). *Platonic Self-Refinement: Distilling In-Context Factual Recall into a
    Single Closed-Form Orthogonal Rotation* (MIT-licensed open-source code, cached JSON runs, and technical
    blog post; not peer-reviewed). 2026.
    [github.com/ludocomito/platonic-self-refinement](https://github.com/ludocomito/platonic-self-refinement) ·
    [ludocomito.dev/blog/platonic-self-refinement](https://ludocomito.dev/blog/platonic-self-refinement/).
