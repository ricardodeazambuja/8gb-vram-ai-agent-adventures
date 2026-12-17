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

| Prefix size | Fits comfortably in | Approx. Qwen4 slot `.bin` size | Cold prefill (`556–699 tok/s`) | NVMe `action=restore` |
|---:|---|---:|---:|---:|
| ~3K tokens (normal `pi` prompt) | `CTX=65536` (default) | ~100 MiB | ~4–5 s | ~0.2 s |
| ~16K tokens (distilled handbook/map) | `CTX=65536` (default) | ~270 MiB | ~23–29 s | ~0.5 s |
| ~32K tokens (compact book / vault) | `CTX=65536` (leaves ~32K for chat) | ~480 MiB | ~45–60 s | ~0.8 s |
| ~64K–80K tokens (full technical book) | `CTX=131072` (opt-in; auto `-ub 2048`) | ~0.9–1.1 GiB | ~100–145 s | ~1.5 s |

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

### 4.3 What would actually change the verdict on an 8 GB laptop?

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
  table entries encode local lexical/entity priors rather than multi-hop conceptual reasoning.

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
