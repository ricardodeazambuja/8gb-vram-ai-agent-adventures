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
| **Persistent prompt cache** (`--slot-save-path`, `--cache-disk`) | 0 tokens (skips cold prefill) | Instant (re-save snapshot) | Zero | **100% exact** (requires identical model/flags) | Large static system prompts across restarts |
| **Control / steering vector** (`--control-vector-scaled`) | 100% of steered trait | Dial strength at runtime | ~1 min CPU, ~190 KB | Narrow safe range; shifts habits, not skills | Lightweight tone/conciseness nudges |
| **Norm-only / IA3 adapter** ([fine-tuning.md](fine-tuning.md)) | 100% of trained habit | Must retrain & re-bake | 13–44 min on 0.5B–2B models | Preserves base model well (~200K params) | Small models (`0.5B–4B`) failing to obey rules in-context |
| **LoRA / Context distillation** ("prompt baking") | 100% of baked prompt | Must regenerate data & retrain | Cloud GPU for 26B–35B MoEs | Drift, "intruder dimensions", context-return bugs | High-volume stateless serving of a frozen prompt; adding new skills |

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
Baking** (Bhargava et al., 2024 [[8]](#references)), **Generative Context Distillation** (Shin et al.,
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

## 3. What to use instead on this laptop: persistent prompt caches in `llama-server`

If you have a large static system prompt (say, 5K–20K tokens of coding guidelines or reference docs) and
don't want to re-prefill it after restarting the server, `llama-server` lets you persist the exact
precomputed KV + DeltaNet state on disk [[3]](#references) — zero training, zero drift, instant edits:

### Option A — Automatic prompt cache across restarts (`--cache-ram` + `--cache-disk`)

`llama-server` keeps recent prompt prefixes in host RAM (`--cache-ram`, default `8192` MiB; lower it on a
32 GB machine running 20 GB MoEs so it doesn't compete with CPU experts) and can spill them to a persistent
folder on disk via `--cache-disk` [[3]](#references):

```bash
mkdir -p /tmp/llama-prompt-cache
EXTRA_ARGS="--cache-ram 1024 --cache-disk /tmp/llama-prompt-cache" scripts/llm qwen4 serve
```

### Option B — Explicit save/restore of a static system prompt (`--slot-save-path`)

Start the server with a slot directory, send one dummy/warmup request containing your static system prompt,
and snapshot slot `0` to disk [[3]](#references):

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

**Two practical rules for caching:**
- Put everything **static** (system prompt, permanent rules, fixed tool schemas) at the very front of the
  prompt and anything **dynamic** (timestamps, git status, current files) *after* it — a single changed
  token invalidates the cache from that point forward.
- Saved slot files are tied to the exact model file, chat template, and KV quantization (`-ctk`/`-ctv`);
  changing any of them requires regenerating the snapshot.

---

## References

1. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao
   Zhang, Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention*
   (vLLM). SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
2. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos
   Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng. *SGLang: Efficient Execution of
   Structured Language Model Programs* (RadixAttention). NeurIPS 2024.
   [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
3. `ggml-org/llama.cpp` server documentation (`--cache-ram`, `--cache-disk`, `--slot-save-path`,
   `/slots/{id}?action=save|restore`, `--control-vector-scaled`):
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
9. Haebin Shin, Lei Ji, Yeyun Gong, Sungdong Kim, Eunbi Choi, Minjoon Seo. *Generative Context
   Distillation* (GenPI). NAACL 2025. [arXiv:2411.15927](https://arxiv.org/abs/2411.15927).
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
