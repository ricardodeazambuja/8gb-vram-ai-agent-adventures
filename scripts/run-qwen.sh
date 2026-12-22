#!/usr/bin/env bash
#
# run-qwen.sh — serve one of the models below with llama.cpp's OpenAI-compatible server,
# on the same port pi already uses. (It started life serving the Qwen candidates, hence the
# name; it now covers every model except the Gemma 4 family: run-server.sh.)
#
# Pick the model with QMODEL (download first: scripts/download-models.sh):
#   qwen36   Qwen3.6-35B-A3B UD-IQ4_XS        MoE, 3B active -> experts in RAM (--cpu-moe)
#   distill  Qwen3.8-35B-A3B-Distill IQ4_XS   MoE, 3B active -> experts in RAM (--cpu-moe)
#   bonsai2  Ternary-Bonsai-2-27B PTQ1_0      DENSE, 5.95 GB -> all on GPU (-ngl 99), 32K context
#   bonsai2q2 The same in Q2_0                DENSE, 7.63 GB -> 60 of 64 layers, our fork
#   qwen3vl  Qwen3-VL-8B-Instruct Q4_K_M      DENSE, 5.0 GB  -> all on GPU (-ngl 99), vision model
#   dory     Nemotron-Labs-Dory1.0-4B Q5_K_M  LOOPED, 3.7 GB -> all on GPU (-ngl 999), Dory PR build
#   spark    XHToken Spark-X2.6-4B Q8_0       DENSE, 4.4 GB -> all on GPU (-ngl 99), upstream llama.cpp
#   flint    Recursive Flint UD-Q3_K_XL       MoE, 2.5B active -> experts in RAM (--n-cpu-moe 42), upstream
#   bolt     NVIDIA Nemotron 3.5 Bolt 74B     Mamba/MoE, 9B active -> experts in RAM, upstream (NVIDIA's QAD IQ2)
#   e4b      NVIDIA Nemotron 3.5 Bolt E4B     DENSE 8B (4B eff.), 6.2 GB -> all on GPU (-ngl 999), upstream
#   groot    Groot-19B-A3B-261023 Q4_K_M      MoE, 3B active, 11.7 GB -> experts partly in RAM, upstream
#   ornith   Ornith-1.5-35B-A3B Q4_K_M        MoE, 3B active, 21.7 GB -> experts in RAM, upstream
#   qwen4    Qwen4-35B-A3B UD-IQ4_XS          MoE, 3B active, 20.5 GB (or 20.3 GB UD-IQ4_XS-fast) + 11.5 GB n-gram table
#            read from disk, experts in RAM; needs the qwen4-c2-avx2 build (QWEN4_LLAMA)
#   lfm25    LFM2.5-24B-A2B QAD Q4_0          MoE, 2B active, 13.6 GB -> experts partly in RAM, upstream
#   lfm3     LFM3-1.7B Q8_0                   DENSE, all on GPU, agent model
#   lfm3vl   LFM3-VL-2B Q8_0                  DENSE, all on GPU, vision (--image)
#   lfm25vl  LFM2.5-VL-450M F16               DENSE, all on GPU, vision (--image)
#   locate   LocateAnything-3B Q8_0           boxes and points only, vision (--image)
#   vibe3b / vibe15  VibeThinker 3B, 1.5B Q8_0  one-shot reasoners, no native tool calls
#   twil             TwIL-8B Q4_K_M verbose     math/code reasoner, dense 8B, 24K, no tool training
#
# Not chat models, so they have no start-qwen.sh or pi: start the server, then call its API.
#   lfm3audio  LFM3-Audio-2B Q8_0             speech in and out, projector always on (/v1/realtime)
#   eg2        EmbeddingGemma 2 Q8_0          embeddings (/v1/embeddings)
#   d1         d1-2B Q8_0                     decisions (/v1/systemone)
#   clefflash  Clef-Flash Q4_K_M              decisions (/v1/systemone), 7 GB
#
# The easy way to run any of these is scripts/llm <name> (it uses the same names and adds the
# measured MoE expert cache). This script is the building block underneath.
#
# MoE models default to 128K: their KV caches are small (the Qwen3.6 family's 30 Gated DeltaNet + 10
# full-attention layers take ~1.4 GB at 128K, q8_0). Dense models default to what fits next to their
# weights (the per-model CTX below).
#
# Config (override via env vars):
#   QMODEL     qwen36 | distill | bonsai2 | bonsai2q2 | bonsai25 | lightning | qwen3vl | dory | spark | flint | bolt | e4b | groot | ornith | qwen4 | lfm25 | lfm3 | lfm3vl | lfm25vl | locate | lfm3audio | vibe3b | vibe15 | twil | eg2 | d1 | clefflash  (default: qwen36)
#   MODEL      path to the .gguf                       (default: per QMODEL)
#   MMPROJ     vision projector                        (default: per QMODEL; used with --image)
#   MMPROJ_GPU 1 = vision projector on the GPU, 0 = CPU  (default: 0; qwen3vl 1 — its 0.75 GB
#              projector fits next to the model, and on the CPU a 4K photo takes minutes)
#   IMAGE_MAX_TOKENS  cap on tokens per image (dynamic-resolution models)  (default: model's own;
#              qwen3vl 1024 — uncapped, a 4K photo is 4096 tokens and OOMs the GPU encoder)
#   CTX        context window                          (default: 131072 MoE; dense per model: 110592 spark, 65536 dory
#              and e4b, 40960 vibe*, 32768 bonsai2/lfm3vl/lfm25vl/default, 24576 twil, 16384 bonsai2q2/qwen3vl/lfm3audio,
#              8192 locate/eg2/d1/clefflash, 131072 lfm3)
#   NCMOE      MoE only: keep only the first N layers' experts on CPU, rest on GPU
#              (faster, more VRAM). NCMOE= (empty) = all experts on CPU.
#              (default: measured fit at 128K — qwen36 32, distill 34, flint 42, groot 27, ornith 34, lfm25 27; the distill's
#              experts are bigger and OOM at 32. See docs/models/qwen3.6-35b-a3b.md)
#   MOE_CACHE  MoE only, off unless set (scripts/llm sets auto for qwen36, distill, flint, ornith, groot, lfm25, lightning): N MiB (or auto = the per-model size below) of VRAM for an LRU cache of the experts (--moe-cache-mib), every
#              expert in RAM (--cpu-moe), and NCMOE ignored. Needs our fork's adventures branch (the default
#              build; upstream PR #30966). Measured +58% decode on qwen36 at the same VRAM as NCMOE=32 (MOE_CACHE=2900);
#              auto = qwen36 2900, flint 2168, ornith 2983 (each the VRAM its NCMOE default uses); distill 2770 with
#              batch 2048 (+34% decode, long prompts 2.3x faster; room for a ~700 MiB desktop, see
#              bench/moe-cache/README.md); groot 2821 (+20%) and lfm25 3712 (+29%), each smaller than its NCMOE
#              default's VRAM (bench/moe-cache/models/step17-groot-lfm25-size.sh). See docs/how-it-fits.md §12.
#              (default: empty = off)
#   MOE_CACHE_MAX_BATCH  batches up to N tokens go through the cache, bigger ones copy every expert they use
#              (--moe-cache-max-batch; also sets GGML_OP_OFFLOAD_MIN_BATCH to N+1 unless already set)
#              (default: empty = the binary's 32; with MOE_CACHE=auto, distill 256, qwen36 and flint 128)
#   MOE_CACHE_ADAPT  1 = MOE_CACHE=auto shrinks the cache by however much more VRAM is in use at launch than its
#              size leaves room for (qwen36 380, distill 700, flint 500, ornith 430, groot 730, lfm25 600 MiB); 0 = the measured size
#              as is  (default: 1)
#   MOE_CACHE_SHARE  share of cache misses computed on the CPU instead of copied over PCIe
#              (--moe-cache-cpu-share)  (default: 0.95)
#   NGL        dense only: transformer layers on GPU   (default: bonsai2, qwen3vl 99 = all;
#              dory 999 — its layer count includes every loop, so 99 leaves layers on the CPU)
#   KVQUANT    KV-cache type, both K and V             (default: q8_0)
#   LOOPS      dory only: passes through the shared recurrent block, 1-4  (default: 2, the card's
#              recommendation; measured 43 / 31 / 22 / 19 tok/s for 1-4)
#   LOOP_KV    dory only: per_loop (one KV cache per loop) | last_loop (one cache, the last
#              loop's; KV size of 1 loop at any LOOPS)  (default: per_loop for LOOPS 1-2, as on
#              the card; last_loop for 3-4, whose per-loop caches don't fit 64K on 8 GB)
#   FA         flash attention on | off | auto        (default: on)
#   MTP        1 = speculative decoding with a draft (MTP) head: dense models, qwen4 and lightning
#              (default: 1 for qwen4, bonsai25 and lightning, where it is faster; 0 for the rest: it was slower
#              on a dense model half in RAM, 2.0 vs 2.5 tok/s)
#   TEMP / TOP_P / TOP_K / MIN_P / PRESENCE_PENALTY / REPEAT_PENALTY  sampling  (default: per QMODEL, from the
#              model cards: qwen36 + distill 0.6/0.95/20/0, the
#              "precise coding" thinking preset; bonsai2 1.0/0.95/20, min-p 0.05 per its card;
#              qwen3vl 0.7/0.8/20/1.5, the card's VL preset; dory, spark 1.0/0.95/0 (off)/0;
#              lfm25 0.1/1.0/50/0 + repeat-penalty 1.05)
#   NP / BATCH / UBATCH  slots / batch sizes           (default: 1 / 512 / 512; flint, groot, ornith, lfm25, bolt, lightning
#              1 / 2048 / 2048; bonsai25 1 / 256 / 256)
#   EXTRA_ARGS any extra llama-server flags
#   PRINT_CONFIG  1 = print the resolved model, alias, context and projector, then exit
#   HOST/PORT  bind address                            (default: 127.0.0.1 / 8080)
#   CUDA_BIN / CUDA_ENV  CUDA build + its env          (default: our fork's adventures branch
#              in ../llama.cpp (ADV_LLAMA), for every model, and env llamacpp-cuda)
#
# Flags (CLI args, not env vars):
#   --image    load the vision projector ($MMPROJ) (CPU unless MMPROJ_GPU=1). Other args pass through.
#              On by default for every model that has one (pi's provider entry says those take images,
#              and without the projector an image ends pi's turn with a 500); a missing file means text only.
#   --no-image text only: skip the projector even where it is on by default.
#
# Examples:
#   bash scripts/run-qwen.sh                           # Qwen3.6-35B-A3B, 128K ctx
#   QMODEL=distill bash scripts/run-qwen.sh            # the 3.8-distilled 35B-A3B
#   NCMOE= bash scripts/run-qwen.sh                    # all experts on CPU (least VRAM)
#
set -euo pipefail

# -h / --help: print this script's header comment block and exit.
for _arg in "$@"; do case "$_arg" in
  -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \?//p}' "${BASH_SOURCE[0]}"; exit 0 ;;
esac; done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Our llama.cpp: our fork, branch `adventures` = upstream master of 2026-11-08 merged into our work
# (LocateAnything PR #24749 + Dory PR #30306 + PrismML's fork for Bonsai's PTQ1_0) + the MoE expert cache, next to this repo.
# Override with ADV_LLAMA=/path/to/clone.
ADV_BIN="${ADV_LLAMA:-$REPO_ROOT/../llama.cpp}/build/bin/llama-server"

QMODEL="${QMODEL:-qwen36}"
case "$QMODEL" in
  qwen36)
    KIND=moe
    _dir="$REPO_ROOT/models/qwen36-35b-a3b"
    _model="$_dir/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
    _mmproj="$_dir/mmproj-F16.gguf"
    ALIAS=qwen3.6-35b-a3b
    _ngl=30; _ctx=; _minp=0; _bin=
    _ncmoe=32
    _moecache=2900; _moecache_desk=380   # desk: desktop VRAM (MiB) this size leaves room for, measured
    _moecache_maxbatch=128   # 48-128-token turns read 11-17% faster; experimental/step14-mb128.sh
    _temp=0.6 ;;
  distill)
    KIND=moe
    _dir="$REPO_ROOT/models/qwen38-35b-a3b-distill"
    _model="$_dir/Qwen3.8-35B-A3B-IQ4_XS.gguf"
    _mmproj="$_dir/mmproj-Qwen3.8-35B-A3B-F16.gguf"
    ALIAS=qwen3.8-35b-a3b-distill
    _ngl=30; _ctx=; _minp=0; _bin=
    _ncmoe=34
    # MOE_CACHE=auto: batch 2048 + 2770 MiB. Measured at 2900: 6820 MiB own peak (desktop <= ~570 MiB);
    # 130 MiB less leaves room for a ~700 MiB desktop. Cache-path batch limit 256: 48-200-token turns
    # read 30-43% faster. bench/moe-cache/experimental/logs/step10.log, step11.log.
    _moecache=2770; _moecache_batch=2048; _moecache_maxbatch=256; _moecache_desk=700
    _temp=0.6 ;;
  bonsai2)
    # Qwen3.8-27B in ternary weights (5.95 GB) — fits fully on an 8 GB GPU. PTQ1_0 and the
    # Hadamard transforms it needs come from PrismML's fork, merged into ours (stock llama.cpp
    # rejects PTQ1_0). See docs/models/bonsai2-27b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/bonsai2-27b"
    _model="$_dir/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
    _mmproj="$_dir/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"
    ALIAS=bonsai2-27b
    # 32K with a q8_0 KV: 7.1 GB in use. 48K also runs (7.7 GB, too tight to be the default); 64K
    # doesn't load. Prism's own build had no Turing code for a q8_0 KV and stopped at 16K f16.
    _ngl=99; _ctx=32768; _minp=0.05
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  bonsai25)
    # Ternary Bonsai 2.5 27B: Bonsai 2's successor, same base (Qwen3.8-27B) and format (PTQ1_0), retrained
    # for agents. Default: the -mtp file (one more layer: a draft head) at depth 1, 39.5 vs 31.1 tok/s. The head
    # needs VRAM, so 24K context and batch 256; at 32K it doesn't fit. MTP=0 = plain file, 32K. Sampling: the card's.
    KIND=dense
    _dir="$REPO_ROOT/models/bonsai2.5-27b"
    _model="$_dir/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
    _mmproj="$_dir/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
    ALIAS=bonsai2.5-27b
    _ngl=99; _ctx=32768; _minp=0
    _mtp=1
    if [ "${MTP:-$_mtp}" = 1 ]; then
      _model="$_dir/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
      _ctx=24576; _batch=256
      _spec="--spec-draft-n-max 1 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0"
    fi
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  lightning)
    # NVIDIA Nemotron 3.5 Lightning 30B-A3B, ggml-org's Q4_0: hybrid Mamba-2 MoE, 3B active.
    # Draft head = a separate MTP file, depth 2 (MTP=0 turns it off). MOE_CACHE=auto (scripts/llm sets it):
    # 2300 MiB, 36.6 tok/s vs 24.3 with every expert in RAM and no draft; at 64K context, 7022 MiB peak.
    KIND=moe
    _dir="$REPO_ROOT/models/nemotron-lightning-30b-a3b"
    _model="$_dir/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf"
    _mmproj=
    ALIAS=nemotron-lightning-30b-a3b
    _ngl=99; _ctx=65536; _minp=0
    _topk=0
    _mtp=1; _draft="$_dir/mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf"
    _spec="--spec-draft-n-max 2 --spec-draft-n-ubatch 256"
    _moecache=2300; _moecache_batch=2048; _moecache_maxbatch=128; _moecache_desk=400
    _bin="$ADV_BIN"
    _ncmoe=
    _batch=2048
    _temp=1.0 ;;
  bonsai2q2)
    # The same model in plain Q2_0 (7.63 GB), on our fork. It needs llama.cpp >= b11556: older builds
    # load it and produce garbage. It doesn't fit fully, so 60 of 64 layers; 62 fails to start.
    KIND=dense
    _dir="$REPO_ROOT/models/bonsai2-27b"
    _model="$_dir/Ternary-Bonsai-2-27B-Q2_0.gguf"
    _mmproj="$_dir/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"
    ALIAS=bonsai2-27b
    _ngl=60; _ctx=16384; _minp=0.05
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  qwen3vl)
    # Qwen3-VL-8B-Instruct: dense 36-layer Qwen3 + vision tower, stock llama.cpp. Not a
    # thinking model. Sampling is the card's VL preset (temp 0.7, top-p 0.8, top-k 20,
    # presence 1.5). See docs/models/qwen3-vl-8b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/qwen3vl-8b"
    _model="$_dir/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
    _mmproj="$_dir/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
    ALIAS=qwen3-vl-8b
    _ngl=99; _ctx=16384; _minp=0
    _topp=0.8; _pp=1.5
    _mmgpu=1; _imgmax=1024
    _bin=
    _ncmoe=
    _temp=0.7 ;;
  dory)
    # NVIDIA Nemotron-Labs Dory1.0-4B: a looped model (8 input + 20 recurrent + 8 output
    # blocks; the recurrent ones run LOOPS times). Text only. Needs the llama.cpp PR build
    # (ggml-org/llama.cpp#30306). Sampling as on the card (temp 1.0 / top-p 0.95 / top-k off).
    # Unlike the card's Mac example, flash attention is on and the KV cache is q8_0: measured
    # here, that cuts the compute buffer from 1.1 GB to ~0.1-0.4 GB and halves the KV, with a
    # KL divergence of 0.007 vs the card's settings (one loop fewer is 0.094). Every layer
    # must be on the GPU: llama.cpp counts the loops as layers (-ngl 99 left 2.9 GB of
    # weights on the CPU at 4 loops: 3.8 tok/s). See docs/models/dory1.0-4b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/dory1-4b"
    _model="$_dir/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"
    _mmproj=
    ALIAS=dory1-4b
    _ngl=999; _ctx=65536; _minp=0
    _topk=0
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  spark)
    # XHToken Spark-X2.6-4B: dense 36-layer model, 3 sliding-window (512) layers per
    # full-attention layer, so only 9 layers keep a long KV cache (q8_0: ~19 KiB/token). With
    # a quantized KV, flash attention also reserves an f16 copy of one layer's K+V in the
    # compute buffer (~4 KiB/token), so 128K needs ~7.4 GB and OOMs next to the desktop;
    # 108K (110592) is the measured fit with ~0.3 GB to spare. Text only, thinking on by
    # default (chat template). Architecture spark2_5 is in upstream
    # llama.cpp since PR #27868 (2026-09-06), so our adventures build (upstream of 2026-10-28)
    # has it. Sampling as on the card (temp 1.0 /
    # top-p 0.95 / top-k off). See docs/models/spark-x2.6-4b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/spark-x2.6-4b"
    _model="$_dir/Spark-X2.6-4B-Q8_0.gguf"
    _mmproj=
    ALIAS=spark-x2.6-4b
    _ngl=99; _ctx=110592; _minp=0
    _topk=0
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  flint)
    # Recursive Flint: 40B MoE, 2.5B active (256 experts, 6 + 1 shared per token), 49 layers.
    # Only 14 layers are full attention (4 KV heads); the other 35 use a 513-token sliding
    # window, so the KV is ~15 KiB/token at q8_0 (128K ~1.9 GB). 95% of the weights are
    # experts -> RAM, as for qwen36. Text only, reasoning model. Architecture flint is in
    # upstream llama.cpp since PR #30928 (2026-10-21); our adventures build (upstream of
    # 2026-10-28) has it. Sampling as on the card (temp 1.0 / top-p 0.95 / top-k 20 / min-p 0).
    # Batch 2048 (not 512): with the experts in RAM, big batches send the expert matmuls
    # to the GPU, so prefill goes 192 -> 542 tok/s; its bigger compute buffer costs one
    # layer of experts, hence NCMOE=42 (7.25 GB, ~0.5 GB spare). See docs/models/flint.md.
    KIND=moe
    _dir="$REPO_ROOT/models/flint-40b-a2.5b"
    _model="$_dir/flint-UD-Q3_K_XL.gguf"
    _mmproj=
    ALIAS=flint
    _ngl=99; _ctx=; _minp=0
    _bin="$ADV_BIN"
    _ncmoe=42
    _moecache=2168; _moecache_desk=500
    _moecache_maxbatch=128   # 48-100-token turns read 8-20% faster, decode unchanged; experimental/step14, step15
    _batch=2048
    _temp=1.0 ;;
  bolt)
    # NVIDIA Nemotron 3.5 Bolt 74B-A9B, NVIDIA's own "24GB" GGUF: a hybrid of 40 Mamba-2 layers,
    # 40 latent-MoE layers (240-432 experts, 9 per token) and only 8 attention layers with 2 KV
    # heads, so 128K of q8_0 KV is ~0.5 GB. Every expert (routed and shared) is IQ2_XXS, trained
    # for 2 bits with quantization-aware distillation; the rest is higher precision. Per token:
    # ~1.7B routed-expert params (RAM, CPU) + ~6.8B always-on (GPU). Text, images and video.
    # Upstream llama.cpp since PR #30520 (2026-10-14); our adventures build (2026-10-28) has it.
    # Sampling as on NVIDIA's card (temp 1.0, top-p 0.95, no top-k). See docs/models/nemotron-bolt-74b.md.
    KIND=moe
    _dir="$REPO_ROOT/models/nemotron-bolt-74b-a9b"
    _model="$_dir/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
    _mmproj="$_dir/mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
    ALIAS=nemotron-bolt-74b
    _ngl=99; _ctx=; _minp=0
    _topk=0
    _bin="$ADV_BIN"
    # Measured: experts on the GPU barely help (13-15 tok/s for 0-2 layers; per token the CPU
    # only sees ~1.7B params), but batch 2048 doubles prompt speed (136 -> 310 tok/s). So:
    # every expert in RAM, batch 2048, 6.6 GB VRAM.
    _ncmoe=
    _batch=2048
    _temp=1.0 ;;
  e4b)
    # NVIDIA Nemotron 3.5 Bolt E4B-4GB: a Gemma-4-E4B-based 8B (4B effective) tuned for voice and
    # device assistants, NVIDIA's own Q4_K_M GGUF (6.2 GB). Text only, 64K. NVIDIA's recipe: every
    # layer on the GPU, -c 65536, --jinja. Sampling as on the card (temp 1.0, top-p 0.95).
    # Runs on our adventures build (upstream, 2026-10-28). See docs/models/nemotron-bolt-e4b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/nemotron-bolt-e4b"
    _model="$_dir/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
    _mmproj=
    ALIAS=nemotron-bolt-e4b
    _ngl=999; _ctx=65536; _minp=0
    _topk=0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  groot)
    # GrootTeam Groot-19B-A3B-261023: Qwen3.6-35B-A3B cut to 128 experts per layer (8 active), same
    # 40-layer hybrid (30 Gated DeltaNet + 10 full attention), post-trained for agents and tool use.
    # Half the experts of qwen36, so twice as many layers' experts fit on the GPU. Runs on our
    # adventures build (upstream of 2026-10-28). Sampling as in the original
    # repo's generation_config.json (temp 1.0, top-p 0.95, top-k 20). Its chat template is Qwen's,
    # except that it keeps every earlier turn's reasoning in the prompt. See docs/models/groot-19b-a3b.md.
    KIND=moe
    _dir="$REPO_ROOT/models/groot-19b-a3b"
    _model="$_dir/Groot-19B-A3B-261023-Q4_K_M.gguf"
    _mmproj="$_dir/mmproj-Groot-19B-A3B-261023-BF16.gguf"
    ALIAS=groot-19b-a3b
    _ngl=99; _ctx=; _minp=0
    _bin="$ADV_BIN"
    # Measured (docs/models/groot-19b-a3b.md): NCMOE 22 / 23 at batch 512 give 42 tok/s, 19 OOMs;
    # batch 2048 costs ~3 tok/s but doubles prefill (393 -> 887 tok/s). NCMOE 25 fits (7.72 GB) but
    # ran out of memory in pibench with a browser open; 27 is as fast (39.2 tok/s, 7.17 GB).
    _ncmoe=27
    # MOE_CACHE=auto: 2821 MiB, decode 47.4 vs 39.5 tok/s for NCMOE=27, own peak 6657 MiB (desktop <= ~730;
    # NCMOE=27 peaks at 7029, desktop <= ~360). bench/moe-cache/models/step17-groot-lfm25-size.sh
    _moecache=2821; _moecache_desk=730
    _batch=2048
    _temp=1.0 ;;
  ornith)
    # ornith-ai Ornith-1.5-35B-A3B: Qwen3.6-35B-A3B architecture (256 experts, 8 active, 40 layers,
    # 30 Gated DeltaNet + 10 full attention) with self-improvement post-training. Q4_K_M is a bigger
    # file than qwen36's UD-IQ4_XS (21.7 vs 17.7 GB), so more layers' experts stay in RAM.
    # Sampling: the card's agentic-benchmark settings (temp 1.0, top-p 0.95, top-k 20; it suggests
    # temp 0.6 for general chat). Template identical to Groot's. See docs/models/ornith-1.5-35b-a3b.md.
    KIND=moe
    _dir="$REPO_ROOT/models/ornith-1.5-35b-a3b"
    _model="$_dir/Ornith-1.5-35B-Q4_K_M.gguf"
    _mmproj="$_dir/mmproj-Ornith-1.5-35B-BF16.gguf"
    ALIAS=ornith-1.5-35b-a3b
    _ngl=99; _ctx=; _minp=0
    _bin="$ADV_BIN"
    _ncmoe=34
    # MOE_CACHE=auto: 2983 MiB = the VRAM of NCMOE=34 (7.2 GB); decode 40.4 vs 33.9 tok/s, own peak 6943 MiB
    # (desktop <= ~430 MiB). bench/moe-cache/models/step12-ornith.sh
    _moecache=2983; _moecache_desk=430
    _batch=2048
    _temp=1.0 ;;
  qwen4)
    # Qwen Qwen4-35B-A3B (arch qwen4exp): Qwen3.6's layout (40 layers, 30 Gated DeltaNet + 10 attention,
    # 256 experts / 8 active + 1 shared, 2 KV heads x 256) with sparse attention (an indexer picks at most
    # 2048 tokens per attention layer), 4-branch hyper-connection residuals, a 1-layer MTP head (in the
    # file) and a 20B n-gram embedding table at layer 2. The table (the second file, 11.5 GB) stays on
    # disk under llama.cpp's default --lazy-mode auto; only the first file's 20.5 GB is loaded.
    # Runs on stock upstream b344b48b1 (qwen4-laptop checkout, pinned in config/llama-builds.conf):
    # sparse FA decode (#33682), QSA row lists (#33007), CUDA Qwen4 fusions (#33707, #33868, #34052),
    # and MTP fixes (#33702, #33778). Sampling: the card's thinking-mode settings.
    # See docs/models/qwen4-35b-a3b.md and docs/qwen4-laptop-speed.md.
    KIND=moe
    _dir="$REPO_ROOT/models/qwen4-35b-a3b"
    # Automatically prefer the zero-C++ lossless repacked UD-IQ4_XS-fast/ shard (bench/qwen4-speed/repack_qwen4_gguf.py:
    # merged gate_up + qkv, BF16/router->F16, blk.40 Q3_K: -88 MiB VRAM, faster prefill/decode, KL ~0.048) when present,
    # falling back to the untouched UD-IQ4_XS/ download otherwise.
    _fast="$_dir/UD-IQ4_XS-fast/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    _orig="$_dir/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    _model=$([ -f "$_fast" ] && echo "$_fast" || echo "$_orig")
    _mmproj="$_dir/mmproj-F16.gguf"
    ALIAS=qwen4-35b-a3b
    _ngl=99; _ctx=65536; _minp=0
    _bin="${QWEN4_LLAMA:-$REPO_ROOT/../llama.cpp-qwen4-laptop}/build/bin/llama-server"
    # Measured 2026-12-13 (docs/qwen4-laptop-speed.md): 64K default + --spec-draft-n-ubatch 256 + q8_0 draft KV
    # reclaims ~1.0 GB VRAM vs default MTP, fitting -ub 4096 + MTP depth 1 with blk.40 experts ON GPU + NCMOE 40
    # (~5.3 GB server peak, +6-13% decode vs blk.40 on CPU); at CTX>65536 (e.g. CTX=131072 opt-in) default
    # batch/ubatch steps down to 2048 so 128K + GPU blk.40 still fits comfortably.
    # GGML_OP_OFFLOAD_MIN_BATCH=192 avoids PCIe expert upload on short Pi turns (pp32 2.4x, pp64 1.8x faster).
    _ncmoe=40
    _batch=4096
    _ubatch=4096
    _mtp=1
    _offload_min_batch=192
    _mmgpu=1
    _mm_ondemand=1
    _temp=1.0 ;;
  lfm25)
    # LiquidAI LFM2.5-24B-A2B: not a Qwen. 40 layers (30 short-conv + 10 GQA attention), the first 2
    # dense, then 64 experts / 4 active per layer (2.45B active). Text only. The QAD Q4_0 file was
    # distilled to recover the Q4_0 loss. Sampling: the card's 0.1 temp, top-k 50, repeat-penalty
    # 1.05 (also in the GGUF's general.sampling.*). See docs/models/lfm2.5-24b-a2b.md.
    KIND=moe
    _dir="$REPO_ROOT/models/lfm2.5-24b-a2b"
    _model="$_dir/LFM2.5-24B-A2B-QAD-Q4_0.gguf"
    _mmproj=
    ALIAS=lfm2.5-24b-a2b
    _ngl=99; _ctx=; _minp=0
    _bin="$ADV_BIN"
    # Measured (docs/models/lfm2.5-24b-a2b.md): NCMOE 27 / batch 2048 = 7.6 GB, 31-32 tok/s, prefill
    # ~940; 26 needs batch 512 (32.4 tok/s, prefill 325); 25 OOMs even at batch 512.
    _ncmoe=27
    # MOE_CACHE=auto: 3712 MiB, decode 43.5 vs 33.8 tok/s for NCMOE=27, own peak 6784 MiB (desktop <= ~600;
    # NCMOE=27 peaks at 7278, desktop <= ~110). bench/moe-cache/models/step17-groot-lfm25-size.sh
    _moecache=3712; _moecache_desk=600
    _batch=2048
    _topp=1.0; _topk=50; _rpen=1.05
    _temp=0.1 ;;
  lfm3)
    # LiquidAI LFM3-1.7B: dense tri-hybrid, 24 layers (13 gated short convolutions, 5 sliding-window
    # + 6 global attention), so the KV cache is small. Post-trained for agent harnesses (pi
    # among them). 256K context on the card; 128K here like the other agents. Architecture
    # lfm3 is in upstream llama.cpp since PR #31252 (2026-10-27); our adventures build has it.
    # Sampling: the card's "general" preset (temp 0.1, top-k 50, repeat-penalty 1.1).
    # See docs/models/lfm3-1.7b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/lfm3-1.7b"
    _model="$_dir/LFM3-1.7B-Q8_0.gguf"
    _mmproj=
    ALIAS=lfm3-1.7b
    _ngl=99; _ctx=131072; _minp=0
    _topp=1.0; _topk=50; _rpen=1.1
    _kv=q8_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0.1 ;;
  lfm3vl)
    # LiquidAI LFM3-VL-2B: the LFM3 1.7B backbone + an in-house vision encoder (video input is
    # not in llama.cpp yet). Small enough to keep the projector on the GPU. Same sampling as lfm3.
    KIND=dense
    _dir="$REPO_ROOT/models/lfm3-vl-2b"
    _model="$_dir/LFM3-VL-2B-Q8_0.gguf"
    _mmproj="$_dir/mmproj-LFM3-VL-2B-F16.gguf"
    ALIAS=lfm3-vl-2b
    _ngl=99; _ctx=32768; _minp=0
    _topp=1.0; _topk=50; _rpen=1.1
    _kv=q8_0; _mmgpu=1
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0.1 ;;
  lfm25vl)
    # LiquidAI LFM2.5-VL-450M: tiny vision model, our fine-tuning subject (docs/fine-tuning.md). Same
    # sampling as lfm3vl, which is what its llama-server scores used. Start with --image.
    KIND=dense
    _dir="$REPO_ROOT/models/lfm2.5-vl-450m"
    _model="$_dir/LFM2.5-VL-450M-F16.gguf"
    _mmproj="$_dir/mmproj-LFM2.5-VL-450m-F16.gguf"
    ALIAS=lfm2.5-vl-450m
    _ngl=99; _ctx=32768; _minp=0
    _topp=1.0; _topk=50; _rpen=1.1
    _kv=q8_0; _mmgpu=1
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0.1 ;;
  locate)
    # NVIDIA LocateAnything-3B: grounding only (Qwen2.5-3B + MoonViT). Start with --image. Its
    # boxes come out as control tokens (<ref>label</ref><box><x1><y1><x2><y2></box>, 0-1000), which
    # llama-server drops unless started with --special. Greedy, as in the GGUF port's tests.
    # Needs the locateanything projector (PR #24749), in our adventures branch. See docs/up-next.md.
    KIND=dense
    _dir="$REPO_ROOT/models/locateanything-3b"
    _model="$_dir/LocateAnything-3B-Q8_0.gguf"
    _mmproj="$_dir/mmproj-LocateAnything-3B-BF16.gguf"
    ALIAS=locateanything-3b
    _ngl=99; _ctx=8192; _minp=0
    _topp=1.0; _topk=1; _rpen=1.0
    _kv=f16; _mmgpu=1; _extra="--special"
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0 ;;
  vibe3b|vibe15)
    # WeiboAI VibeThinker: reasoners with no native tool calls. The patched template splits out
    # <think>. Sampling is the card's: temp 0.6, top-k off, never 0. For pi use
    # start_vibethinker.sh. See docs/models/vibethinker.md.
    KIND=dense
    if [ "$QMODEL" = vibe3b ]; then _v=3B; else _v=1.5B; fi
    _vl="${_v,,}"
    _dir="$REPO_ROOT/models/vibethinker-$_vl"
    _model="$_dir/VibeThinker-$_v.Q8_0.gguf"
    _mmproj=
    ALIAS="vibethinker-$_vl"
    _ngl=99; _ctx=40960; _minp=0
    _topp=0.95; _topk=0; _rpen=1.0
    _kv=f16
    _extra2="--chat-template-file $REPO_ROOT/config/vibethinker-$_vl-think.jinja"
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0.6 ;;
  twil)
    # webAI TwIL-8B (Granite 4.2 8B, dense, thinks): math, code and instruction following, no tool
    # training. Verbose Q4_K_M (5.0 GiB), all on the GPU. 24K with a q4_0 KV cache (~1.1 GB, 45 KiB/token):
    # leaves room for a ~0.7 GB desktop, by estimate; 32K would need a desktop under ~350 MiB, and q8_0
    # costs 85 KiB/token. The card wants 40K for hard problems. Sampling is the card's: temp 1.0, top-p 0.95.
    # See docs/models/twil-8b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/twil-8b"
    _model="$_dir/TwIL-8B-Q4_K_M-verbose.gguf"
    _mmproj=
    ALIAS="twil-8b"
    _ngl=99; _ctx=24576; _minp=0
    _topp=0.95; _topk=0; _rpen=1.0
    _kv=q4_0
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=1.0 ;;
  lfm3audio)
    # LiquidAI LFM3-Audio-2B: speech in and out, tools on the chat API. llama.cpp's own default
    # sampling, as in bench/voice/. See docs/models/lfm3-audio-2b.md.
    KIND=dense
    _dir="$REPO_ROOT/models/lfm3-audio-2b"
    _model="$_dir/LFM3-Audio-2B-Q8_0.gguf"
    _mmproj="$_dir/mmproj-LFM3-Audio-2B-F16.gguf"
    ALIAS=lfm3-audio-2b
    _ngl=99; _ctx=16384; _minp=0.05
    _topp=0.95; _topk=40; _rpen=1.0
    _kv=f16; _mmgpu=1; _image=1
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0.8 ;;
  eg2|d1|clefflash)
    # Embedding and decision models: one pass, no sampling. /v1/systemone needs the whole input in
    # one physical batch, so -ub must be at least the longest input in tokens. Clef-Flash at
    # -ub 8192 doesn't fit in 8 GB. See docs/models/embeddinggemma-2.md, d1-2b.md, clef-flash.md.
    KIND=dense
    case "$QMODEL" in
      eg2)       _dir="$REPO_ROOT/models/embeddinggemma-2"; _model="$_dir/embeddinggemma-2-Q8_0.gguf"
                 ALIAS=embeddinggemma-2; _batch=8192; _np=4; _extra="--embedding" ;;
      d1)        _dir="$REPO_ROOT/models/d1-2b"; _model="$_dir/d1-2B-Q8_0.gguf"
                 ALIAS=d1-2b; _batch=4096 ;;
      clefflash) _dir="$REPO_ROOT/models/clef-flash"; _model="$_dir/Clef-Flash-Q4_K_M.gguf"
                 ALIAS=clef-flash; _batch=4096 ;;
    esac
    _mmproj=
    _ngl=99; _ctx=8192; _minp=0
    _topp=1.0; _topk=1; _rpen=1.0
    _kv=f16
    _bin="$ADV_BIN"
    _ncmoe=
    _temp=0 ;;
  *)
    echo "ERROR: unknown QMODEL='$QMODEL' (use qwen36 | distill | bonsai2 | bonsai2q2 | bonsai25 | lightning | qwen3vl | dory | spark | flint | bolt | e4b | groot | ornith | qwen4 | lfm25 | lfm3 | lfm3vl | lfm25vl | locate | lfm3audio | vibe3b | vibe15 | twil | eg2 | d1 | clefflash)"; exit 1 ;;
esac

MODEL="${MODEL:-$_model}"
MMPROJ="${MMPROJ:-$_mmproj}"
MMPROJ_GPU="${MMPROJ_GPU:-${_mmgpu:-0}}"
MTMD_ONDEMAND="${MTMD_ONDEMAND:-${_mm_ondemand:-0}}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-${_imgmax:-}}"
if [ "$KIND" = moe ]; then CTX="${CTX:-${_ctx:-131072}}"; else CTX="${CTX:-${_ctx:-32768}}"; fi
# Qwen4 128K opt-in safety: -ub 4096 + MTP1 exceeds daytime VRAM at CTX > 65536, so step default batch/ubatch to 2048.
if [ "$QMODEL" = qwen4 ] && [ "$CTX" -gt 65536 ] 2>/dev/null; then
  _batch=2048
  _ubatch=2048
fi
NCMOE="${NCMOE-$_ncmoe}"   # unset -> per-model default; set-but-empty -> all on CPU
MOE_CACHE="${MOE_CACHE:-}"
gpu_used_mib() { command -v nvidia-smi >/dev/null 2>&1 &&
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' | grep -E '^[0-9]+$' || true; }
if [ "$MOE_CACHE" = auto ]; then
  MOE_CACHE="${_moecache:-}"
  [ -n "$MOE_CACHE" ] || { echo "ERROR: MOE_CACHE=auto has no measured size for QMODEL=$QMODEL; give MiB"; exit 1; }
  # the size was measured at this batch; a bigger batch needs more VRAM besides the cache
  [ -n "${_moecache_batch:-}" ] && _batch=$_moecache_batch
  MOE_CACHE_MAX_BATCH="${MOE_CACHE_MAX_BATCH:-${_moecache_maxbatch:-}}"
  # The size leaves room for a desktop of _moecache_desk MiB (server peak + desktop + 300 <= ~7687 MiB).
  # A busier desktop now: shrink the cache by the difference (MOE_CACHE_ADAPT=0 keeps the measured size).
  _used=$(gpu_used_mib)
  if [ "${MOE_CACHE_ADAPT:-1}" = 1 ] && [ -n "$_used" ] && [ -n "${_moecache_desk:-}" ] && [ "$_used" -gt "$_moecache_desk" ]; then
    _shrunk=$(( MOE_CACHE - (_used - _moecache_desk) ))
    if [ "$_shrunk" -lt 1024 ]; then
      echo "ERROR: the GPU already has $_used MiB in use; MOE_CACHE=auto would get only $_shrunk MiB (< 1024)."
      echo "       Free some VRAM (browser, other servers) or give MOE_CACHE in MiB / use NCMOE."; exit 1
    fi
    echo ">> MoE cache: $_used MiB of VRAM already in use (the measured $MOE_CACHE MiB leaves room for $_moecache_desk): using $_shrunk MiB"
    MOE_CACHE=$_shrunk
  fi
elif [ "$KIND" = moe ]; then
  _used=$(gpu_used_mib)
  if [ -n "$_used" ] && [ "$_used" -gt 600 ]; then
    echo ">> WARNING: $_used MiB of VRAM already in use. The NCMOE defaults were sized with ~0.33-0.6 GB in use and"
    echo "   leave only ~0.4-0.7 GB for the desktop; if this runs out of memory, raise NCMOE or lower MOE_CACHE."
  fi
fi
MOE_CACHE_MAX_BATCH="${MOE_CACHE_MAX_BATCH:-}"
MOE_CACHE_SHARE="${MOE_CACHE_SHARE:-0.95}"
NGL="${NGL:-$_ngl}"
KVQUANT="${KVQUANT:-${_kv:-q8_0}}"
MTP="${MTP:-${_mtp:-0}}"
FA="${FA:-${_fa:-on}}"
LOOPS="${LOOPS:-2}"
if [ "$LOOPS" -ge 3 ] 2>/dev/null; then _loopkv=last_loop; else _loopkv=per_loop; fi
LOOP_KV="${LOOP_KV:-$_loopkv}"
TEMP="${TEMP:-$_temp}"
TOP_P="${TOP_P:-${_topp:-0.95}}"
TOP_K="${TOP_K:-${_topk:-20}}"
MIN_P="${MIN_P:-$_minp}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-${_pp:-0}}"
REPEAT_PENALTY="${REPEAT_PENALTY:-${_rpen:-1.0}}"
NP="${NP:-${_np:-1}}"
BATCH="${BATCH:-${_batch:-512}}"
UBATCH="${UBATCH:-${_ubatch:-${_batch:-512}}}"
EXTRA_ARGS="${EXTRA_ARGS:-${_extra:-}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CUDA_BIN="${CUDA_BIN:-${_bin:-$ADV_BIN}}"
CUDA_ENV="${CUDA_ENV:-llamacpp-cuda}"

# Vision on by default wherever there is a projector (see --image above); --no-image for text only.
USE_IMAGE="${_image:-$([ -n "$MMPROJ" ] && echo 1 || echo 0)}"; IMAGE_ASKED=0
PASS_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --image) USE_IMAGE=1; IMAGE_ASKED=1 ;;
    --no-image) USE_IMAGE=0 ;;
    *) PASS_ARGS+=("$1") ;;
  esac
  shift
done

# PRINT_CONFIG=1: print the resolved settings and exit (scripts/llm reads them; nothing starts).
if [ "${PRINT_CONFIG:-0}" = 1 ]; then
  printf '%s\n' "KIND=$KIND" "MODEL=$MODEL" "ALIAS=$ALIAS" "CTX=$CTX" "MMPROJ=${MMPROJ:-}"
  exit 0
fi
command -v mamba >/dev/null 2>&1 || { echo "ERROR: 'mamba' not found on PATH."; exit 1; }
[ -x "$CUDA_BIN" ] || { echo "ERROR: CUDA build not found at $CUDA_BIN"; echo "Run scripts/build-llama-cuda.sh first (or set CUDA_BIN)."; exit 1; }
[ -f "$MODEL" ] || { echo "ERROR: model not found: $MODEL"; echo "Run: bash scripts/download-models.sh $QMODEL"; exit 1; }
RUN=(mamba run --no-capture-output -n "$CUDA_ENV")

echo ">> model: $QMODEL ($KIND) — $MODEL"

# --- weight placement -------------------------------------------------------
if [ "$KIND" = moe ]; then
  OFFLOAD_ARGS=(-ngl 99)
  if [ -n "$MOE_CACHE" ]; then
    OFFLOAD_ARGS+=(--cpu-moe --moe-cache-mib "$MOE_CACHE" --moe-cache-cpu-share "$MOE_CACHE_SHARE")
    echo ">> MoE: all experts in RAM, $MOE_CACHE MiB GPU expert cache, CPU computes $MOE_CACHE_SHARE of misses"
    if [ -n "$MOE_CACHE_MAX_BATCH" ]; then
      OFFLOAD_ARGS+=(--moe-cache-max-batch "$MOE_CACHE_MAX_BATCH")
      # Upstream's merged cache gives no CPU share to a batch CUDA would take whole, which it does from
      # GGML_OP_OFFLOAD_MIN_BATCH (32) tokens: keep that above the cache's limit (bench/moe-cache step 18b).
      export GGML_OP_OFFLOAD_MIN_BATCH="${GGML_OP_OFFLOAD_MIN_BATCH:-$((MOE_CACHE_MAX_BATCH + 1))}"
      echo ">> MoE cache: batches up to $MOE_CACHE_MAX_BATCH tokens use the cache (GGML_OP_OFFLOAD_MIN_BATCH=$GGML_OP_OFFLOAD_MIN_BATCH)"
    fi
  elif [ -n "$NCMOE" ]; then
    OFFLOAD_ARGS+=(--n-cpu-moe "$NCMOE")
    echo ">> MoE: experts of first $NCMOE layers on CPU, the rest on GPU"
    if [ -n "${_offload_min_batch:-}" ]; then
      export GGML_OP_OFFLOAD_MIN_BATCH="${GGML_OP_OFFLOAD_MIN_BATCH:-$_offload_min_batch}"
      echo ">> MoE: CPU handles batches < $GGML_OP_OFFLOAD_MIN_BATCH tokens (GGML_OP_OFFLOAD_MIN_BATCH=$GGML_OP_OFFLOAD_MIN_BATCH)"
    fi
    MOE_VIEW_K="${MOE_VIEW_K:-${_moe_view_k:-}}"
    if [ -n "$MOE_VIEW_K" ] && [ "$MOE_VIEW_K" != 0 ]; then
      export QWEN4_MOE_VIEW_K="$MOE_VIEW_K"
      echo ">> MoE: no-renorm top-$MOE_VIEW_K slice (QWEN4_MOE_VIEW_K=$MOE_VIEW_K; preserves top-8 weight scale)"
    fi
  else
    OFFLOAD_ARGS+=(--cpu-moe)
    echo ">> MoE: all experts on CPU (RAM)"
  fi
else
  OFFLOAD_ARGS=(-ngl "$NGL")
  echo ">> dense: $NGL layers on GPU, the rest on CPU"
fi

# --- speculative decoding (dense models + qwen4 MTP depth 1) ----------------
SPEC_ARGS=()
if [ "$MTP" = 1 ]; then
  if [ "$KIND" = dense ]; then
    # shellcheck disable=SC2206  # per-model flags, split on purpose
    SPEC_ARGS=(--spec-type draft-mtp --spec-draft-p-min 0 ${_spec:-})
    echo ">> MTP: speculative decoding with the embedded MTP head (p_min forced to 0)"
  elif [ "$QMODEL" = qwen4 ]; then
    SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-ubatch 256 -ctkd "$KVQUANT" -ctvd "$KVQUANT")
    echo ">> MTP: $QMODEL depth-1 speculative decoding (blk.40 on GPU, draft ubatch 256, draft KV $KVQUANT)"
  elif [ -n "${_draft:-}" ]; then
    [ -f "$_draft" ] || { echo "ERROR: draft model not found: $_draft (MTP=0 runs without it)"; exit 1; }
    # shellcheck disable=SC2206
    SPEC_ARGS=(-md "$_draft" --spec-type draft-mtp ${_spec:-})
    echo ">> MTP: speculative decoding with the separate draft file ($_spec)"
  else
    echo ">> MTP: ignored — dense models, qwen4 and lightning only"
  fi
fi

# --- multimodal projector (--image, or on by default per model) --------------
MMPROJ_ARGS=()
if [ "$USE_IMAGE" = 1 ] && [ ! -f "$MMPROJ" ] && [ "$IMAGE_ASKED" = 0 ]; then
  echo ">> multimodal: projector not downloaded ($MMPROJ): text only; images sent by pi will fail"
  USE_IMAGE=0
fi
if [ "$USE_IMAGE" = 1 ]; then
  [ -f "$MMPROJ" ] || { echo "ERROR: --image given but projector not found: $MMPROJ"; exit 1; }
  if [ "$MTMD_ONDEMAND" = 1 ]; then
    export MTMD_ONDEMAND=1
  fi
  if [ "$MMPROJ_GPU" = 1 ]; then
    MMPROJ_ARGS=(--mmproj "$MMPROJ")
    if [ "$MTMD_ONDEMAND" = 1 ]; then
      echo ">> multimodal: ENABLED — on-demand GPU vision projector (0 MiB idle VRAM/RAM, auto CPU fallback)"
    else
      echo ">> multimodal: ENABLED — projector on GPU"
    fi
  else
    # CPU-side: the big models have no VRAM to spare for a ~0.9 GB tower on an 8 GB card.
    MMPROJ_ARGS=(--mmproj "$MMPROJ" --no-mmproj-offload)
    if [ "$MTMD_ONDEMAND" = 1 ]; then
      echo ">> multimodal: ENABLED — on-demand CPU vision projector (0 MiB idle RAM)"
    else
      echo ">> multimodal: ENABLED — vision projector on CPU"
    fi
  fi
  if [ -n "$IMAGE_MAX_TOKENS" ]; then
    MMPROJ_ARGS+=(--image-max-tokens "$IMAGE_MAX_TOKENS")
    echo ">> multimodal: at most $IMAGE_MAX_TOKENS tokens per image"
  fi
else
  echo ">> multimodal: off (text only)"
fi

# --- KV cache ---------------------------------------------------------------
KV_ARGS=()
KVQUANT="${KVQUANT,,}"
case "$KVQUANT" in
  ""|f16) : ;;
  f32|bf16|q8_0|q5_1|q5_0|q4_1|q4_0|iq4_nl)
    KV_ARGS=(-ctk "$KVQUANT" -ctv "$KVQUANT") ;;
  *)
    echo "ERROR: unknown KVQUANT='$KVQUANT' (use f16|f32|bf16|q8_0|q5_1|q5_0|q4_1|q4_0|iq4_nl)"; exit 1 ;;
esac
echo ">> KV-cache: ${KVQUANT:-f16}"

# --- loop count (dory only) --------------------------------------------------
LOOP_ARGS=()
if [ "$QMODEL" = dory ]; then
  case "$LOOPS" in 1|2|3|4) : ;; *) echo "ERROR: LOOPS='$LOOPS' (use 1-4)"; exit 1 ;; esac
  case "$LOOP_KV" in per_loop|last_loop) : ;; *) echo "ERROR: LOOP_KV='$LOOP_KV' (use per_loop | last_loop)"; exit 1 ;; esac
  LOOP_ARGS=(--override-kv "dory.num_loops=int:$LOOPS,dory.recurrent_kv_cache_mode=str:$LOOP_KV")
  echo ">> loops: $LOOPS, KV cache $LOOP_KV"
fi

SAMPLER_ARGS=(--temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P" --presence-penalty "$PRESENCE_PENALTY" --repeat-penalty "$REPEAT_PENALTY")
# shellcheck disable=SC2206  # intentional word-splitting for passthrough flags
[ -n "$EXTRA_ARGS" ] && SAMPLER_ARGS+=($EXTRA_ARGS)
# shellcheck disable=SC2206  # a per-model flag that EXTRA_ARGS must not replace
[ -n "${_extra2:-}" ] && SAMPLER_ARGS+=($_extra2)

echo ">> sampling: temp=$TEMP top-p=$TOP_P top-k=$TOP_K min-p=$MIN_P presence-penalty=$PRESENCE_PENALTY repeat-penalty=$REPEAT_PENALTY ${EXTRA_ARGS:+(+ $EXTRA_ARGS)}"
echo ">> context: $CTX   listening: http://$HOST:$PORT/v1"
echo

exec "${RUN[@]}" "$CUDA_BIN" \
  -m "$MODEL" \
  --alias "$ALIAS" \
  "${OFFLOAD_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  "${MMPROJ_ARGS[@]}" \
  -c "$CTX" \
  "${KV_ARGS[@]}" \
  -fa "$FA" \
  "${LOOP_ARGS[@]}" \
  --parallel "$NP" -b "$BATCH" -ub "$UBATCH" \
  --jinja \
  "${SAMPLER_ARGS[@]}" \
  "${PASS_ARGS[@]}" \
  --host "$HOST" \
  --port "$PORT"
