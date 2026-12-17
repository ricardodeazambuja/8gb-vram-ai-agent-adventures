# Patches

| File | What | Applies to |
|---|---|---|
| `llama.cpp-qwen4-c2-avx2.patch` | Our Qwen4 laptop optimizations: in-place Coffee Lake AVX2 `M=1..4` `IQ4_XS`/`Q4_K` `MUL_MAT_ID` kernels (`2a2acdc4c`) + `MTMD_ONDEMAND=1` ephemeral GPU ViT staging with automatic CPU fallback (`f754e88ba`). Lives on branch [`qwen4-c2-avx2`](https://github.com/ricardodeazambuja/llama.cpp/tree/qwen4-c2-avx2) of our fork; exported here so this repo stays self-contained ([qwen4-laptop-speed.md](../docs/qwen4-laptop-speed.md)). | upstream `ggml-org/llama.cpp` at `b344b48b1` |
| `llama.cpp-dory-pr30306.patch` | Dory support (upstream PR #30306). Already in [our fork](https://github.com/ricardodeazambuja/llama.cpp/tree/adventures); kept for reference. | upstream llama.cpp |
| `buun-flashmap-drafter-c1d1a39.patch` | The FlashMap flow-map speculative drafter, ported as a DFlash variant (local experiment, 2026-10-20). Unfinished: see [the graveyard](../docs/graveyard.md#flashmap-drafter-unfinished). | [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) at `34ef0ef7c6eaa58afd2011cf4385e8b2d76b225b` |
| `buun-nvcc12.2-moe-cpu-share-fix.patch` | Two lines that let nvcc 12.2 build `moe-cpu-share.cu` next to gcc 12.4 (avoids `<immintrin.h>`). | the same buun commit, after the FlashMap patch |

Rebuild the Qwen4 build directly from upstream + this patch (or from our fork's `qwen4-c2-avx2` branch; see [getting-started.md](../docs/getting-started.md#3-build-llamacpp-once)):

```bash
LLAMA_REPO=https://github.com/ggml-org/llama.cpp \
LLAMA_REF=b344b48b1fd6c54eaaf976d1743f7f0459e5d196 \
PATCH=patches/llama.cpp-qwen4-c2-avx2.patch \
SRC_DIR=../llama.cpp-qwen4-laptop \
CUDA_VER=12.2 \
CMAKE_EXTRA_ARGS="-DGGML_OPENMP=OFF -DGGML_NATIVE=ON" \
bash scripts/build-llama-cuda.sh
```

The buun checkout the two older patches came from was deleted on 2026-11-02 with the rest of `vendor/`; both patches were checked to
apply cleanly to `34ef0ef` first:

```bash
git clone https://github.com/spiritbuun/buun-llama-cpp && cd buun-llama-cpp && git checkout 34ef0ef7c6ea
git am ../patches/buun-flashmap-drafter-c1d1a39.patch
git apply ../patches/buun-nvcc12.2-moe-cpu-share-fix.patch
```

The buun patches stay out of our fork on purpose: nothing here uses them.
