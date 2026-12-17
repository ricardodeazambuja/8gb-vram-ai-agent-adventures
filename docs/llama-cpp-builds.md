# 📌 Which llama.cpp build each model runs on, and why

Every model here runs on a llama.cpp build we pinned to one commit. A model moves to a new build only after it
passes [the quick check](../bench/quickcheck/README.md) and the long-reply test on it. This page lists the pins
and what we found when one broke.

## The pins

[`config/llama-builds.conf`](../config/llama-builds.conf) is the single list. `scripts/llm <model>` starts each
model on its build's checkout (your own `ADV_LLAMA` / `QWEN4_LLAMA` export wins, for testing other builds). Once the
server is up, it compares the commit in `/props` with the pin and prints a warning if they differ.
`scripts/llm status` shows the running build.

| Build | Checkout | Commit | Fork ref | Models | Build it |
|---|---|---|---|---|---|
| default | `../llama.cpp` | `d83966aea` | branch `adventures` | all but Qwen4 (`qwen4`, `qwen4oblit`) | `CUDA_VER=12.2 bash scripts/build-llama-cuda.sh` |
| qwen4 | `../llama.cpp-qwen4-laptop` | `0c2932dbc` | branch `qwen4-c2-avx2` (upstream `b344b48b1` + AVX2 `MUL_MAT_ID` + `MTMD_ONDEMAND=1` + env-gated `QWEN4_MOE_VIEW_K`, `GGML_OPENMP=OFF`; full 3-commit series in [`patches/llama.cpp-qwen4-c2-avx2.patch`](../patches/llama.cpp-qwen4-c2-avx2.patch)) | `qwen4`, `qwen4oblit` | `LLAMA_REPO=https://github.com/ggml-org/llama.cpp LLAMA_REF=b344b48b1fd6c54eaaf976d1743f7f0459e5d196 PATCH=patches/llama.cpp-qwen4-c2-avx2.patch SRC_DIR=../llama.cpp-qwen4-laptop CUDA_VER=12.2 CMAKE_EXTRA_ARGS="-DGGML_OPENMP=OFF -DGGML_NATIVE=ON" bash scripts/build-llama-cuda.sh` ([getting-started.md](getting-started.md#3-build-llamacpp-once)) |

The model files are pinned too, by revision and sha256, in `scripts/download-models.sh`.

## What broke in December 2026: Gemma 4 on the 2026-11-08 build

**Symptom.** On 2026-12-05 Gemma 4 26B-A4B in pi answered "can you read images?" with
`I can read:thought <|channel>thought <|channel>thought`. Its pelican showcase run ended in an API error,
with the tool call's arguments full of `<|channel>thought`. Short answers were fine, so the check run after the
build switch on 2026-11-08 (short prompts only) passed it. ThinkingCap, a fine-tune of the same model, did the same.

**Test.** [`bench/quickcheck/leakcheck.py`](../bench/quickcheck/leakcheck.py) asks for long replies: thinking
prompts, a ~200-line file through a `write` tool, and pi's real system prompt and tools with "can you read
images?". It flags chat-template tokens in the thinking, the answer or the tool arguments, and loops.
[`buildcompare.sh`](../bench/quickcheck/buildcompare.sh) runs it on the same models with different builds.
The default build is never touched: the launchers take the build from `ADV_LLAMA`.

**Evidence** (`bench/quickcheck/results/2026-12-05-builds/`):

| Build | Gemma 4 26B | ThinkingCap | Flint |
|---|---|---|---|
| current default, `adventures-sync-2026-11-08` (`1f6e660c4`) | **8/12 clean** | **10/12** | 12/12 |
| same, `--static` (no expert cache) | **12/18** | | |
| same with upstream's Gemma 4 graph change (#31356) reverted | **10/18** | | |
| `known-good-2026-11-08-premerge` (`84137489b`, upstream of 2026-10-28 + our patches) | 12/12 | 12/12 | 12/12 |
| pure upstream `8ca4060b7` (2026-10-28, the old base), `--static`, quick test | 8/8 | | |
| pure upstream `cf34d3113` (2026-11-08, the new base), `--static`, quick test | **8/8** | | |
| current default with our seven default-on CUDA switches off (`GGML_CUDA_MOE_REDUCE_DISABLE=1`, `…RMS_NORM_VECTOR=0`, `…TOPK_SELECT=0`, `…BATCHED_CPY=0`, `…PREFILL_COMPACT=0`, `…FA_PAD72=0`, `…MMVQ_TALL_EXT=0`), quick | **5/8** | | |
| upstream `cf34d3113` with our fork's `ggml/` directory swapped in, quick | **5/8** | | |
| the same, but with upstream's `ggml/src/ggml-cuda/` put back, quick | 8/8 | | |
| current default, KV cache f16 instead of q8_0, flash attention off, quick | 8/8 | | |
| current default, KV cache f16 instead of q8_0, flash attention on, quick | 8/8 | | |
| current default, q8_0, prefill attention through f16 copies (`GGML_CUDA_FA_PREFILL_F16=1000000`), quick | **3/8** | | |
| current code with the fork's in-place quantized K/V attention turned off (a diagnostic switch, [`diag-kv-native-switch.patch`](../bench/quickcheck/results/2026-12-05-builds/diag-kv-native-switch.patch): `GGML_CUDA_FA_KV_NATIVE=0`), quick | 8/8 | | |
| the same switch off, full test | 18/18 | 18/18 | |
| **the fix**: `7f25ef208` = `1f6e660c4` + the loader fix, everything at its defaults | **18/18** | **18/18** | |

The bad replies degenerate into `<|channel>thought in_in_in…`, often within the first 1,000–1,500 tokens;
in tool calls the garbage lands inside the arguments, and llama.cpp's parser then gives up with an error.
The Gemma family went from 0 failures in 24 on the old build to 6 in 24 on the new one (Fisher p = 0.02).

What this rules out:
- **pi.** It happens on plain API calls, without pi.
- **The vision projector.** Same rate with and without it (A/B on 2026-12-05).
- **The MoE expert cache.** It happens with `--static` too, and the old build has the cache as well.
- **Upstream's Gemma 4 graph change** (#31356, the only Gemma-specific model change in the merge): reverting it
  alone does not help.
- **Our own patches.** Every Gemma-related commit of ours is in both builds, unchanged.

We expected one of the 260 upstream commits merged on 2026-11-08 (`8ca4060b7..cf34d3113`) and set up a
`git bisect` over them ([`bisect-step.sh`](../bench/quickcheck/bisect-step.sh)). Its two endpoint checks
settled it differently: **upstream is clean at both ends.** The old upstream with our patches is clean, the new
upstream alone is clean, and the new upstream with our patches breaks. So the cause is how our fork's patches
(PrismML's CUDA kernels and our own) combine with the new upstream code: an interaction, or a mistake in
resolving the merge.

Narrowing it down, one swap at a time (each row above changes one thing):

- No runtime switch fixes it, so it's in fork code that can't be turned off.
- `test-backend-ops` (CUDA against CPU, every op) passes every op Gemma uses on both builds. The fork fails only
  three cases with PrismML's own types (`pq2_0`, `ptq1_0`, Bonsai 2's), a separate item. So no single op is
  wrong; the bug appears only in the whole model graph (a fusion or scheduling path).
- Upstream's `src/` with our `ggml/` breaks, so the bug is in our fork's `ggml/`, not in the model code.
- Putting back upstream's CUDA directory fixes it, so the bug is in our fork's CUDA code
  (`ggml/src/ggml-cuda/`: 91 files differ, about 10,000 lines, mostly PrismML's kernels).
- With an f16 KV cache instead of Gemma's q8_0, the current build is clean, with flash attention on or off.
  So the trigger is the **q8_0 KV cache**: attention over q8_0 K/V, or writing K/V into it. Gemma's global
  layers have 512-wide heads, a shape no other model here uses, and `test-backend-ops` has no q8_0 case at
  that size. That's why the op tests passed.

- Turning off the fork's in-place quantized K/V attention (PrismML's kernel from September, #221, which reads
  q8_0/q4_0 K/V straight from the cache for head sizes 128 and 256) fixes it.

**The bug.** On 2026-11-02 upstream changed flash attention so that it can read K/V through a list of cache rows
(`kv_rows`, the op's 6th source, PR #29510) instead of one contiguous block, and updated its f16 tile loader to
follow the list. The fork's quantized tile loader (`flash_attn_ext_f16_load_tile_q` in
`ggml/src/ggml-cuda/fattn-mma-f16.cuh`) was not updated in the merge: it still reads row `k_VKQ_0 + i`. With a
row list it reads the wrong cache rows. llama.cpp passes a row list when the cache cells aren't contiguous. For
Gemma's 1024-token sliding-window layers that starts once the window wraps, which is why replies go bad after
about a thousand tokens. Upstream's only q8_0 row-list test uses head size 64, which never takes the fork's
path, so no test caught it.

**The fix** is to give the quantized loader the same row lookup as the f16 one (fork commit `7f25ef208`; with the sync it was then merged into the
fork's `adventures` branch as `d83966aea`, the same code), plus `test-backend-ops` cases with q8_0/q4_0 K/V at head sizes 128
and 256 read through a row list.

**Verification.**
- `test-backend-ops`: the 30 new row-list cases with q8_0/q4_0 K/V fail without the fix (errors of 1.5 to 1.9
  against a tolerance of 0.0005) and pass with it (90/90 row-list cases).
- Long replies: on unfixed builds with the q8_0 cache, 31 of 84 Gemma-family replies went bad across all the
  runs above. With the fix, 0 of 36 did (Fisher p = 2e-6).

**What it costs.** Gemma 4 26B with its expert cache and q8_0 cache, `scripts/qwen-bench.py`, alternating builds
(`speed-gemma-ab.txt`): prompt processing went from 334 to 265 tok/s and generation from about 31.7 to 30.8 tok/s.
The old speed came from reading the wrong rows. Prefill through f16 copies (`GGML_CUDA_FA_PREFILL_F16`) gives the
same 271, and the pre-merge build did 234. The other models don't read their cache through a row list in these
runs and are unchanged (`speed-others-ab.txt`, prefill / generation tok/s, before → after): Qwen3.6 212 → 211 /
29.9 → 29.2, Flint 415 → 414 / 27.1 → 27.0, Groot 586 → 582 / 38.1 → 38.7.

**After the merge into `adventures`** (`d83966aea`, the same code as `7f25ef208`): every model in
`scripts/llm list` passes the quick check (`bench/quickcheck/results/2026-12-06-adventures/`), and all 11 top
agent models pass `leakcheck.py --quick` (`results/2026-12-06-top-leak/`). Groot's one loop there shows up on the
pre-merge build too, so it's the model. **Qwen4's build can't have this bug:** it doesn't carry PrismML's in-place
loader, so its quantized cache goes through upstream's own loader, which reads through `kv_rows`.

`bench/quickcheck/results/2026-12-05-builds/` holds every run in the table.

## Still open: Flint's stray `</think>` after a tool result

On the fixed default build, 6 of 30 replies right after a tool result came back as `answer</think>answer`
(`bench/quickcheck/results/2026-12-06-default/flint-repeat.txt`): the thinking, which here is the answer itself,
shows up in the reply along with the closing tag, then the real answer. In pi you see both, and the junk goes back
into the history. **The model is not at fault.** Twelve raw `/completion` runs of the same post-tool prompt all open
`<think>` and close it properly. So llama.cpp's reply parser for Flint's GLM-style format sometimes fails to
split thinking from answer on that turn. Next: catch a failing raw output with a fixed seed, feed the same text
to the parser (`common/chat` tests), and compare with the 2026-10 build Flint scored 18/18 on.

## Rebuilding a pinned commit: the web UI download

`llama-server` builds its web UI from files downloaded from Hugging Face (`ggml-org/llama-ui`) for the build
number, which is the commit count. Nothing here uses the UI, but the build fails if the download doesn't match what
that commit expects. One extra local commit (a revert) bumps the number and fetches a newer UI release with
different files. Build with `HF_UI_VERSION=b<number>` set to the release the pinned commit used: `b12474` for
`1f6e660c4` (it's in `build/tools/ui/.ui-stamp`).

## Lessons

1. **Short tests miss long-output breakage.** The 2026-11-08 build switch was checked with short prompts. Gemma
   passed them, and it still does. It breaks after a thousand tokens or so, which is where agent work happens.
   A build check now includes [`leakcheck.py`](../bench/quickcheck/leakcheck.py): long thinking, a big tool call
   and a real pi prompt.
2. **Intermittent failures need counts, not single runs.** One clean run proved nothing: the same test of Flint
   failed once and then passed 15 times. We compare failure rates over 12–24 replies and say how sure we are
   (Fisher test).
3. **Change one thing at a time, and keep the default build untouched.** The launchers take any build from
   `ADV_LLAMA`, and each candidate gets its own worktree (`../llama.cpp-premerge`, `-g4revert`, `-bisect`). So
   every model kept working while we tested, and every comparison changed only the build.
4. **Rule suspects out with evidence before chasing the likeliest.** The obvious suspects, the projector, the
   expert cache and upstream's Gemma-only change, all looked plausible and were all wrong. Each was ruled out
   with an A/B test. A `git bisect` over upstream found nothing (pure upstream was clean at both ends), so we
   swapped directories between the fork and pure upstream (`src/`, `ggml/`, `ggml-cuda/`). That pointed at
   the fork's CUDA code. Then runtime switches (KV type, flash attention) narrowed it to the q8_0 loader.
5. **A pin is only as good as its check.** Our pins existed (`ADV_REF` in `build-llama-cuda.sh`), but nothing
   checked the binary actually in use, and a rebuild could silently fetch different web-UI files. `scripts/llm`
   now compares the running server's `/props` `build_info` with `config/llama-builds.conf` and warns on a
   mismatch. `scripts/llm status` shows it too.
6. **Our fork-only kernels are where a merge breaks silently.** The fork carries its own copies of upstream code
   paths (here PrismML's in-place q8_0/q4_0 flash-attention loader). Upstream added a parameter (`kv_rows`) and
   updated its own copy. Ours still compiled and passed every test, because upstream's tests never reach our
   shapes. **Merge checklist:** (a) in the upstream range, look for ops that gained sources or parameters
   (`src[N]`, new op params, new fields in kernel argument structs): `git log -p A..B -- ggml/src/ggml.c
   ggml/include/ggml.h`. (b) For each, grep the fork-only commits for kernels on the same op. (c) Add
   `test-backend-ops` cases at our kernel's shapes and types (here D=128/256, q8_0/q4_0) and run them on CUDA.
   (d) Run `leakcheck.py --quick` on Gemma and ThinkingCap, which use a sliding window, not just short checks.

## Testing a candidate build without touching the default

- One worktree per candidate: `git -C ../llama.cpp worktree add ../llama.cpp-<name> <commit>`. Start a model on
  it with `ADV_LLAMA=$(cd ../llama.cpp-<name> && pwd) scripts/llm <model>` (`QWEN4_LLAMA` for Qwen4). The pin
  check will warn, which is expected.
- Build it with the conda toolchain. System gcc 11 with nvcc fails with "parameter packs not expanded":
  `mamba run -n llamacpp-cuda cmake -S . -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=$CXX`, the
  same flags `scripts/build-llama-cuda.sh` uses. Set `HF_UI_VERSION` if the build number has moved (next
  section).
- Compare builds with `bench/quickcheck/buildcompare.sh`. Set `QUICK_OUT` to a fixed folder: the default
  folder name contains the date, and a run past midnight splits its results in two.
- `bench/quickcheck/bisect-step.sh` is a ready `git bisect run` step (build, Gemma, `leakcheck --quick`).
- To move a branch onto a merge whose code is the same as what's built, don't check the other branch out: that
  rewrites thousands of files and forces a full CUDA rebuild (about 40 minutes, for no code change). Build the
  merge commit instead: `T=$(git merge-tree --write-tree A B)` (git 2.38 or newer), check that `T` equals
  `git rev-parse HEAD^{tree}`, then `git branch -f A $(git commit-tree $T -p A -p B -m "...")` and `git switch A`.
  Only the build-number file recompiles.

