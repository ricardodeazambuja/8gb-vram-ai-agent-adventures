# Vision on by default (2026-12-05)

**Why.** pi's provider entry (`config/pi-provider.json`) says nine of our agent models take images
(qwen36, qwen4, distill, groot, ornith, bolt, bonsai2, gemma, thinkingcap), and all of them passed the
[vision probe](../../../docs/vision-probe.md) with their projector loaded. But the launchers loaded the
projector only with `--image`. So when pi sent one of these models an image (Qwen4 reading its own
screenshot while building a three.js scene), the server answered
`500: image input is not supported` and the turn ended.

**What changed.** `scripts/run-qwen.sh` and `scripts/run-server.sh` load the projector by default for
every model that has one. Agent models keep it on the CPU (`--no-mmproj-offload`). `--no-image` means
text only. A projector that isn't downloaded means text only plus a warning, unless `--image` was
given, which is still an error. `scripts/llm` and `scripts/start.sh` pass `--no-image` through.

**Does it cost anything?** `run.sh` loads Qwen4 twice in the same session, with and without the
projector. Each time it runs `scripts/qwen-bench.py`, then sends one image (`bench/vision/items/cad-plate-1.png`):

| | VRAM after load | decode | prefill (16K tokens) | image |
|---|---|---|---|---|
| projector on the CPU (new default) | 6131 MiB | 27.0 tok/s | 307 tok/s | answered in 21 s (679 prompt tokens) |
| `--no-image` | 6129 MiB | 27.2 tok/s | 275 tok/s | HTTP 500, the bug |

VRAM and decode are the same. The prefill gap is run-to-run noise, single runs each (the
2026-12-04 measurement without the projector gave 273). The projector costs about 0.9 GB of RAM.
Raw output: `with-projector.txt`, `no-projector.txt`.

Only Qwen4 was measured. The other eight models' projectors also run on the CPU, so the same holds for
VRAM. The biggest RAM user is Nemotron Bolt (21 GB of weights plus a 1.6 GB projector on a 31 GB machine).
