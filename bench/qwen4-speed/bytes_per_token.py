#!/usr/bin/env python3
"""Phase 1.2: bytes the CPU reads from RAM (and disk) per decoded token, from the GGUF tensor table.

  python3 bytes_per_token.py SHARD1.gguf SHARD2.gguf [--ncmoe 38] [--k 8]

Routed experts: each *_exps tensor holds n_expert experts; a token reads k of them in every layer whose
experts are on the CPU (layers < NCMOE). The n-gram table (per_layer_token_embd, shard 2) is read row by row
from the mmapped file. Prints a table and a JSON line (for check_numbers.py).
"""
import argparse, collections, json, re
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument("shards", nargs="+")
ap.add_argument("--ncmoe", type=int, default=38)
ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()

per_expert = collections.defaultdict(int)   # layer -> bytes of ONE expert (gate+up+down)
dense = collections.defaultdict(int)        # layer -> non-expert bytes
other, ngram, n_expert, n_layer = {}, {}, None, None
for path in a.shards:
    r = GGUFReader(path)
    for f in r.fields.values():
        if f.name.endswith(".expert_count"):
            n_expert = int(f.parts[-1][0])
        if f.name.endswith(".block_count"):
            n_layer = int(f.parts[-1][0])
    for t in r.tensors:
        n, b = t.name, int(t.n_bytes)
        m = re.match(r"blk\.(\d+)\.", n)
        if "per_layer_token_embd" in n:
            ngram[n] = (b, [int(x) for x in t.shape], t.tensor_type.name)
        elif m and "_exps" in n:
            per_expert[int(m.group(1))] += b / n_expert
        elif m:
            dense[int(m.group(1))] += b
        else:
            other[n] = (b, [int(x) for x in t.shape], t.tensor_type.name)

MiB = 2**20
cpu_layers = [l for l in per_expert if l < a.ncmoe]
routed = a.k * sum(per_expert[l] for l in cpu_layers)
print(f"n_expert {n_expert}, block_count {n_layer}, expert layers {len(per_expert)}, CPU expert layers {len(cpu_layers)}")
print(f"one expert (gate+up+down): {min(per_expert.values())/MiB:.2f}-{max(per_expert.values())/MiB:.2f} MiB")
print(f"routed experts read per token on the CPU (k={a.k}, NCMOE {a.ncmoe}): {routed/MiB:.1f} MiB")
ng = 0
for n, (b, shape, ty) in ngram.items():
    row = b / shape[-1]          # bytes per row: shape = [row length, n_rows]
    print(f"{n}: {ty} shape {shape}, {b/2**30:.2f} GiB, {row:.0f} B per row")
    ng += row
te = other.get("token_embd.weight")
if te:
    print(f"token_embd: {te[2]} shape {te[1]}, {te[0]/te[1][-1]:.0f} B per row")
out = {"ncmoe": a.ncmoe, "k": a.k, "n_expert": n_expert, "cpu_expert_layers": len(cpu_layers),
       "expert_mib_min": min(per_expert.values()) / MiB, "expert_mib_max": max(per_expert.values()) / MiB,
       "routed_mib_per_token": routed / MiB, "ngram_row_bytes": ng,
       "gpu_expert_layers": len(per_expert) - len(cpu_layers)}
print(json.dumps(out))
