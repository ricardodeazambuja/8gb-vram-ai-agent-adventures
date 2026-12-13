#!/usr/bin/env python3
"""Is a config's greedy output token-identical to the baseline's?

  python3 greedy_check.py TAG [--ref base]

Compares every reply text of every run of TAG with the reference tag's first run (all reference runs agree:
checked in phase 0). Prints, per reply, 'same' or the character where it first differs.
"""
import argparse, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ref", default="base")
a = ap.parse_args()


def texts(path):
    out = {}
    for k, v in json.load(open(path)).items():
        for x in v:
            for j, y in enumerate(x if isinstance(x, list) else [x]):
                out.setdefault(f"{k}[{j}]", y["text"])
    return out


ref = texts(sorted(glob.glob(os.path.join(HERE, "raw", f"*-{a.ref}", "results.json")))[0])
bad = 0
for run in sorted(glob.glob(os.path.join(HERE, "raw", f"*-{a.tag}", "results.json"))):
    print("==", os.path.basename(os.path.dirname(run)))
    for k, t in texts(run).items():
        r = ref.get(k)
        if r is None:
            print(f"  {k:20s} (no reference)"); continue
        if t == r:
            print(f"  {k:20s} same"); continue
        bad += 1
        i = next((i for i, (x, y) in enumerate(zip(t, r)) if x != y), min(len(t), len(r)))
        print(f"  {k:20s} DIFFERS at char {i} of {len(r)}")
print("all same" if not bad else f"{bad} replies differ")
