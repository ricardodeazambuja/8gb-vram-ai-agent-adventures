#!/usr/bin/env python3
"""Phase 1.6: host-to-device and device-to-host copy bandwidth over this laptop's PCIe link (Gen3 x8).

  ~/miniforge3/envs/local/bin/python bench/qwen4-speed/pcie_bw.py

Pinned and pageable host buffers, 64 MiB and 512 MiB (an expert layer is ~0.45 GiB), best of 5, GB/s = 1e9 B/s.
Also a small-transfer latency (8 KiB: one token's hidden state is 2048 floats) for the per-layer CPU<->GPU hops.
"""
import time
import torch

assert torch.cuda.is_available()
dev = torch.device("cuda")
print(torch.cuda.get_device_name(0))


def bw(nbytes, pinned, h2d, reps=5):
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
    gpu = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    best = 0
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        (gpu.copy_(host, non_blocking=pinned) if h2d else host.copy_(gpu, non_blocking=pinned))
        torch.cuda.synchronize(); best = max(best, nbytes / (time.perf_counter() - t0) / 1e9)
    return best


for mib in (64, 512):
    for pinned in (True, False):
        print(f"{mib:4d} MiB {'pinned  ' if pinned else 'pageable'}  H2D {bw(mib << 20, pinned, True):5.2f} GB/s  "
              f"D2H {bw(mib << 20, pinned, False):5.2f} GB/s")

host = torch.empty(8192, dtype=torch.uint8, pin_memory=True)
gpu = torch.empty(8192, dtype=torch.uint8, device=dev)
lat = []
for _ in range(200):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    gpu.copy_(host); host.copy_(gpu); torch.cuda.synchronize()
    lat.append(time.perf_counter() - t0)
lat.sort()
print(f"8 KiB round trip (H2D + D2H + sync): median {lat[100] * 1e6:.0f} us, p10 {lat[20] * 1e6:.0f} us")
