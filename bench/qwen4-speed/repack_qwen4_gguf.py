#!/usr/bin/env python3
"""Low-RAM streaming GGUF repacker for Qwen4-35B-A3B Track A experiments.

Supports lossless and precision-cleanup structural transforms without touching
the original GGUF:
  --merge-gate-up   Interleave blk.L.ffn_gate_exps + blk.L.ffn_up_exps ->
                    blk.L.ffn_gate_up_exps ([n_embd, 2*n_ff, n_exp]), raw
                    quantized blocks copied bit-identically (zero re-quant).
  --merge-qkv       Concatenate blk.L.attn_{q,k,v}.weight -> blk.L.attn_qkv.weight
                    for QSA layers with matching dtype (zero re-quant).
  --bf16-to-f16     Convert all BF16 tensors (ple_{key,value}, indexer.{q,k}_proj)
                    to IEEE F16 so Turing SM75 FP16 Tensor Cores run them natively.
  --router-f16      Convert F32 MoE routers (blk.L.ffn_gate_inp.weight) to F16.

Streams tensor-by-tensor with small buffers (<64 MiB RAM) and calls
posix_fadvise(POSIX_FADV_DONTNEED) to keep page-cache pressure low on 32 GB hosts.
Automatically hard-links shard 2 (00002-of-00002.gguf) next to the output shard 1.
"""
import argparse
import ctypes
import math
import os
import re
import struct
import sys

try:
    import numpy as np
except ImportError:
    np = None

# ggml_type -> (name, block_size, type_size_bytes)
GGML_TYPES = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",      1,   1),
    25: ("I16",     1,   2),
    26: ("I32",     1,   4),
    27: ("I64",     1,   8),
    28: ("F64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
}

SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def align_up(n, align):
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def tensor_nbytes(dims, tt):
    _, blk, bsz = GGML_TYPES[tt]
    nel = 1
    for d in dims:
        nel *= d
    assert nel % blk == 0, f"nel={nel} not divisible by blk={blk} for type {tt}"
    return (nel // blk) * bsz


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def skip_val(f, vt):
    if vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
        return None
    if vt == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in SCALAR_FMT:
            f.seek(struct.calcsize(SCALAR_FMT[et]) * ln, os.SEEK_CUR)
        else:
            for _ in range(ln):
                skip_val(f, et)
        return None
    fmt = SCALAR_FMT[vt]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def parse_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Unsupported GGUF: {magic} v{ver}"
        kv_start = f.tell()
        alignment = 32
        split_tcount_patch = None  # (rel_offset_in_kv, vt, old_val)
        for _ in range(nkv):
            key = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            val_pos = f.tell()
            val = skip_val(f, vt)
            if key == "general.alignment" and isinstance(val, int):
                alignment = val
            elif key == "split.tensors.count" and isinstance(val, int):
                split_tcount_patch = (val_pos - kv_start, vt, val)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_bytes = bytearray(f.read(kv_end - kv_start))

        tensors = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            nb = tensor_nbytes(dims, tt)
            tensors.append({
                "name": name, "dims": dims, "tt": tt, "off": off, "nbytes": nb,
            })
        info_end = f.tell()
        data_start = align_up(info_end, alignment)
    return {
        "version": ver, "nkv": nkv, "alignment": alignment,
        "kv_bytes": kv_bytes, "split_tcount_patch": split_tcount_patch,
        "tensors": tensors, "data_start": data_start,
    }


def bf16_bytes_to_f16(raw_bytes):
    if np is not None:
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        u32 = u16.astype("<u4") << 16
        f32 = u32.view("<f4")
        f16 = f32.astype("<f2")
        assert np.isfinite(f16).all(), "Non-finite value produced in BF16->F16"
        diff = f32.astype(np.float64) - f16.astype(np.float64)
        max_abs = float(np.max(np.abs(f32)))
        rms = float(np.sqrt(np.mean(diff * diff)))
        return f16.tobytes(), max_abs, rms
    # Pure stdlib fallback
    n = len(raw_bytes) // 2
    u16 = struct.unpack(f"<{n}H", raw_bytes)
    f32_bytes = struct.pack(f"<{n}I", *(x << 16 for x in u16))
    f32 = struct.unpack(f"<{n}f", f32_bytes)
    f16_bytes = struct.pack(f"<{n}e", *f32)
    f16_back = struct.unpack(f"<{n}e", f16_bytes)
    max_abs = max(abs(x) for x in f32)
    rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(f32, f16_back)) / n)
    return f16_bytes, max_abs, rms


def f32_bytes_to_f16(raw_bytes):
    if np is not None:
        f32 = np.frombuffer(raw_bytes, dtype="<f4")
        f16 = f32.astype("<f2")
        assert np.isfinite(f16).all(), "Non-finite value produced in F32->F16"
        diff = f32.astype(np.float64) - f16.astype(np.float64)
        max_abs = float(np.max(np.abs(f32)))
        rms = float(np.sqrt(np.mean(diff * diff)))
        return f16.tobytes(), max_abs, rms
    n = len(raw_bytes) // 4
    f32 = struct.unpack(f"<{n}f", raw_bytes)
    f16_bytes = struct.pack(f"<{n}e", *f32)
    f16_back = struct.unpack(f"<{n}e", f16_bytes)
    max_abs = max(abs(x) for x in f32)
    rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(f32, f16_back)) / n)
    return f16_bytes, max_abs, rms


def copy_range(fin, fout, src_off, nbytes, buf_size=16 * 1024 * 1024):
    fin.seek(src_off)
    rem = nbytes
    while rem > 0:
        chunk = fin.read(min(buf_size, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {nbytes} bytes at {src_off}")
        fout.write(chunk)
        rem -= len(chunk)


def fadvise_dontneed(fd, off, length):
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def load_ggml_base(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.dequantize_row_q5_K.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.dequantize_row_q5_K.restype = None
    for fn in ("quantize_q4_K", "quantize_q3_K", "quantize_iq4_xs"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        f.restype = ctypes.c_size_t
    return lib


def requant_q5k_slice(lib, raw_q5k, nrows, n_per_row, dst_tt):
    nel = nrows * n_per_row
    f32_buf = (ctypes.c_float * nel)()
    lib.dequantize_row_q5_K(ctypes.c_char_p(raw_q5k), f32_buf, nel)
    out_bytes = tensor_nbytes([n_per_row, nrows], dst_tt)
    out_buf = ctypes.create_string_buffer(out_bytes)
    fn_map = {11: lib.quantize_q3_K, 12: lib.quantize_q4_K, 23: lib.quantize_iq4_xs}
    written = fn_map[dst_tt](f32_buf, out_buf, nrows, n_per_row, None)
    assert written == out_bytes, f"quantized size mismatch: {written} vs {out_bytes}"
    return out_buf.raw


def build_plan(meta, args):
    blk40_tt = {"none": None, "q3_K": 11, "q4_K": 12, "iq4_xs": 23}[args.blk40_exps_type]
    by_name = {t["name"]: t for t in meta["tensors"]}
    consumed = set()
    plan = []  # list of dicts: name, dims, tt, nbytes, op, sources

    # Pre-identify mergeable gate/up pairs
    gate_up_layers = {}
    if args.merge_gate_up:
        for t in meta["tensors"]:
            m = re.fullmatch(r"blk\.(\d+)\.ffn_gate_exps\.weight", t["name"])
            if not m:
                continue
            il = int(m.group(1))
            if args.trunk_only_gate_up and il >= 40:
                continue
            up_name = f"blk.{il}.ffn_up_exps.weight"
            if up_name in by_name:
                tu = by_name[up_name]
                if tu["tt"] == t["tt"] and tu["dims"] == t["dims"] and len(t["dims"]) == 3:
                    gate_up_layers[t["name"]] = (il, t, tu)

    # Pre-identify mergeable Q/K/V triples
    qkv_layers = {}
    if args.merge_qkv:
        for t in meta["tensors"]:
            m = re.fullmatch(r"blk\.(\d+)\.attn_q\.weight", t["name"])
            if not m:
                continue
            il = int(m.group(1))
            kn, vn = f"blk.{il}.attn_k.weight", f"blk.{il}.attn_v.weight"
            if kn in by_name and vn in by_name:
                tk, tv = by_name[kn], by_name[vn]
                if tk["tt"] == t["tt"] == tv["tt"] and tk["dims"][0] == t["dims"][0] == tv["dims"][0]:
                    qkv_layers[t["name"]] = (il, t, tk, tv)

    # Pre-mark all secondary merge inputs so tensor order in the source GGUF never leaves orphans
    skip_secondary = set()
    for _, _, tu in gate_up_layers.values():
        skip_secondary.add(tu["name"])
    for _, _, tk, tv in qkv_layers.values():
        skip_secondary.add(tk["name"])
        skip_secondary.add(tv["name"])

    for t in meta["tensors"]:
        name = t["name"]
        if name in consumed or name in skip_secondary:
            continue
        if name in gate_up_layers:
            il, tg, tu = gate_up_layers[name]
            consumed.add(tg["name"])
            consumed.add(tu["name"])
            dims = [tg["dims"][0], tg["dims"][1] * 2, tg["dims"][2]]
            dst_tt = blk40_tt if (il == 40 and blk40_tt is not None and tg["tt"] == 13) else tg["tt"]
            nb = tensor_nbytes(dims, dst_tt)
            op = "merge_gate_up_requant" if dst_tt != tg["tt"] else "merge_gate_up"
            plan.append({
                "name": f"blk.{il}.ffn_gate_up_exps.weight",
                "dims": dims, "tt": dst_tt, "nbytes": nb,
                "op": op, "sources": [tg, tu],
            })
            continue
        if name in qkv_layers:
            il, tq, tk, tv = qkv_layers[name]
            consumed.update([tq["name"], tk["name"], tv["name"]])
            dims = [tq["dims"][0], tq["dims"][1] + tk["dims"][1] + tv["dims"][1]]
            nb = tensor_nbytes(dims, tq["tt"])
            assert nb == tq["nbytes"] + tk["nbytes"] + tv["nbytes"]
            plan.append({
                "name": f"blk.{il}.attn_qkv.weight",
                "dims": dims, "tt": tq["tt"], "nbytes": nb,
                "op": "merge_qkv", "sources": [tq, tk, tv],
            })
            continue
        if blk40_tt is not None and t["tt"] == 13 and re.fullmatch(r"blk\.40\.ffn_(gate|up|down)_exps\.weight", name):
            nb = tensor_nbytes(t["dims"], blk40_tt)
            plan.append({
                "name": name, "dims": t["dims"], "tt": blk40_tt, "nbytes": nb,
                "op": "requant_q5k", "sources": [t],
            })
            continue
        if args.bf16_to_f16 and t["tt"] == 30:
            nb = tensor_nbytes(t["dims"], 1)
            plan.append({
                "name": name, "dims": t["dims"], "tt": 1, "nbytes": nb,
                "op": "bf16_to_f16", "sources": [t],
            })
            continue
        if args.router_f16 and t["tt"] == 0 and re.fullmatch(r"blk\.\d+\.ffn_gate_inp\.weight", name):
            nb = tensor_nbytes(t["dims"], 1)
            plan.append({
                "name": name, "dims": t["dims"], "tt": 1, "nbytes": nb,
                "op": "f32_to_f16", "sources": [t],
            })
            continue
        plan.append({
            "name": name, "dims": t["dims"], "tt": t["tt"], "nbytes": t["nbytes"],
            "op": "copy", "sources": [t],
        })
    return plan


def write_gguf(src_path, dst_path, meta, plan, ggml_lib_path=None):
    alignment = meta["alignment"]
    n_old = len(meta["tensors"])
    n_new = len(plan)
    kv_bytes = bytearray(meta["kv_bytes"])
    if meta["split_tcount_patch"] is not None:
        rel_off, vt, old_total = meta["split_tcount_patch"]
        new_total = old_total - (n_old - n_new)
        fmt = SCALAR_FMT[vt]
        struct.pack_into(fmt, kv_bytes, rel_off, new_total)
        print(f"Patched split.tensors.count: {old_total} -> {new_total}")

    # Assign output tensor offsets
    cur_off = 0
    for item in plan:
        item["out_off"] = cur_off
        cur_off = align_up(cur_off + item["nbytes"], alignment)

    needs_ggml = any(item["op"] in ("merge_gate_up_requant", "requant_q5k") for item in plan)
    ggml_lib = load_ggml_base(ggml_lib_path) if needs_ggml else None

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    src_data_start = meta["data_start"]
    stats = {"copy": 0, "merge_gate_up": 0, "merge_gate_up_requant": 0, "requant_q5k": 0, "merge_qkv": 0, "bf16_to_f16": 0, "f32_to_f16": 0}
    max_bf16_err, max_f32_err = 0.0, 0.0

    with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
        # 1. Header + KV metadata
        fout.write(struct.pack("<4sIQQ", b"GGUF", meta["version"], n_new, meta["nkv"]))
        fout.write(kv_bytes)
        # 2. Tensor info table
        for item in plan:
            nb_name = item["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb_name)))
            fout.write(nb_name)
            dims = item["dims"]
            fout.write(struct.pack(f"<I{len(dims)}Q", len(dims), *dims))
            fout.write(struct.pack("<IQ", item["tt"], item["out_off"]))
        info_end = fout.tell()
        dst_data_start = align_up(info_end, alignment)
        if dst_data_start > info_end:
            fout.write(b"\x00" * (dst_data_start - info_end))

        # 3. Stream tensor payloads
        last_evict = 0
        for idx, item in enumerate(plan):
            target_pos = dst_data_start + item["out_off"]
            now = fout.tell()
            if target_pos > now:
                fout.write(b"\x00" * (target_pos - now))
            assert fout.tell() == target_pos

            op = item["op"]
            stats[op] += 1
            if op == "copy":
                t = item["sources"][0]
                copy_range(fin, fout, src_data_start + t["off"], t["nbytes"])
            elif op == "merge_gate_up":
                tg, tu = item["sources"]
                n_exp = tg["dims"][2]
                exp_bytes = tg["nbytes"] // n_exp
                assert exp_bytes * n_exp == tg["nbytes"] == tu["nbytes"]
                for e in range(n_exp):
                    fin.seek(src_data_start + tg["off"] + e * exp_bytes)
                    fout.write(fin.read(exp_bytes))
                    fin.seek(src_data_start + tu["off"] + e * exp_bytes)
                    fout.write(fin.read(exp_bytes))
            elif op == "merge_gate_up_requant":
                tg, tu = item["sources"]
                n_per_row, n_rows, n_exp = tg["dims"]
                exp_bytes = tg["nbytes"] // n_exp
                for e in range(n_exp):
                    fin.seek(src_data_start + tg["off"] + e * exp_bytes)
                    fout.write(requant_q5k_slice(ggml_lib, fin.read(exp_bytes), n_rows, n_per_row, item["tt"]))
                    fin.seek(src_data_start + tu["off"] + e * exp_bytes)
                    fout.write(requant_q5k_slice(ggml_lib, fin.read(exp_bytes), n_rows, n_per_row, item["tt"]))
            elif op == "requant_q5k":
                t = item["sources"][0]
                n_per_row, n_rows, n_exp = t["dims"]
                exp_bytes = t["nbytes"] // n_exp
                for e in range(n_exp):
                    fin.seek(src_data_start + t["off"] + e * exp_bytes)
                    fout.write(requant_q5k_slice(ggml_lib, fin.read(exp_bytes), n_rows, n_per_row, item["tt"]))
            elif op == "merge_qkv":
                for ts in item["sources"]:
                    copy_range(fin, fout, src_data_start + ts["off"], ts["nbytes"])
            elif op == "bf16_to_f16":
                t = item["sources"][0]
                fin.seek(src_data_start + t["off"])
                raw = fin.read(t["nbytes"])
                out_raw, max_abs, rms = bf16_bytes_to_f16(raw)
                assert len(out_raw) == item["nbytes"]
                max_bf16_err = max(max_bf16_err, rms)
                fout.write(out_raw)
            elif op == "f32_to_f16":
                t = item["sources"][0]
                fin.seek(src_data_start + t["off"])
                raw = fin.read(t["nbytes"])
                out_raw, max_abs, rms = f32_bytes_to_f16(raw)
                assert len(out_raw) == item["nbytes"]
                max_f32_err = max(max_f32_err, rms)
                fout.write(out_raw)
            else:
                raise ValueError(f"Unknown op {op}")

            # Evict written pages periodically to avoid page-cache bloat on 32 GB hosts
            pos = fout.tell()
            if pos - last_evict >= 256 * 1024 * 1024:
                fout.flush()
                fadvise_dontneed(fout.fileno(), last_evict, pos - last_evict)
                last_evict = pos

        fout.flush()
        fadvise_dontneed(fout.fileno(), 0, fout.tell())

    print(f"Wrote {dst_path}: {n_old} -> {n_new} tensors | ops={stats}")
    if stats["bf16_to_f16"]:
        print(f"  BF16->F16 max RMS error: {max_bf16_err:.3e}")
    if stats["f32_to_f16"]:
        print(f"  F32->F16  max RMS error: {max_f32_err:.3e}")

    # Hard-link shard 2 if source is -00001-of-00002.gguf
    m = re.search(r"-00001-of-(\d{5})\.gguf$", src_path)
    if m and m.group(1) == "00002":
        src2 = re.sub(r"-00001-of-00002\.gguf$", "-00002-of-00002.gguf", src_path)
        dst2 = re.sub(r"-00001-of-00002\.gguf$", "-00002-of-00002.gguf", dst_path)
        if os.path.exists(src2) and dst2 != dst_path:
            if os.path.lexists(dst2):
                os.unlink(dst2)
            os.link(src2, dst2)
            print(f"Hard-linked shard 2: {dst2} -> {src2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Input shard-1 GGUF path")
    ap.add_argument("dst", help="Output shard-1 GGUF path (must end with -00001-of-00002.gguf for split models)")
    ap.add_argument("--merge-gate-up", action="store_true")
    ap.add_argument("--trunk-only-gate-up", action="store_true", help="Only merge blk.0..39, leave blk.40 split")
    ap.add_argument("--merge-qkv", action="store_true")
    ap.add_argument("--bf16-to-f16", action="store_true")
    ap.add_argument("--router-f16", action="store_true")
    ap.add_argument("--blk40-exps-type", choices=["none", "q3_K", "q4_K", "iq4_xs"], default="none")
    ap.add_argument("--ggml-lib", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../llama.cpp-qwen4-laptop/build/bin/libggml-base.so")))
    a = ap.parse_args()

    if os.path.abspath(a.src) == os.path.abspath(a.dst):
        sys.exit("ERROR: dst must not overwrite src")
    meta = parse_gguf(a.src)
    plan = build_plan(meta, a)
    write_gguf(a.src, a.dst, meta, plan, ggml_lib_path=a.ggml_lib)


if __name__ == "__main__":
    main()
